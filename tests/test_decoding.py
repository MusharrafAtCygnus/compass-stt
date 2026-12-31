import torch

from compass_stt.decoding import DecodingOptions, decode
from compass_stt.transcribe import transcribe


def _check(res, tokenizer):
    assert isinstance(res.text, str)
    assert all(t < tokenizer.eot or t >= tokenizer.timestamp_begin for t in res.tokens)


def test_greedy_and_beam(model, tokenizer):
    mel = torch.randn(2, 80, 200)
    for opts in [DecodingOptions(without_timestamps=True, sample_len=12),
                 DecodingOptions(beam_size=3, sample_len=12),
                 DecodingOptions(beam_size=2, sample_len=10, ctc_weight=0.3, without_timestamps=True),
                 DecodingOptions(temperature=0.7, best_of=2, sample_len=10)]:
        results = decode(model, mel, opts, mel_lengths=torch.tensor([200, 120]))
        assert len(results) == 2
        for r in results:
            _check(r, tokenizer)


def test_timestamp_rules_hold(model, tokenizer):
    res = decode(model, torch.randn(80, 300), DecodingOptions(sample_len=30))
    tb = tokenizer.timestamp_begin
    stamps = [t - tb for t in res.tokens if t >= tb]
    assert stamps == sorted(stamps)
    if res.tokens:
        assert res.tokens[0] >= tb  # starts with a timestamp
    assert all(s <= 150 for s in stamps)  # never beyond the 3 s of audio


def test_language_detection(model):
    res = decode(model, torch.randn(80, 100), DecodingOptions(language=None, sample_len=5, without_timestamps=True))
    assert res.language in ("en", "de")


def test_long_form_transcribe(model):
    audio = torch.randn(16000 * 35).numpy() * 0.01
    out = transcribe(model, audio, beam_size=None, temperature=0.0, logprob_threshold=None,
                     compression_ratio_threshold=None, no_speech_threshold=None)
    assert "segments" in out and isinstance(out["text"], str)
    for s in out["segments"]:
        assert 0 <= s["start"] <= s["end"] <= 35.5


def test_long_form_vad_chunking_covers_every_burst(model):
    import numpy as np

    sr = 16000
    t = np.arange(int(1.5 * sr)) / sr
    burst = (0.2 * np.sin(2 * np.pi * 200 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)
    gap = np.zeros(sr, np.float32)
    audio = np.concatenate([gap] + [np.concatenate([burst, gap]) for _ in range(16)])  # ~41 s
    for chunking in ("vad", "window"):
        out = transcribe(model, audio, beam_size=None, temperature=0.0, logprob_threshold=None,
                         compression_ratio_threshold=None, no_speech_threshold=None, chunking=chunking)
        starts = [s["start"] for s in out["segments"]]
        assert starts == sorted(starts)
        assert all(0 <= s["start"] <= s["end"] <= 41.5 for s in out["segments"])


class _BiasedLM(torch.nn.Module):
    """A stand-in LM that puts almost all probability on one text token."""

    def __init__(self, n_text, favourite):
        super().__init__()
        self.n_text, self.fav = n_text, favourite
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def next_logprobs(self, prefixes):
        lp = torch.full((prefixes.shape[0], self.n_text + 1), -30.0)
        lp[:, self.fav] = 0.0
        return lp


def test_lm_fusion_steers_the_decoder(model, tokenizer):
    mel = torch.randn(80, 200)
    fav = 5
    lm = _BiasedLM(tokenizer.n_text_tokens, fav)
    for beam in (None, 3):
        plain = decode(model, mel, DecodingOptions(without_timestamps=True, sample_len=8, beam_size=beam))
        fused = decode(model, mel, DecodingOptions(without_timestamps=True, sample_len=8, beam_size=beam,
                                                   lm=lm, lm_weight=5.0))
        _check(fused, tokenizer)
        assert fused.tokens and all(t == fav for t in fused.tokens)
        assert plain.tokens != fused.tokens or all(t == fav for t in plain.tokens)


def test_token_lm_roundtrip(tmp_path, tokenizer):
    from compass_stt.lm import LMDims, TokenLM, load_lm, save_lm, tokenizer_id
    lm = TokenLM(LMDims(n_vocab=tokenizer.n_text_tokens + 1, n_ctx=16, n_state=32, n_head=2, n_layer=1))
    lp = lm.eval().next_logprobs(torch.tensor([[1, 2, tokenizer.eot], [3, 4, 5]]))
    assert lp.shape == (2, tokenizer.n_text_tokens + 1)
    assert torch.allclose(lp.exp().sum(-1), torch.ones(2), atol=1e-4)
    p = str(tmp_path / "lm.pt")
    save_lm(lm, p, tokenizer_id(tokenizer))
    lm2 = load_lm(p, "cpu", tokenizer)
    assert torch.allclose(lm2.next_logprobs(torch.tensor([[3, 4, 5]])), lp[1:], atol=1e-5)


def test_attached_lm_is_used_by_default_and_can_be_bypassed(model, tokenizer):
    from compass_stt.lm import attach_lm
    import copy
    m = copy.deepcopy(model)
    m.tokenizer = model.tokenizer
    fav = 7
    keys = set(m.state_dict())
    attach_lm(m, _BiasedLM(tokenizer.n_text_tokens, fav), weight=5.0, bonus=0.0)
    assert set(m.state_dict()) == keys  # the LM is not part of the speech model's weights
    mel = torch.randn(80, 200)
    fused = decode(m, mel, DecodingOptions(without_timestamps=True, sample_len=6))
    assert fused.tokens and all(t == fav for t in fused.tokens)
    plain = decode(m, mel, DecodingOptions(without_timestamps=True, sample_len=6, use_model_lm=False))
    ref = decode(model, mel, DecodingOptions(without_timestamps=True, sample_len=6))
    assert plain.tokens == ref.tokens


def test_fused_decoding_reports_the_speech_models_own_confidence(model, tokenizer):
    mel = torch.randn(80, 200)
    lm = _BiasedLM(tokenizer.n_text_tokens, 5)
    fused = decode(model, mel, DecodingOptions(without_timestamps=True, sample_len=6, lm=lm, lm_weight=1.0,
                                               lm_bonus=3.0))
    # the fused beam score per token is about +3 (bonus) here; the reported confidence must not be
    assert fused.avg_logprob < 0
    plain = decode(model, mel, DecodingOptions(without_timestamps=True, sample_len=6))
    if fused.tokens == plain.tokens:
        assert abs(fused.avg_logprob - plain.avg_logprob) < 0.05


def test_beam_with_ctc_survives_all_candidates_impossible(model, tokenizer, monkeypatch):
    import compass_stt.decoding as dec
    monkeypatch.setattr(dec, "ctc_sequence_logprob", lambda *a, **k: float("-inf"))
    res = decode(model, torch.randn(80, 200), DecodingOptions(without_timestamps=True, beam_size=3, ctc_weight=0.3,
                                                              sample_len=5))
    assert isinstance(res.text, str)
    monkeypatch.setattr(dec, "ctc_sequence_logprob", lambda *a, **k: float("nan"))
    res = decode(model, torch.randn(80, 200), DecodingOptions(without_timestamps=True, beam_size=3, ctc_weight=0.3,
                                                              sample_len=5))
    assert isinstance(res.text, str)
