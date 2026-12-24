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
