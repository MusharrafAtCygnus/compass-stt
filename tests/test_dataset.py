import json

import numpy as np
import soundfile as sf
import torch

from compass_stt.data.dataset import (IGNORE_INDEX, AugmentConfig, DurationBatchSampler, SpeechDataset, collate,
                                      read_manifest)


def _manifest(tmp_path, n=6):
    recs = []
    for i in range(n):
        p = tmp_path / f"{i}.wav"
        sf.write(p, (np.random.randn(16000 + 1000 * i) * 0.1).astype(np.float32), 16000)
        recs.append({"audio": str(p), "text": f"Sentence number {i}.", "duration": (16000 + 1000 * i) / 16000})
    m = tmp_path / "m.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in recs))
    return str(m)


def test_items_and_collate(tmp_path, tokenizer):
    recs = read_manifest([_manifest(tmp_path)])
    ds = SpeechDataset(recs, tokenizer, AugmentConfig(concat_prob=0.5, nospeech_prob=0.2), seed=3)
    batch = collate([ds[i] for i in range(len(ds))])
    assert batch["mel"].shape[0] == len(ds)
    assert batch["tokens"].shape == batch["targets"].shape
    # every planned item fits the duration the sampler was told about
    for i in range(len(ds)):
        assert batch["mel_lengths"][i] / 100 <= ds.durations()[i] + 0.05
    # the first target after <|sot|> (language / nospeech) is trained; prompts are not
    t = batch["targets"]
    assert (t != IGNORE_INDEX).any(dim=1).all()


def test_target_layout(tmp_path, tokenizer):
    recs = read_manifest([_manifest(tmp_path, 2)])
    aug = AugmentConfig(speed_prob=0, noise_prob=0, reverb_prob=0, telephone_prob=0, concat_prob=0, nospeech_prob=0,
                        timestamp_prob=0, prompt_prob=0, freq_masks=0, time_masks_per_10s=0, gain_db=0)
    ex = SpeechDataset(recs, tokenizer, aug)[0]
    tok = tokenizer
    assert ex["tokens"][:4] == [tok.sot, tok.to_language_token("en"), tok.transcribe, tok.no_timestamps]
    assert ex["targets"][0] == tok.to_language_token("en")
    assert ex["targets"][1] == IGNORE_INDEX and ex["targets"][2] == IGNORE_INDEX
    assert ex["targets"][-1] == tok.eot
    assert tok.decode(ex["ctc"]).strip() == "Sentence number 0."


def test_sampler_respects_budget():
    durs = [1.0, 2.0, 3.0, 10.0, 5.0, 1.5]
    s = DurationBatchSampler(durs, max_seconds=10.0, shuffle=False)
    batches = list(s)
    assert sorted(i for b in batches for i in b) == list(range(len(durs)))
    for b in batches:
        assert len(b) == 1 or max(durs[i] for i in b) * len(b) <= 10.0


def test_device_features_match_cpu_path(tmp_path, tokenizer):
    from compass_stt.data.dataset import NO_AUGMENT, batch_features

    recs = read_manifest([_manifest(tmp_path, 3)])
    cpu = collate([SpeechDataset(recs, tokenizer, NO_AUGMENT)[i] for i in range(3)])
    raw = collate([SpeechDataset(recs, tokenizer, NO_AUGMENT, return_audio=True)[i] for i in range(3)])
    assert torch.equal(cpu["mel_lengths"], raw["mel_lengths"])
    mel = batch_features(raw["audio"], raw["mel_lengths"], 80)
    # identical except each utterance's final frame (centred-STFT edge: reflection vs zero padding)
    for i, n in enumerate(cpu["mel_lengths"].tolist()):
        assert torch.allclose(mel[i, :, : n - 1], cpu["mel"][i, :, : n - 1], atol=1e-4)
        assert (mel[i, :, n:] == 0).all()


def test_empty_or_corrupt_audio_is_skipped(tmp_path, tokenizer, capsys):
    recs = read_manifest([_manifest(tmp_path, n=3)])
    empty = tmp_path / "empty.wav"
    sf.write(str(empty), np.zeros(0, np.float32), 16000)
    broken = tmp_path / "broken.flac"
    broken.write_bytes(b"not audio")
    recs += [dict(recs[0], audio=str(empty)), dict(recs[0], audio=str(broken))]
    aug = AugmentConfig(concat_prob=0.0, nospeech_prob=0.0, speed_prob=1.0, noise_prob=0.0)
    ds = SpeechDataset(recs, tokenizer, aug, seed=0)
    batch = collate([ds[i] for i in range(len(ds))])  # must not raise
    assert batch["mel"].shape[0] == len(ds)
    out = capsys.readouterr().out
    assert "empty.wav" in out and "broken.flac" in out


def test_locality_sampler_covers_everything_once_and_stays_local():
    durs = list(np.random.default_rng(0).uniform(1, 15, 5000))
    s = DurationBatchSampler(durs, 60, block_size=100, bucket_size=1000, seed=1)
    batches = list(s)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(5000))
    assert all(sum(durs[i] for i in b) <= 60 or len(b) == 1 for b in batches)
    blocks_per_batch = [len({i // 100 for i in b}) for b in batches]
    assert max(blocks_per_batch) <= 10  # a bucket is 10 blocks
    s.start = 7
    assert list(s) == batches[7:] and len(s) == len(batches) - 7
