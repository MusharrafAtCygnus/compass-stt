"""The sync-free training paths must compute exactly what the straightforward versions did."""
import copy

import torch

from compass_stt.audio import log_mel_spectrogram
from compass_stt.data.dataset import AugmentConfig, batch_features
from compass_stt.train import EMA


def _reference_batch_features(audio, mel_lengths, n_mels, aug, apply_aug=None, generator=None):
    # the original one-utterance-at-a-time implementation
    mel = log_mel_spectrogram(audio, n_mels=n_mels)
    B, F_, T = mel.shape
    valid = torch.arange(T)[None, :] < mel_lengths[:, None]
    mel = mel * valid[:, None, :]
    for i in range(B):
        if apply_aug is not None and not bool(apply_aug[i]):
            continue
        n = int(mel_lengths[i])
        fill = mel[i, :, :n].mean()
        for _ in range(aug.freq_masks):
            w = int(torch.randint(0, aug.freq_width + 1, (1,), generator=generator))
            if w:
                f0 = int(torch.randint(0, max(1, F_ - w), (1,), generator=generator))
                mel[i, f0 : f0 + w, :n] = fill
        n_time = int(aug.time_masks_per_10s * n / 1000.0 + float(torch.rand(1, generator=generator)))
        max_w = max(1, int(aug.time_width * n))
        for _ in range(n_time):
            w = int(torch.randint(0, max_w + 1, (1,), generator=generator))
            if w:
                t0 = int(torch.randint(0, max(1, n - w), (1,), generator=generator))
                mel[i, :, t0 : t0 + w] = fill
    return mel


def test_vectorised_specaugment_matches_reference():
    torch.manual_seed(0)
    secs = [3.0, 7.5, 1.2, 5.0]
    n = int(max(secs) * 16000)
    audio = torch.zeros(len(secs), n)
    for i, s in enumerate(secs):
        audio[i, : int(s * 16000)] = torch.randn(int(s * 16000)) * 0.1
    mel_lengths = torch.tensor([int(s * 100) for s in secs])
    aug = AugmentConfig()
    apply = torch.tensor([True, True, False, True])
    for seed in range(5):
        ref = _reference_batch_features(audio, mel_lengths, 80, aug, apply, torch.Generator().manual_seed(seed))
        new = batch_features(audio, mel_lengths, 80, aug, apply, torch.Generator().manual_seed(seed))
        assert torch.allclose(ref, new, atol=1e-5), (seed, (ref - new).abs().max())
    # without augmentation the masks are skipped entirely
    plain = batch_features(audio, mel_lengths, 80, None)
    assert torch.allclose(plain, _reference_batch_features(audio, mel_lengths, 80, AugmentConfig(freq_masks=0,
                                                                                                  time_masks_per_10s=0)))


def test_encoder_cpu_lengths_match(model):
    torch.manual_seed(0)
    mel = torch.randn(3, model.dims.n_mels, 400)
    for lengths in (torch.tensor([400, 250, 120]), torch.tensor([400, 400, 400])):
        a, ma = model.encoder(mel, lengths)
        b, mb = model.encoder(mel, lengths.clone())  # CPU path decides padding on the host
        assert torch.allclose(a, b) and ((ma is None) == (mb is None))
    _, mfull = model.encoder(mel, torch.tensor([400, 400, 400]))
    assert mfull is None


def test_foreach_ema_matches_loop(model):
    m = copy.deepcopy(model)
    fast, slow = EMA(m, 0.999), EMA(m, 0.999)
    for step in range(3):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.01)
        fast.update(m, step)
        d = min(slow.decay, (1 + step) / (10 + step))
        for k, v in m.state_dict().items():
            if k in slow.shadow:
                slow.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
    for k in slow.shadow:
        assert torch.allclose(fast.shadow[k], slow.shadow[k], atol=1e-6), k
    # replacing the shadow (as resuming does) must not keep updating the old tensors
    fast.shadow = {k: v.clone() for k, v in fast.shadow.items()}
    before = {k: v.clone() for k, v in fast.shadow.items()}
    fast.update(m, 10)
    assert any(not torch.equal(before[k], fast.shadow[k]) for k in before)


def test_async_checkpoint_writer_snapshots_before_returning(tmp_path):
    from compass_stt.train import AsyncCheckpointWriter

    w = torch.nn.Parameter(torch.ones(4))
    writer = AsyncCheckpointWriter()
    path = str(tmp_path / "ckpt.pt")
    writer.submit({"w": w, "nested": {"xs": [w * 2]}, "step": 3}, path)
    with torch.no_grad():
        w.add_(100.0)  # training keeps going while the file is written
    writer.wait()
    got = torch.load(path, weights_only=True)
    assert got["step"] == 3
    assert torch.equal(got["w"], torch.ones(4))
    assert torch.equal(got["nested"]["xs"][0], torch.full((4,), 2.0))
    assert not (tmp_path / "ckpt.pt.tmp").exists()


def test_async_checkpoint_writer_reports_failures(tmp_path):
    import pytest

    from compass_stt.train import AsyncCheckpointWriter

    writer = AsyncCheckpointWriter()
    bad = tmp_path / "file"
    bad.write_text("x")
    writer.submit({"a": torch.zeros(1)}, str(bad / "sub" / "ckpt.pt"))  # parent is a file
    with pytest.raises(RuntimeError, match="checkpoint write failed"):
        writer.wait()


def test_process_priority_is_safe_to_call():
    import sys

    from compass_stt import process_priority as pp

    res = pp.prefer_fast_cores("normal")  # normal: do not change the test runner's priority
    if sys.platform == "win32":
        assert res["power_throttling_off"] is True
        assert res["priority"] == "normal"
    else:
        assert res == {"power_throttling_off": False, "priority": None}
    pp.worker_init(0)
