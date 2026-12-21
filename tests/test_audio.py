import numpy as np
import torch

from compass_stt.audio import HOP_LENGTH, N_SAMPLES, SAMPLE_RATE, log_mel_spectrogram, mel_filterbank, pad_or_trim


def test_filterbank_shape_and_coverage():
    fb = mel_filterbank(n_mels=80)
    assert fb.shape == (80, 201)
    assert (fb >= 0).all()
    assert (fb.sum(axis=1) > 0).all()  # every filter has support


def test_log_mel_shape_and_range():
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    mel = log_mel_spectrogram(x)
    assert mel.shape == (80, SAMPLE_RATE // HOP_LENGTH)
    assert mel.max() <= 1.5 and mel.min() >= -1.5
    # 440 Hz tone: energy concentrated in low Mel bins
    assert mel[:20].mean() > mel[60:].mean()


def test_batch_matches_single():
    x = torch.randn(2, 8000) * 0.1
    batch = log_mel_spectrogram(x)
    assert batch.shape == (2, 80, 50)
    assert torch.allclose(batch[0], log_mel_spectrogram(x[0]), atol=1e-5)


def test_pad_or_trim():
    assert pad_or_trim(np.zeros(10)).shape == (N_SAMPLES,)
    assert pad_or_trim(torch.zeros(N_SAMPLES + 5)).shape == (N_SAMPLES,)
