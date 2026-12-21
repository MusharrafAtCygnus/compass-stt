"""Audio loading and log-Mel feature extraction.

Front end (deliberately the same as Whisper's, so the feature space is
familiar): 16 kHz mono audio, a 25 ms Hann window (n_fft=400), a 10 ms hop
(160 samples), 80 (or 128) Slaney-normalised Mel bins, log10 compression with a
dynamic range of 8 decades and a fixed affine rescale to roughly [-1, 1].
"""

from __future__ import annotations

import functools
import shutil
import subprocess
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_LENGTH = 30  # seconds per decoding window
N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE  # 480000 samples in a window
N_FRAMES = N_SAMPLES // HOP_LENGTH  # 3000 Mel frames in a window
N_SAMPLES_PER_TOKEN = HOP_LENGTH * 2  # the conv stem downsamples by 2
FRAMES_PER_SECOND = SAMPLE_RATE // HOP_LENGTH  # 100 Mel frames per second
TOKENS_PER_SECOND = SAMPLE_RATE // N_SAMPLES_PER_TOKEN  # 50 encoder frames / s
TIME_PRECISION = 1.0 / TOKENS_PER_SECOND  # 0.02 s per timestamp token


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=8)
def _resampler(orig_sr: int, target_sr: int):
    import torchaudio.transforms as AT

    return AT.Resample(orig_sr, target_sr)


def _resample_np(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    t = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    with torch.no_grad():
        return _resampler(int(orig_sr), int(target_sr))(t).numpy()


def _load_ffmpeg(path: str, sr: int) -> np.ndarray:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to decode this file but was not found on PATH")
    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0", "-i", path,
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sr), "-",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:  # pragma: no cover - depends on file
        raise RuntimeError(f"Failed to load audio: {e.stderr.decode(errors='ignore')}") from e
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load any audio file as a mono float32 waveform in [-1, 1] at ``sr`` Hz.

    WAV/FLAC/OGG are read with ``soundfile`` when available; anything else
    (mp3, m4a, video containers, ...) goes through ffmpeg.
    """
    try:
        import soundfile as sf

        data, file_sr = sf.read(path, dtype="float32", always_2d=True)
        data = data.mean(axis=1)
        return _resample_np(data, file_sr, sr).astype(np.float32)
    except Exception:
        return _load_ffmpeg(path, sr)


def pad_or_trim(array: Union[np.ndarray, torch.Tensor], length: int = N_SAMPLES, *, axis: int = -1):
    """Zero-pad or trim ``array`` along ``axis`` to exactly ``length``."""
    if torch.is_tensor(array):
        if array.shape[axis] > length:
            array = array.index_select(axis, torch.arange(length, device=array.device))
        if array.shape[axis] < length:
            pad = [(0, 0)] * array.ndim
            pad[axis] = (0, length - array.shape[axis])
            array = F.pad(array, [p for sizes in pad[::-1] for p in sizes])
        return array
    if array.shape[axis] > length:
        array = array.take(indices=range(length), axis=axis)
    if array.shape[axis] < length:
        pad = [(0, 0)] * array.ndim
        pad[axis] = (0, length - array.shape[axis])
        array = np.pad(array, pad)
    return array


# ---------------------------------------------------------------------------
# Mel filterbank (Slaney scale + Slaney area normalisation, as librosa's default)
# ---------------------------------------------------------------------------

def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    f = np.asanyarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    log_t = f >= min_log_hz
    mels = np.where(log_t, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asanyarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    freqs = f_sp * m
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    log_t = m >= min_log_mel
    return np.where(log_t, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)


def mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = 80) -> np.ndarray:
    """Return a ``(n_mels, n_fft // 2 + 1)`` Slaney Mel filterbank."""
    fftfreqs = np.linspace(0, sr / 2, 1 + n_fft // 2)
    mel_pts = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2.0), n_mels + 2))
    fdiff = np.diff(mel_pts)
    ramps = mel_pts[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_pts[2 : n_mels + 2] - mel_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


@functools.lru_cache(maxsize=None)
def _mel_filters(device: str, n_mels: int) -> torch.Tensor:
    return torch.from_numpy(mel_filterbank(n_mels=n_mels)).to(device)


@functools.lru_cache(maxsize=None)
def _window(device: str) -> torch.Tensor:
    return torch.hann_window(N_FFT).to(device)


def log_mel_spectrogram(
    audio: Union[str, np.ndarray, torch.Tensor],
    n_mels: int = 80,
    padding: int = 0,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Compute the normalised log-Mel spectrogram.

    ``audio`` may be a path, or a waveform of shape ``(T,)`` or ``(B, T)``.
    Returns ``(n_mels, n_frames)`` (or ``(B, n_mels, n_frames)``) where
    ``n_frames = (T + padding) // HOP_LENGTH``.
    """
    if isinstance(audio, str):
        audio = load_audio(audio)
    if not torch.is_tensor(audio):
        audio = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    if device is not None:
        audio = audio.to(device)
    if padding > 0:
        audio = F.pad(audio, (0, padding))
    dev = str(audio.device)
    stft = torch.stft(audio.float(), N_FFT, HOP_LENGTH, window=_window(dev), return_complex=True)
    magnitudes = stft[..., :-1].abs() ** 2
    mel = _mel_filters(dev, n_mels) @ magnitudes
    log_spec = torch.clamp(mel, min=1e-10).log10()
    peak = log_spec.amax(dim=(-2, -1), keepdim=True)
    log_spec = torch.maximum(log_spec, peak - 8.0)
    return (log_spec + 4.0) / 4.0


def num_frames(n_samples: int) -> int:
    """Number of Mel frames produced for ``n_samples`` of audio."""
    return n_samples // HOP_LENGTH
