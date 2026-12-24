"""Telephone audio: G.711 codecs and a simulated phone line.

* :func:`mulaw_decode` / :func:`alaw_decode` turn 8-bit G.711 bytes (what SIP trunks,
  Twilio Media Streams and most contact-centre platforms send) into float audio.
* :func:`telephone_channel` degrades 16 kHz training audio the way a phone call does:
  narrowband (8 kHz) resampling, the 300-3400 Hz voice band, G.711 companding, packet
  loss with simple concealment and occasional clipping. Training on it is what lets a
  model trained on wideband corpora cope with calls.

Everything is plain numpy so it runs in data-loader workers and in the server.
"""

from __future__ import annotations

import functools
from typing import Optional

import numpy as np

MU = 255.0
A = 87.6


# --------------------------------------------------------------------------- G.711
@functools.lru_cache(maxsize=1)
def _mulaw_table() -> np.ndarray:
    """ITU-T G.711 mu-law byte -> linear float in [-1, 1] (bit-exact decoder)."""
    u = ~np.arange(256, dtype=np.uint8)
    sign = (u & 0x80) != 0
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    magnitude = ((mantissa.astype(np.int32) << 3) + 0x84) << exponent.astype(np.int32)
    sample = magnitude - 0x84
    return (np.where(sign, -sample, sample) / 32768.0).astype(np.float32)


@functools.lru_cache(maxsize=1)
def _alaw_table() -> np.ndarray:
    """ITU-T G.711 A-law byte -> linear float in [-1, 1] (bit-exact decoder)."""
    a = np.arange(256, dtype=np.uint8) ^ 0x55
    sign = (a & 0x80) != 0
    exponent = ((a >> 4) & 0x07).astype(np.int32)
    mantissa = (a & 0x0F).astype(np.int32)
    sample = np.where(exponent == 0, (mantissa << 4) + 8, ((mantissa << 4) + 0x108) << np.maximum(exponent - 1, 0))
    return (np.where(sign, sample, -sample) / 32768.0).astype(np.float32)


def mulaw_decode(data: bytes) -> np.ndarray:
    return _mulaw_table()[np.frombuffer(data, dtype=np.uint8)]


def alaw_decode(data: bytes) -> np.ndarray:
    return _alaw_table()[np.frombuffer(data, dtype=np.uint8)]


def mulaw_compand(x: np.ndarray) -> np.ndarray:
    """Encode + decode with 8-bit mu-law (the quantisation noise of a G.711 call)."""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    y = np.round((y + 1.0) * 127.5) / 127.5 - 1.0
    return (np.sign(y) * np.expm1(np.abs(y) * np.log1p(MU)) / MU).astype(np.float32)


def alaw_compand(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -1.0, 1.0)
    ax = np.abs(x)
    la = 1.0 + np.log(A)
    y = np.where(ax < 1.0 / A, A * ax / la, (1.0 + np.log(np.maximum(A * ax, 1e-12))) / la)
    y = np.round(y * 127.0) / 127.0
    out = np.where(y < 1.0 / la, y * la / A, np.exp(y * la - 1.0) / A)
    return (np.sign(x) * out).astype(np.float32)


def pcm16_decode(data: bytes) -> np.ndarray:
    if len(data) % 2:
        data = data[:-1]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float32_decode(data: bytes) -> np.ndarray:
    if len(data) % 4:
        data = data[: len(data) - len(data) % 4]
    return np.frombuffer(data, dtype="<f4").astype(np.float32)


DECODERS = {"pcm_s16le": pcm16_decode, "linear16": pcm16_decode, "mulaw": mulaw_decode, "ulaw": mulaw_decode,
            "alaw": alaw_decode, "float32": float32_decode, "pcm_f32le": float32_decode}


def decode_bytes(data: bytes, encoding: str) -> np.ndarray:
    try:
        return DECODERS[encoding.lower()](data)
    except KeyError:
        raise ValueError(f"unsupported encoding {encoding!r}; use one of {', '.join(sorted(DECODERS))}") from None


# --------------------------------------------------------------------------- simulated call
def _band(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    """Zero-phase FFT band-pass with short raised-cosine skirts."""
    n = len(x)
    if n < 16:
        return x
    nfft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(x, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    g = np.ones_like(f)
    w = 100.0
    g[f < lo - w] = 0.0
    m = (f >= lo - w) & (f < lo)
    g[m] = 0.5 - 0.5 * np.cos(np.pi * (f[m] - (lo - w)) / w)
    g[f > hi + w] = 0.0
    m = (f > hi) & (f <= hi + w)
    g[m] = 0.5 + 0.5 * np.cos(np.pi * (f[m] - hi) / w)
    return np.fft.irfft(spec * g, nfft)[:n].astype(np.float32)


def _resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    from .audio import _resample_np

    return _resample_np(np.ascontiguousarray(x, dtype=np.float32), a, b)


def packet_loss(x: np.ndarray, sr: int, rate: float, rng: np.random.Generator, frame_ms: float = 20.0) -> np.ndarray:
    """Drop ``rate`` of the 20 ms frames, in short bursts, concealed by repeating the last
    good frame at falling gain (what a basic jitter buffer does)."""
    x = x.copy()
    fl = int(sr * frame_ms / 1000)
    n = len(x) // fl
    if n < 3 or rate <= 0:
        return x
    lost = np.zeros(n, bool)
    i = 0
    while i < n:
        if rng.random() < rate / 2.0:  # bursts average two frames
            burst = int(rng.integers(1, 4))
            lost[i : i + burst] = True
            i += burst
        i += 1
    last = np.zeros(fl, np.float32)
    run = 0
    for k in range(n):
        seg = slice(k * fl, (k + 1) * fl)
        if lost[k]:
            run += 1
            x[seg] = last * (0.5 ** run)
        else:
            run = 0
            last = x[seg].copy()
    return x


def telephone_channel(x: np.ndarray, rng: np.random.Generator, sr: int = 16000,
                      codec: Optional[str] = None) -> np.ndarray:
    """Make 16 kHz audio sound like it went through a phone call; returns 16 kHz audio of
    the same length."""
    n = len(x)
    y = _resample(x, sr, 8000)
    lo = float(rng.uniform(200.0, 400.0))
    hi = float(rng.uniform(3200.0, 3500.0))
    y = _band(y, 8000, lo, hi)
    peak = np.abs(y).max() + 1e-8
    # telephone levels are set by AGC: normalise, sometimes too hot (clipping)
    y = y / peak * float(rng.uniform(0.3, 0.95))
    if rng.random() < 0.1:
        y = np.clip(y * float(rng.uniform(1.5, 3.0)), -1.0, 1.0)
    codec = codec or ("mulaw" if rng.random() < 0.7 else "alaw")
    y = mulaw_compand(y) if codec == "mulaw" else alaw_compand(y)
    if rng.random() < 0.3:
        y = packet_loss(y, 8000, float(rng.uniform(0.01, 0.06)), rng)
    out = _resample(y, 8000, sr)
    if len(out) < n:
        out = np.pad(out, (0, n - len(out)))
    return out[:n].astype(np.float32)
