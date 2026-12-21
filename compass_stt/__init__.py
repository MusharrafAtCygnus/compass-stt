"""Compass STT: a compact Whisper-style speech-to-text model."""

from __future__ import annotations

import os
from typing import Optional, Union

import torch

from .audio import load_audio, log_mel_spectrogram, pad_or_trim
from .decoding import DecodingOptions, DecodingResult, decode, detect_language
from .model import PRESETS, CompassSTT, ModelDimensions
from .tokenizer import Tokenizer

__version__ = "0.1.0"


def save_checkpoint(model: CompassSTT, path: str, extra: Optional[dict] = None, half: bool = False) -> None:
    state = model.state_dict()
    if half:
        state = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
    ckpt = {
        "dims": model.dims.to_dict(),
        "model_state_dict": state,
        "tokenizer": model.tokenizer.state_dict(),
        "format": "compass-stt/1",
    }
    if extra:
        ckpt.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def load_model(path: str, device: Optional[Union[str, torch.device]] = None, state_key: str = "model_state_dict"
               ) -> CompassSTT:
    """Load a Compass STT checkpoint (``.pt``) onto ``device`` (default: CUDA if available)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    dims = ModelDimensions(**ckpt["dims"])
    model = CompassSTT(dims)
    state = ckpt.get("ema_state_dict") if state_key == "ema" and "ema_state_dict" in ckpt else ckpt[state_key]
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.tokenizer = Tokenizer.from_state_dict(ckpt["tokenizer"])
    model.eval()
    return model.to(device)


def transcribe(model: CompassSTT, audio, **kwargs):
    from .transcribe import transcribe as _t

    return _t(model, audio, **kwargs)


__all__ = [
    "CompassSTT", "ModelDimensions", "PRESETS", "Tokenizer", "DecodingOptions", "DecodingResult", "decode",
    "detect_language", "load_audio", "log_mel_spectrogram", "pad_or_trim", "load_model", "save_checkpoint",
    "transcribe",
]
