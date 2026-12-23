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


def checkpoint_dict(model: CompassSTT, extra: Optional[dict] = None, half: bool = False) -> dict:
    """The checkpoint payload that :func:`save_checkpoint` writes."""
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
    return ckpt


def write_checkpoint(ckpt: dict, path: str) -> None:
    """Write a checkpoint payload atomically (temp file, then rename)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def save_checkpoint(model: CompassSTT, path: str, extra: Optional[dict] = None, half: bool = False) -> None:
    write_checkpoint(checkpoint_dict(model, extra, half), path)


def load_model(path: str, device: Optional[Union[str, torch.device]] = None, state_key: str = "model_state_dict",
               quantize: Optional[str] = None) -> CompassSTT:
    """Load a Compass STT checkpoint (``.pt``) onto ``device`` (default: CUDA if available).

    The checkpoint is read with ``weights_only=True``: tensors, numbers, strings and bytes only,
    so a tampered file cannot execute code on load.

    ``quantize="int8"`` (CPU only) converts every linear layer to dynamic int8, for cheaper
    CPU serving. Measure the speed/WER trade-off on your own audio before relying on it.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    dims = ModelDimensions(**ckpt["dims"])
    model = CompassSTT(dims)
    state = ckpt.get("ema_state_dict") if state_key == "ema" and "ema_state_dict" in ckpt else ckpt[state_key]
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.tokenizer = Tokenizer.from_state_dict(ckpt["tokenizer"])
    model.eval()
    if quantize:
        if quantize != "int8":
            raise ValueError(f"unsupported quantize={quantize!r} (supported: 'int8')")
        if torch.device(device).type != "cpu":
            raise ValueError("int8 quantization is for CPU inference; use device='cpu'")
        return quantize_int8(model)
    return model.to(device)


def quantize_int8(model: CompassSTT) -> CompassSTT:
    """Dynamic int8 quantization of all linear layers (CPU). Returns the model, changed in place."""
    from .model import Linear as _CompassLinear

    # torch's dynamic quantizer only accepts plain nn.Linear; the Compass subclass only adds a dtype cast
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if type(child) is _CompassLinear:
                plain = torch.nn.Linear(child.in_features, child.out_features, bias=child.bias is not None)
                plain.load_state_dict(child.state_dict())
                setattr(parent, name, plain)
    tokenizer = model.tokenizer
    model = torch.ao.quantization.quantize_dynamic(model.cpu(), {torch.nn.Linear}, dtype=torch.qint8)
    model.tokenizer = tokenizer
    return model.eval()


def transcribe(model: CompassSTT, audio, **kwargs):
    from .transcribe import transcribe as _t

    return _t(model, audio, **kwargs)


__all__ = [
    "CompassSTT", "ModelDimensions", "PRESETS", "Tokenizer", "DecodingOptions", "DecodingResult", "decode",
    "detect_language", "load_audio", "log_mel_spectrogram", "pad_or_trim", "load_model", "save_checkpoint",
    "transcribe",
]
