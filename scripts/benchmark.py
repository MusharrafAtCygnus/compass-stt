"""Size and CPU/GPU speed of Compass presets vs. models with Whisper's exact shapes.

Weights are random (only shapes and compute matter here). The Whisper-shaped
models use Whisper's 51,865-token vocabulary, plain Transformer blocks and
fixed 30 s (3000-frame) input, just as the reference implementation pads every input.

    python scripts/benchmark.py --audio-seconds 8 --tokens 40
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compass_stt.model import PRESETS, CompassSTT, ModelDimensions  # noqa: E402

WHISPER = {
    "whisper-tiny.en": dict(n_audio_state=384, n_audio_head=6, n_audio_layer=4, n_text_state=384, n_text_head=6,
                            n_text_layer=4),
    "whisper-base.en": dict(n_audio_state=512, n_audio_head=8, n_audio_layer=6, n_text_state=512, n_text_head=8,
                            n_text_layer=6),
    "whisper-small.en": dict(n_audio_state=768, n_audio_head=12, n_audio_layer=12, n_text_state=768,
                             n_text_head=12, n_text_layer=12),
}


@torch.no_grad()
def bench(model, n_frames, n_tokens, device, reps=3):
    mel = torch.randn(1, model.dims.n_mels, n_frames, device=device)
    times_enc, times_dec = [], []
    for r in range(reps + 1):
        t0 = time.perf_counter()
        xa, mask = model.embed_audio(mel)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        cache = {}
        tok = torch.zeros(1, 3, dtype=torch.long, device=device)
        model.logits(tok, xa, mask, cache)
        for _ in range(n_tokens):
            logits = model.logits(tok[:, -1:], xa, mask, cache)
            tok = torch.cat([tok, logits[:, -1].argmax(-1, keepdim=True)], 1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        if r:  # first run is warm-up
            times_enc.append(t1 - t0)
            times_dec.append(t2 - t1)
    return sum(times_enc) / reps, sum(times_dec) / reps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio-seconds", type=float, default=8.0)
    p.add_argument("--tokens", type=int, default=40)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--models", nargs="*", default=["nano", "tiny", "base", "whisper-tiny.en", "whisper-base.en"])
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in args.models:
        if name in WHISPER:
            dims = ModelDimensions(n_vocab=51865, conv_kernel=0, **WHISPER[name])
            frames = 3000  # Whisper always encodes 30 s
        else:
            dims = ModelDimensions(n_vocab=1024 + 110 + 1501, n_ctc_vocab=1025, **PRESETS[name])
            frames = int(args.audio_seconds * 100) // 2 * 2
        model = CompassSTT(dims).eval().to(device)
        enc, dec = bench(model, frames, args.tokens, device)
        rows.append({"model": name, "params_M": round(model.num_parameters() / 1e6, 1),
                     "encode_s": round(enc, 3), "decode_s": round(dec, 3), "total_s": round(enc + dec, 3),
                     "rtf": round((enc + dec) / args.audio_seconds, 4)})
        print(json.dumps(rows[-1]), flush=True)


if __name__ == "__main__":
    main()
