"""Evaluate a checkpoint on a manifest: WER/CER, real-time factor.

    python -m compass_stt.evaluate --model best.pt --manifest test.jsonl --beam-size 5
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from . import load_model
from .data.dataset import NO_AUGMENT, SpeechDataset, collate, read_manifest
from .decoding import DecodingOptions, ctc_greedy_decode, decode
from .metrics import wer
from .normalizers import EnglishTextNormalizer


@torch.no_grad()
def evaluate_manifest(model, records, beam_size=1, batch_size=16, ctc_weight=0.0, mode="attention",
                      limit=None, progress=False):
    recs = records[:limit] if limit else records
    tok = model.tokenizer
    ds = SpeechDataset(recs, tok, NO_AUGMENT, n_mels=model.dims.n_mels)
    order = sorted(range(len(recs)), key=lambda i: float(recs[i].get("duration", 0)))
    hyps = [""] * len(recs)
    audio_s = sum(float(r.get("duration", 0)) for r in recs)
    t0 = time.time()
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        batch = collate([ds[i] for i in idx])
        mel, lengths = batch["mel"].to(model.device), batch["mel_lengths"].to(model.device)
        if mode == "ctc":
            _, mask, ctc_logits = model.embed_audio(mel, lengths, return_ctc=True)
            out = ctc_greedy_decode(ctc_logits, mask.sum(-1) if mask is not None else None, tok)
        else:
            res = decode(model, mel, DecodingOptions(without_timestamps=True, beam_size=beam_size,
                                                     ctc_weight=ctc_weight), mel_lengths=lengths)
            out = [r.text for r in res]
        for i, h in zip(idx, out):
            hyps[i] = h
        if progress:
            print(f"\r{min(s + batch_size, len(order))}/{len(order)}", end="", flush=True)
    elapsed = time.time() - t0
    if progress:
        print()
    refs = [r["text"] for r in recs]
    m = wer(refs, hyps, EnglishTextNormalizer())
    m["rtf"] = elapsed / max(audio_s, 1e-6)
    m["n"] = len(recs)
    m["audio_hours"] = audio_s / 3600
    return m, refs, hyps


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", nargs="+", required=True)
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--ctc-weight", type=float, default=0.0)
    p.add_argument("--mode", choices=["attention", "ctc"], default="attention")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--dump", default=None, help="write per-utterance ref/hyp JSONL here")
    p.add_argument("--quantize", choices=["int8"], default=None, help="dynamic int8 linear layers (CPU)")
    args = p.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    model = load_model(args.model, args.device or ("cpu" if args.quantize else None), quantize=args.quantize)
    for man in args.manifest:
        recs = read_manifest([man])
        m, refs, hyps = evaluate_manifest(model, recs, args.beam_size, args.batch_size, args.ctc_weight, args.mode,
                                          args.limit, progress=True)
        print(json.dumps({"manifest": man, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}}))
        if args.dump:
            with open(args.dump, "a") as f:
                for r, h in zip(refs, hyps):
                    f.write(json.dumps({"manifest": man, "ref": r, "hyp": h}) + "\n")


if __name__ == "__main__":
    main()
