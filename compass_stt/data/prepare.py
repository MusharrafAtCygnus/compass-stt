"""Build JSONL manifests from common English speech corpora.

    python -m compass_stt.data.prepare librispeech --root /data/LibriSpeech --split train-clean-100 --out train.jsonl
    python -m compass_stt.data.prepare librispeech-hf --split train-clean-100 --out-dir /data/ls --out train.jsonl
    python -m compass_stt.data.prepare commonvoice --root /data/cv-corpus/en --split train --out cv_train.jsonl
    python -m compass_stt.data.prepare folder --root /data/my_audio --out mine.jsonl   # x.wav + x.txt pairs
    python -m compass_stt.data.prepare hf --dataset openslr/librispeech_asr --config clean --split train.100 \
        --out-dir /data/ls100 --out ls100.jsonl                                          # Hugging Face datasets

LibriSpeech transcripts are upper case without punctuation; the training text
is lower-cased and sentence-cased so the model's output style stays consistent.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from typing import Iterator, Optional


def _duration(path: str) -> Optional[float]:
    try:
        import soundfile as sf

        return float(sf.info(path).duration)
    except Exception:
        try:
            from ..audio import SAMPLE_RATE, load_audio

            return len(load_audio(path)) / SAMPLE_RATE
        except Exception:
            return None


def sentence_case(text: str) -> str:
    text = " ".join(text.split()).lower()
    if not text:
        return text
    text = text.replace(" i ", " I ").replace(" i'", " I'")
    if text.startswith("i ") or text.startswith("i'"):
        text = "I" + text[1:]
    return text[0].upper() + text[1:]


def librispeech(root: str, split: str) -> Iterator[dict]:
    base = os.path.join(root, split) if os.path.isdir(os.path.join(root, split)) else root
    for trans in sorted(glob.glob(os.path.join(base, "*", "*", "*.trans.txt"))):
        d = os.path.dirname(trans)
        with open(trans) as f:
            for line in f:
                uid, text = line.strip().split(" ", 1)
                path = os.path.join(d, uid + ".flac")
                dur = _duration(path)
                if dur:
                    yield {"audio": os.path.abspath(path), "text": sentence_case(text), "duration": round(dur, 3),
                           "language": "en", "speaker": uid.split("-")[0]}


def commonvoice(root: str, split: str) -> Iterator[dict]:
    tsv = os.path.join(root, f"{split}.tsv")
    with open(tsv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            path = os.path.join(root, "clips", row["path"])
            dur = _duration(path)
            if dur and row.get("sentence"):
                yield {"audio": os.path.abspath(path), "text": row["sentence"].strip(), "duration": round(dur, 3),
                       "language": "en", "speaker": row.get("client_id", "")[:12]}


def folder(root: str) -> Iterator[dict]:
    exts = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus")
    for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        if not path.lower().endswith(exts):
            continue
        txt = os.path.splitext(path)[0] + ".txt"
        if not os.path.exists(txt):
            continue
        with open(txt, encoding="utf-8") as f:
            text = " ".join(f.read().split())
        dur = _duration(path)
        if dur and text:
            yield {"audio": os.path.abspath(path), "text": text, "duration": round(dur, 3), "language": "en"}


def huggingface(dataset: str, config: Optional[str], split: str, out_dir: str, text_column: Optional[str]
                ) -> Iterator[dict]:
    """Export a Hugging Face audio dataset to FLAC files + manifest (needs `datasets`)."""
    import numpy as np
    import soundfile as sf
    from datasets import Audio, load_dataset

    from ..audio import SAMPLE_RATE

    ds = load_dataset(dataset, config, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    os.makedirs(out_dir, exist_ok=True)
    for i, ex in enumerate(ds):
        col = text_column or next(c for c in ("text", "sentence", "transcription", "normalized_text") if c in ex)
        text = ex[col]
        if text.isupper():
            text = sentence_case(text)
        audio = np.asarray(ex["audio"]["array"], dtype=np.float32)
        sub = os.path.join(out_dir, f"{i // 1000:05d}")
        os.makedirs(sub, exist_ok=True)
        path = os.path.join(sub, f"{i:08d}.flac")
        sf.write(path, audio, SAMPLE_RATE)
        yield {"audio": os.path.abspath(path), "text": text, "duration": round(len(audio) / SAMPLE_RATE, 3),
               "language": "en"}


LIBRISPEECH_HF = {  # OpenSLR split name -> (config, split) in the Hugging Face "openslr/librispeech_asr" mirror
    "train-clean-100": ("clean", "train.100"), "train-clean-360": ("clean", "train.360"),
    "train-other-500": ("other", "train.500"), "dev-clean": ("clean", "validation"),
    "dev-other": ("other", "validation"), "test-clean": ("clean", "test"), "test-other": ("other", "test"),
}


def librispeech_hf(split: str, out_dir: str, repo: str = "openslr/librispeech_asr") -> Iterator[dict]:
    """Fetch a LibriSpeech split from the Hugging Face mirror (fast from cloud machines).

    The audio is stored there as the original FLAC bytes, which are written to disk
    unchanged (no decode/re-encode), so this is bound by download speed only.
    """
    import io

    import soundfile as sf
    from datasets import Audio, load_dataset

    config, hf_split = LIBRISPEECH_HF[split]
    ds = load_dataset(repo, config, split=hf_split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    root = os.path.join(out_dir, split)
    for i, ex in enumerate(ds):
        audio = ex["audio"]
        data = audio.get("bytes")
        if data is None and audio.get("path") and os.path.exists(audio["path"]):
            with open(audio["path"], "rb") as f:
                data = f.read()
        if not data:
            continue
        uid = str(ex.get("id") or i)
        spk = str(ex.get("speaker_id", uid.split("-")[0]))
        sub = os.path.join(root, spk)
        os.makedirs(sub, exist_ok=True)
        path = os.path.join(sub, uid + ".flac")
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(data)
        try:
            dur = float(sf.info(path).duration)
        except Exception:
            dur = float(sf.info(io.BytesIO(data)).duration)
        yield {"audio": os.path.abspath(path), "text": sentence_case(ex["text"]), "duration": round(dur, 3),
               "language": "en", "speaker": spk}


def main(argv=None):
    p = argparse.ArgumentParser(description="Create a JSONL training manifest")
    p.add_argument("kind", choices=["librispeech", "librispeech-hf", "commonvoice", "folder", "hf"])
    p.add_argument("--root")
    p.add_argument("--split", default="train")
    p.add_argument("--dataset")
    p.add_argument("--config", default=None)
    p.add_argument("--text-column", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--max-duration", type=float, default=30.0)
    args = p.parse_args(argv)

    if args.kind == "librispeech":
        it = librispeech(args.root, args.split)
    elif args.kind == "librispeech-hf":
        it = librispeech_hf(args.split, args.out_dir or "librispeech")
    elif args.kind == "commonvoice":
        it = commonvoice(args.root, args.split)
    elif args.kind == "folder":
        it = folder(args.root)
    else:
        it = huggingface(args.dataset, args.config, args.split, args.out_dir or "hf_audio", args.text_column)
    n = hours = 0
    with open(args.out, "w") as f:
        for rec in it:
            if rec["duration"] > args.max_duration:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            hours += rec["duration"] / 3600
            if n % (1000 if args.kind == "librispeech-hf" else 5000) == 0:
                print(f"{n} utterances, {hours:.1f} h", file=sys.stderr)
    print(f"wrote {n} utterances ({hours:.1f} h) to {args.out}")


if __name__ == "__main__":
    main()
