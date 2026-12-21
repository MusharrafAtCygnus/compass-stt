"""Synthetic speech corpus generation with eSpeak NG (+ MBROLA voices when installed).

This exists so the whole pipeline can be trained end-to-end on a machine with no
access to large speech corpora. It is a bootstrap/debugging corpus, not a
substitute for real recordings: a model trained only on it will not generalise
well to natural human speech. Use ``compass_stt.data.prepare`` for real corpora.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional, Sequence, Tuple

import numpy as np

ACCENTS = ["en-us", "en-gb", "en-gb-x-rp", "en-gb-scotland", "en-029", "en-gb-x-gbclan", "en-gb-x-gbcwmd",
           "en-us-nyc"]
VARIANTS = ["", "m1", "m2", "m3", "m4", "m5", "m7", "m8", "f1", "f2", "f3", "f5", "klatt", "klatt2", "klatt4",
            "klatt5", "klatt6", "adam", "Alex", "Alicia", "Andy", "Annie", "aunty", "belinda", "benjamin", "caleb",
            "david", "ed", "edward", "Gene", "john", "Lee", "linda", "max", "Michael", "Mike", "norbert", "paul",
            "quincy", "rob", "robert", "steph", "steph2", "travis", "victor", "zac", "grandma", "grandpa", "shelby",
            "croak", "iven", "Jacky", "boris"]
MBROLA = ["mb-us1", "mb-us2", "mb-en1"]

# kept out of training to measure generalisation to unseen voices
HELDOUT_VARIANTS = ["m6", "f4", "klatt3", "Annie2_unused", "steph3", "mb-us3"]


def available_mbrola() -> List[str]:
    found = []
    for v in MBROLA + ["mb-us3"]:
        name = {"mb-us1": "us1", "mb-us2": "us2", "mb-us3": "us3", "mb-en1": "en1"}[v]
        if os.path.exists(f"/usr/share/mbrola/{name}") or os.path.exists(f"/usr/share/mbrola/{name}/{name}"):
            found.append(v)
    return found


def random_voice(rng: random.Random, heldout: bool = False) -> Tuple[str, int, int, int]:
    """Return (voice spec, words-per-minute, pitch, word gap)."""
    if heldout:
        pool = [v for v in HELDOUT_VARIANTS if not v.startswith("mb-") and not v.endswith("_unused")]
        mb = [v for v in HELDOUT_VARIANTS if v.startswith("mb-") and v in available_mbrola()]
        if mb and rng.random() < 0.25:
            voice = rng.choice(mb)
        else:
            voice = f"{rng.choice(ACCENTS)}+{rng.choice(pool)}"
    else:
        mb = [v for v in MBROLA if v in available_mbrola()]
        if mb and rng.random() < 0.2:
            voice = rng.choice(mb)
        else:
            var = rng.choice(VARIANTS)
            voice = rng.choice(ACCENTS) + (f"+{var}" if var else "")
    wpm = int(np.clip(rng.gauss(165, 25), 110, 240))
    pitch = rng.randint(20, 80)
    gap = rng.choice([0, 0, 0, 1, 2])
    return voice, wpm, pitch, gap


def synthesize(text: str, voice: str, wpm: int, pitch: int, gap: int, sr: int = 16000) -> Optional[np.ndarray]:
    import soundfile as sf

    from ..audio import _resample_np

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        cmd = ["espeak-ng", "-v", voice, "-s", str(wpm), "-p", str(pitch), "-g", str(gap), "-w", tmp.name, "--", text]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            return None
        try:
            audio, file_sr = sf.read(tmp.name, dtype="float32")
        except Exception:
            return None
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) == 0:
        return None
    audio = _resample_np(audio, file_sr, sr)
    # trim leading/trailing digital silence, keep ~50 ms
    nz = np.nonzero(np.abs(audio) > 1e-3)[0]
    if len(nz) == 0:
        return None
    a, b = max(0, nz[0] - 800), min(len(audio), nz[-1] + 800)
    audio = audio[a:b]
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.9
    return audio.astype(np.float32)


def _worker(args):
    idx, text, out_dir, seed, heldout = args
    import soundfile as sf
    import torch

    torch.set_num_threads(1)

    rng = random.Random(seed)
    for _ in range(3):
        voice, wpm, pitch, gap = random_voice(rng, heldout)
        audio = synthesize(text, voice, wpm, pitch, gap)
        if audio is not None and 0.3 < len(audio) / 16000 < 29.0:
            sub = os.path.join(out_dir, f"{idx // 1000:04d}")
            os.makedirs(sub, exist_ok=True)
            path = os.path.join(sub, f"{idx:07d}.flac")
            sf.write(path, audio, 16000, subtype="PCM_16")
            return {"audio": os.path.abspath(path), "text": text, "duration": round(len(audio) / 16000, 3),
                    "voice": f"{voice}|s{wpm}|p{pitch}|g{gap}", "language": "en"}
    return None


def generate(sentences: Sequence[str], out_dir: str, manifest: str, seed: int = 0, heldout_voices: bool = False,
             workers: int = 0) -> int:
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(i, s, out_dir, seed * 1_000_003 + i, heldout_voices) for i, s in enumerate(sentences)]
    n = 0
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex, open(manifest, "w") as f:
        for rec in ex.map(_worker, jobs, chunksize=64):
            if rec is not None:
                f.write(json.dumps(rec) + "\n")
                n += 1
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate a synthetic English speech corpus with eSpeak NG")
    p.add_argument("--text", nargs="+", required=True, help="text files (books) to draw sentences from")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--n-train", type=int, default=60000)
    p.add_argument("--n-dev", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--n-numeric", type=int, default=6000, help="extra templated sentences with numbers")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args(argv)

    if shutil.which("espeak-ng") is None:
        raise SystemExit("espeak-ng is not installed (apt-get install espeak-ng)")
    from .text import dedupe, sentences_from_text, synthetic_command_sentences

    sents: List[str] = []
    for path in args.text:
        with open(path, encoding="utf-8", errors="ignore") as f:
            sents += sentences_from_text(f.read())
    sents = dedupe(sents)
    rng = random.Random(args.seed)
    rng.shuffle(sents)
    print(f"{len(sents)} clean sentences available")
    n_eval = args.n_dev + 2 * args.n_test
    test_sents = sents[: n_eval]
    train_sents = sents[n_eval : n_eval + args.n_train]
    train_sents += synthetic_command_sentences(args.n_numeric, seed=args.seed)
    rng.shuffle(train_sents)
    dev = test_sents[: args.n_dev]
    test = test_sents[args.n_dev : args.n_dev + args.n_test]
    test_unseen = test_sents[args.n_dev + args.n_test :]

    os.makedirs(args.out, exist_ok=True)
    for name, ss, held, seed in [("dev", dev, False, 1), ("test", test, False, 2),
                                 ("test_unseen_voice", test_unseen, True, 3), ("train", train_sents, False, 0)]:
        n = generate(ss, os.path.join(args.out, name), os.path.join(args.out, f"{name}.jsonl"),
                     seed=args.seed + seed, heldout_voices=held, workers=args.workers)
        print(f"{name}: {n} utterances")


if __name__ == "__main__":
    main()
