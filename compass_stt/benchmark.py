"""Real-world benchmark: Compass vs OpenAI Whisper on the same audio.

A suite is a JSON file listing test sets::

    {"sets": [
        {"name": "ami_ihm", "manifest": "ami_ihm_test.jsonl", "limit": 2000, "seed": 0},
        {"name": "earnings22", "manifest": "earnings22_full.jsonl", "long_form": true, "limit": 12}
    ]}

Short sets (clips <= 30 s) are decoded in batches with beam search; ``long_form`` sets
are whole recordings run through each model's own long-form ``transcribe()``. Every
model's hypotheses are cached per set (``<out>/hyps/<model>/<set>.jsonl``), so Whisper is
scored once and re-runs only score new Compass checkpoints. Writes ``<out>/results.json``::

    {"wer": {"<set>": {"<model>": 7.42, ...}}, "sets": {...}, "models": [...], "updated": "..."}

    python -m compass_stt.benchmark --suite suite.json --out E:/runs/prod/eval \
        --compass compass-v1=E:/runs/prod/run/best.pt --whisper tiny.en base.en
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from .metrics import wer
from .normalizers import EnglishTextNormalizer


def _read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def select(spec: dict) -> List[dict]:
    recs = _read_jsonl(spec["manifest"])
    if not spec.get("long_form"):
        recs = [r for r in recs if 0.2 <= float(r.get("duration", 0)) <= 30.0]
    limit = spec.get("limit")
    if limit and len(recs) > limit:
        rng = random.Random(spec.get("seed", 0))
        recs = sorted(rng.sample(recs, limit), key=lambda r: r["audio"])
    return recs


# --------------------------------------------------------------------------- engines
class CompassEngine:
    def __init__(self, path: str, device: str = "cuda", beam_size: int = 5, ctc_weight: float = 0.0,
                 lm: Optional[str] = None, lm_weight: Optional[float] = None, lm_bonus: Optional[float] = None,
                 drop_logprob: Optional[float] = None):
        from . import load_model

        self.model = load_model(path, device)
        self.beam = beam_size
        self.ctc_weight = ctc_weight
        self.drop_logprob = drop_logprob
        if lm:
            from .lm import DEFAULT_LM_BONUS, DEFAULT_LM_WEIGHT, attach_lm
            attach_lm(self.model, lm, DEFAULT_LM_WEIGHT if lm_weight is None else lm_weight,
                      DEFAULT_LM_BONUS if lm_bonus is None else lm_bonus)

    def short(self, recs: List[dict]) -> List[str]:
        from .evaluate import evaluate_manifest

        _, _, hyps = evaluate_manifest(self.model, recs, beam_size=self.beam, batch_size=16,
                                       ctc_weight=self.ctc_weight)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # fused decoding varies tensor shapes; keep the cache (and Windows commit) small
        return hyps

    def long(self, path: str) -> str:
        from .transcribe import transcribe

        with torch.inference_mode():
            return transcribe(self.model, path, verbose=False, beam_size=self.beam, without_timestamps=False,
                              ctc_weight=self.ctc_weight, drop_logprob_threshold=self.drop_logprob,
                              fp16=str(self.model.device).startswith("cuda"))["text"]


class WhisperEngine:
    def __init__(self, name: str, device: str = "cuda", beam_size: int = 5, download_root: Optional[str] = None):
        import whisper

        _patch_whisper_batched_beam_search()
        self.whisper = whisper
        self.model = whisper.load_model(name, device=device, download_root=download_root)
        self.beam = beam_size
        self.fp16 = device.startswith("cuda")

    def short(self, recs: List[dict], batch_size: int = 16) -> List[str]:
        from .audio import load_audio

        w = self.whisper
        opts = w.DecodingOptions(language="en", task="transcribe", beam_size=self.beam, temperature=0.0,
                                 without_timestamps=True, fp16=self.fp16)
        out: List[str] = []
        for s in range(0, len(recs), batch_size):
            mels = [w.log_mel_spectrogram(w.pad_or_trim(torch.from_numpy(load_audio(r["audio"]))))
                    for r in recs[s:s + batch_size]]
            res = w.decode(self.model, torch.stack(mels).to(self.model.device), opts)
            out += [d.text.strip() for d in res]
        return out

    def long(self, path: str) -> str:
        from .audio import load_audio

        return self.whisper.transcribe(self.model, load_audio(path), language="en", beam_size=self.beam,
                                       fp16=self.fp16, verbose=None)["text"]


def _patch_whisper_batched_beam_search():
    """openai-whisper repeats prompt tokens per beam but not the encoder output, so batched
    beam search fails; repeat the features to match (stripped again by the library)."""
    from whisper.decoding import DecodingTask

    orig = DecodingTask._get_audio_features
    if getattr(orig, "_patched", False):
        return

    def _get_audio_features(self, mel):
        feats = orig(self, mel)
        return feats.repeat_interleave(self.n_group, dim=0) if self.n_group > 1 else feats

    orig_lang = DecodingTask._detect_language

    def _detect_language(self, audio_features, tokens):
        return orig_lang(self, audio_features[:: self.n_group] if self.n_group > 1 else audio_features, tokens)

    _get_audio_features._patched = True
    DecodingTask._get_audio_features = _get_audio_features
    DecodingTask._detect_language = _detect_language


# --------------------------------------------------------------------------- runner
def run_model(label: str, make_engine, sets: List[dict], out: str, log=print) -> None:
    engine = None
    for spec in sets:
        recs = select(spec)
        cache = os.path.join(out, "hyps", label, spec["name"] + ".jsonl")
        if os.path.exists(cache) and len(_read_jsonl(cache)) >= len(recs):
            continue
        if engine is None:
            engine = make_engine()
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        done = {r["audio"]: r for r in _read_jsonl(cache)} if os.path.exists(cache) else {}
        todo = [r for r in recs if r["audio"] not in done]
        t0, audio_s = time.time(), 0.0
        with open(cache, "a", encoding="utf-8") as f:
            if spec.get("long_form"):
                for r in todo:
                    hyp = engine.long(r["audio"])
                    audio_s += float(r["duration"])
                    f.write(json.dumps({"audio": r["audio"], "ref": r["text"], "hyp": hyp}) + "\n")
                    f.flush()
                    log(f"  {label} {spec['name']}: {os.path.basename(r['audio'])} ({r['duration'] / 60:.0f} min)")
            else:
                step = 256
                for s in range(0, len(todo), step):
                    chunk = todo[s:s + step]
                    hyps = engine.short(chunk)
                    for r, h in zip(chunk, hyps):
                        f.write(json.dumps({"audio": r["audio"], "ref": r["text"], "hyp": h}) + "\n")
                        audio_s += float(r["duration"])
                    f.flush()
        log(f"{label} {spec['name']}: {len(todo)} items, RTF {(time.time() - t0) / max(audio_s, 1e-6):.4f}")
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def score(sets: List[dict], out: str, labels: List[str]) -> Dict:
    norm = EnglishTextNormalizer()
    res = {"wer": {}, "sets": {}, "models": labels, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    for spec in sets:
        recs = select(spec)
        keep = {r["audio"] for r in recs}
        res["sets"][spec["name"]] = {"n": len(recs), "hours": round(sum(float(r["duration"]) for r in recs) / 3600, 2),
                                     "description": spec.get("description", "")}
        row = {}
        for label in labels:
            cache = os.path.join(out, "hyps", label, spec["name"] + ".jsonl")
            if not os.path.exists(cache):
                continue
            rows = [r for r in _read_jsonl(cache) if r["audio"] in keep]
            if len(rows) < len(recs):
                continue
            m = wer([r["ref"] for r in rows], [r["hyp"] for r in rows], norm)
            row[label] = round(100 * m["wer"], 2)
        res["wer"][spec["name"]] = row
    tmp = os.path.join(out, "results.json.part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, os.path.join(out, "results.json"))
    return res


def table(res: Dict) -> str:
    labels = res["models"]
    lines = ["set".ljust(18) + "".join(l[:14].rjust(15) for l in labels)]
    for name, row in res["wer"].items():
        lines.append(name.ljust(18) + "".join((f"{row[l]:.2f}" if l in row else "-").rjust(15) for l in labels))
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--compass", nargs="*", default=[], help="label=checkpoint.pt")
    p.add_argument("--whisper", nargs="*", default=[], help="Whisper model names, e.g. tiny.en base.en")
    p.add_argument("--whisper-root", default=None)
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--compass-beam-size", type=int, default=None, help="beam for Compass (default: --beam-size)")
    p.add_argument("--ctc-weight", type=float, default=0.0, help="Compass joint CTC rescoring weight")
    p.add_argument("--lm", default=None, help="Compass fusion language model (compass_stt.lm)")
    p.add_argument("--lm-weight", type=float, default=None)
    p.add_argument("--lm-bonus", type=float, default=None)
    p.add_argument("--drop-logprob", type=float, default=None,
                   help="long-form: drop utterances Compass stays this unsure of (avg log-prob)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--only", nargs="*", default=None, help="run only these set names")
    a = p.parse_args(argv)
    with open(a.suite, encoding="utf-8") as f:
        sets = json.load(f)["sets"]
    if a.only:
        sets = [s for s in sets if s["name"] in a.only]
    os.makedirs(a.out, exist_ok=True)
    labels = []
    for spec in a.compass:
        label, path = spec.split("=", 1)
        labels.append(label)
        run_model(label, lambda path=path: CompassEngine(path, a.device, a.compass_beam_size or a.beam_size,
                                                         a.ctc_weight, a.lm, a.lm_weight, a.lm_bonus,
                                                         a.drop_logprob), sets, a.out)
    for name in a.whisper:
        label = "whisper-" + name
        labels.append(label)
        run_model(label, lambda name=name: WhisperEngine(name, a.device, a.beam_size, a.whisper_root), sets, a.out)
    with open(a.suite, encoding="utf-8") as f:
        all_sets = json.load(f)["sets"]
    prev = os.path.join(a.out, "results.json")
    if os.path.exists(prev):  # keep models scored by earlier runs
        with open(prev, encoding="utf-8") as f:
            labels = list(dict.fromkeys(json.load(f).get("models", []) + labels))
    res = score(all_sets, a.out, labels)
    print(table(res), flush=True)


if __name__ == "__main__":
    main()
