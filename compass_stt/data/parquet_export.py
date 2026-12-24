"""Export Hugging Face parquet speech shards to audio files + JSONL manifests.

The audio bytes inside the parquet files (FLAC / WAV / OGG) are written to disk
unchanged, so this is lossless and bound by disk speed. Each shard gets its own
manifest, written atomically, so an interrupted export resumes where it stopped::

    python -m compass_stt.data.parquet_export peoples_speech "E:/datasets/peoples_speech/clean/*.parquet" \
        --out E:/data_prod/peoples_speech/train --manifest E:/data_prod/manifests/ps_train.jsonl --workers 6

``--delete-source`` removes a parquet shard once every row of it has been written and
checked (for big corpora that would not fit on disk twice).
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from multiprocessing import Pool
from typing import Callable, Dict, Optional, Tuple

from .prepare import sentence_case


def _ext(data: bytes) -> str:
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:4] == b"RIFF":
        return ".wav"
    if data[:4] == b"OggS":
        return ".ogg"
    if data[:3] == b"ID3" or data[:2] in (b"\xff\xfb", b"\xff\xf3"):
        return ".mp3"
    return ".bin"


def _duration(data: bytes) -> Optional[float]:
    try:
        import soundfile as sf

        return float(sf.info(io.BytesIO(data)).duration)
    except Exception:
        return None


_PUNCT = str.maketrans({c: " " for c in ',.!?;:"()[]{}'})


def strip_punctuation(text: str) -> str:
    """Drop sentence punctuation (keep apostrophes and in-word hyphens), matching the
    unpunctuated corpora so the model sees one output style."""
    text = text.translate(_PUNCT).replace(" - ", " ").replace(" -- ", " ")
    return " ".join(text.split())


def _clean(text: str) -> str:
    text = " ".join((text or "").split())
    if not text:
        return ""
    # all-caps (AMI) and all-lower (People's Speech) corpora get the house style
    if text.isupper() or text.islower():
        text = sentence_case(text)
    return text


# kind -> (text getter, duration getter, id getter)
def _fields(kind: str) -> Tuple[Callable, Callable, Callable]:
    if kind == "peoples_speech":
        return (lambda r: r["text"], lambda r, b: (r.get("duration_ms") or 0) / 1000.0 or _duration(b),
                lambda r: r["id"])
    if kind == "ami":
        return (lambda r: r["text"], lambda r, b: _duration(b) or float(r["end_time"]) - float(r["begin_time"]),
                lambda r: r["audio_id"])
    if kind == "voxpopuli":
        return (lambda r: strip_punctuation(r.get("normalized_text") or r.get("raw_text") or "").lower(),
                lambda r, b: _duration(b),
                lambda r: r["audio_id"])
    if kind == "earnings22":
        return (lambda r: r["transcription"], lambda r, b: _duration(b), lambda r: r["file_id"])
    if kind == "generic":
        def text(r):
            for k in ("text", "transcription", "sentence", "normalized_text", "raw_text"):
                if r.get(k):
                    return r[k]
            return ""
        return text, lambda r, b: _duration(b), lambda r: r.get("id") or r.get("audio_id") or ""
    raise ValueError(f"unknown kind {kind!r}")


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)[-120:]


def export_shard(job: Dict) -> Dict:
    """One parquet file -> audio files + ``<out>/_manifests/<shard>.jsonl``. Returns a summary."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Arrow's default (mimalloc) pool keeps freed audio buffers; the system allocator returns them,
    # so a worker peaks at ~one row group of audio instead of several GB.
    pa.set_memory_pool(pa.system_memory_pool())

    src, out, kind = job["src"], job["out"], job["kind"]
    stem = os.path.splitext(os.path.basename(src))[0]
    man_dir = os.path.join(out, "_manifests")
    man = os.path.join(man_dir, stem + ".jsonl")
    summary = {"shard": src, "manifest": man, "rows": 0, "written": 0, "skipped": 0, "hours": 0.0, "resumed": False}
    if os.path.exists(man):
        with open(man, encoding="utf-8") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        summary.update(resumed=True, written=len(recs), hours=sum(r["duration"] for r in recs) / 3600)
        _maybe_delete(src, job, recs)
        return summary
    get_text, get_dur, get_id = _fields(kind)
    shard_dir = os.path.join(out, stem)
    os.makedirs(shard_dir, exist_ok=True)
    os.makedirs(man_dir, exist_ok=True)
    lines = []
    # read through an explicit handle closed before the source may be deleted (Windows locks open files)
    with open(src, "rb") as fh:
        _read_rows(pq.ParquetFile(fh, buffer_size=1 << 20, pre_buffer=False), shard_dir, kind, get_text, get_dur, get_id, summary, lines)
    tmp = man + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    os.replace(tmp, man)
    summary["written"] = len(lines)
    _maybe_delete(src, job, [json.loads(l) for l in lines])
    return summary


def _read_rows(pf, shard_dir, kind, get_text, get_dur, get_id, summary, lines) -> None:
    i = -1
    # small batches: a whole row group of audio can be several GB per worker
    for batch in pf.iter_batches(batch_size=64):
        for r in batch.to_pylist():
            i += 1
            summary["rows"] += 1
            a = r.get("audio") or {}
            data = a.get("bytes")
            text = _clean(get_text(r))
            if not data or not text:
                summary["skipped"] += 1
                continue
            dur = get_dur(r, data)
            if not dur or dur <= 0:
                summary["skipped"] += 1
                continue
            path = os.path.join(shard_dir, f"{i:06d}{_ext(data)}")
            if not (os.path.exists(path) and os.path.getsize(path) == len(data)):
                tmp = path + ".part"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, path)
            rec = {"audio": os.path.abspath(path).replace("\\", "/"), "text": text, "duration": round(float(dur), 3),
                   "language": "en", "id": _safe(str(get_id(r)))}
            for k in ("speaker_id", "meeting_id", "microphone_id", "accent"):
                if r.get(k):
                    rec[k.replace("_id", "")] = r[k]
            lines.append(json.dumps(rec, ensure_ascii=False))
            summary["hours"] += float(dur) / 3600


def _maybe_delete(src: str, job: Dict, recs) -> None:
    if not job.get("delete_source") or not os.path.exists(src):
        return
    # only once every record's file exists with content
    if all(os.path.exists(r["audio"]) and os.path.getsize(r["audio"]) > 0 for r in recs):
        os.remove(src)


def export(kind: str, pattern: str, out: str, manifest: Optional[str], workers: int = 4,
           delete_source: bool = False, max_shards: Optional[int] = None) -> Dict:
    files = sorted(glob.glob(pattern))
    done_manifests = sorted(glob.glob(os.path.join(out, "_manifests", "*.jsonl")))
    if not files and not done_manifests:
        raise SystemExit(f"no parquet files match {pattern}")
    if max_shards:
        files = files[:max_shards]
    jobs = [{"src": f, "out": out, "kind": kind, "delete_source": delete_source} for f in files]
    totals = {"shards": 0, "written": 0, "skipped": 0, "hours": 0.0}
    with Pool(max(1, workers)) as pool:
        for s in pool.imap_unordered(export_shard, jobs):
            totals["shards"] += 1
            totals["written"] += s["written"]
            totals["skipped"] += s["skipped"]
            totals["hours"] += s["hours"]
            print(f"[{totals['shards']}/{len(jobs)}] {os.path.basename(s['shard'])}: {s['written']} clips "
                  f"({s['hours']:.1f} h){' (resumed)' if s['resumed'] else ''}; total {totals['hours']:.0f} h",
                  flush=True)
    if manifest:
        os.makedirs(os.path.dirname(os.path.abspath(manifest)), exist_ok=True)
        tmp = manifest + ".part"
        n = 0
        with open(tmp, "w", encoding="utf-8") as fo:
            for m in sorted(glob.glob(os.path.join(out, "_manifests", "*.jsonl"))):
                with open(m, encoding="utf-8") as fi:
                    for line in fi:
                        if line.strip():
                            fo.write(line if line.endswith("\n") else line + "\n")
                            n += 1
        os.replace(tmp, manifest)
        totals["manifest_rows"] = n
        print(f"manifest {manifest}: {n} rows", flush=True)
    return totals


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["peoples_speech", "ami", "voxpopuli", "earnings22", "generic"])
    p.add_argument("pattern", help="glob of parquet files")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--delete-source", action="store_true")
    p.add_argument("--max-shards", type=int, default=None)
    a = p.parse_args(argv)
    t = export(a.kind, a.pattern, a.out, a.manifest, a.workers, a.delete_source, a.max_shards)
    print(json.dumps(t), flush=True)


if __name__ == "__main__":
    sys.exit(main())
