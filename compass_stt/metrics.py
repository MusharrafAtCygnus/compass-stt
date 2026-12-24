"""Word/character error rate."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple


def edit_distance(ref: Sequence, hyp: Sequence) -> Tuple[int, int, int, int]:
    """Return (distance, substitutions, deletions, insertions) by Levenshtein alignment.

    Uses rapidfuzz (C++, bit-parallel) when installed: long-form transcripts of an hour of
    audio (10k words, 50k characters) take milliseconds instead of hours.
    """
    fast = _fast_edit_distance(ref, hyp)
    if fast is not None:
        return fast
    return _python_edit_distance(ref, hyp)


def _fast_edit_distance(ref: Sequence, hyp: Sequence):
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        return None
    s = d = i = 0
    for op in Levenshtein.editops(list(ref), list(hyp)):
        if op.tag == "replace":
            s += 1
        elif op.tag == "delete":
            d += 1
        else:
            i += 1
    return s + d + i, s, d, i


def _python_edit_distance(ref: Sequence, hyp: Sequence) -> Tuple[int, int, int, int]:
    n, m = len(ref), len(hyp)
    # dp rows of (cost, S, D, I)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [None] * m  # type: ignore
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur[j] = prev[j - 1]
            else:
                s = prev[j - 1]
                d = prev[j]
                ins = cur[j - 1]
                best = min((s[0], 0), (d[0], 1), (ins[0], 2))
                if best[1] == 0:
                    cur[j] = (s[0] + 1, s[1] + 1, s[2], s[3])
                elif best[1] == 1:
                    cur[j] = (d[0] + 1, d[1], d[2] + 1, d[3])
                else:
                    cur[j] = (ins[0] + 1, ins[1], ins[2], ins[3] + 1)
        prev = cur
    return prev[m]


def wer(refs: Iterable[str], hyps: Iterable[str], normalizer=None) -> dict:
    """Corpus-level WER/CER. Returns a dict with wer, cer, and error counts."""
    errs = subs = dels = ins = words = 0
    cerrs = chars = 0
    for r, h in zip(refs, hyps):
        if normalizer is not None:
            r, h = normalizer(r), normalizer(h)
        rw, hw = r.split(), h.split()
        d, s, de, i = edit_distance(rw, hw)
        errs += d
        subs += s
        dels += de
        ins += i
        words += len(rw)
        cd = edit_distance(list(r.replace(" ", "")), list(h.replace(" ", "")))[0]
        cerrs += cd
        chars += len(r.replace(" ", ""))
    return {
        "wer": errs / max(1, words), "cer": cerrs / max(1, chars),
        "substitutions": subs, "deletions": dels, "insertions": ins, "words": words,
    }
