"""Training data pipeline.

A manifest is a JSON-lines file with one utterance per line::

    {"audio": "/path/x.flac", "text": "Hello world.", "duration": 1.9, "language": "en"}

Optionally ``"offset"`` (seconds) to read a slice of a longer file.

On the fly, the dataset
  * augments audio (speed, gain, noise, reverb, telephone band),
  * stitches several utterances together with random pauses so the decoder learns
    Whisper-style segment timestamps,
  * produces noise-only clips labelled ``<|nospeech|>``,
  * optionally conditions on a previous-text prompt (``<|startofprev|>``),
and the collate function computes log-Mel features (+ SpecAugment) and the
decoder input/target tensors.
"""

from __future__ import annotations

import functools
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..audio import HOP_LENGTH, SAMPLE_RATE, load_audio, log_mel_spectrogram
from ..tokenizer import Tokenizer

IGNORE_INDEX = -100


def read_manifest(paths: Sequence[str], min_duration: float = 0.2, max_duration: float = 30.0) -> List[dict]:
    recs: List[dict] = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if min_duration <= float(r.get("duration", 1.0)) <= max_duration:
                    recs.append(r)
    return recs


@dataclass
class AugmentConfig:
    speed_prob: float = 0.5
    speeds: Sequence[float] = (0.9, 0.95, 1.05, 1.1)
    gain_db: float = 6.0
    noise_prob: float = 0.6
    snr_db: Sequence[float] = (3.0, 40.0)
    reverb_prob: float = 0.3
    telephone_prob: float = 0.08  # G.711 phone line: 8 kHz, voice band, companding, packet loss
    concat_prob: float = 0.35  # build a multi-utterance clip (timestamps)
    max_concat: int = 4
    nospeech_prob: float = 0.02
    timestamp_prob: float = 0.5  # share of samples trained with timestamp tokens
    prompt_prob: float = 0.1
    # SpecAugment (applied to the log-Mel)
    freq_masks: int = 2
    freq_width: int = 20
    time_masks_per_10s: float = 2.0
    time_width: float = 0.05  # max width as a fraction of the utterance


NO_AUGMENT = AugmentConfig(speed_prob=0, gain_db=0, noise_prob=0, reverb_prob=0, telephone_prob=0, concat_prob=0,
                           nospeech_prob=0, timestamp_prob=0, prompt_prob=0, freq_masks=0, time_masks_per_10s=0)


@functools.lru_cache(maxsize=16)
def _resampler(a: int, b: int):
    import torchaudio.transforms as AT

    return AT.Resample(a, b)


def _resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    if a == b or len(x) == 0:
        return x
    with torch.no_grad():
        return _resampler(a, b)(torch.from_numpy(x)).numpy()


def colored_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """White / pink / brown noise of length n, unit RMS."""
    kind = rng.integers(0, 3)
    white = rng.standard_normal(n).astype(np.float32)
    if kind == 0:
        x = white
    else:
        spec = np.fft.rfft(white)
        f = np.arange(len(spec), dtype=np.float32)
        f[0] = 1.0
        spec = spec / (np.sqrt(f) if kind == 1 else f)
        x = np.fft.irfft(spec, n).astype(np.float32)
    # occasionally amplitude-modulated "babble-like" noise
    if rng.random() < 0.3:
        env = np.interp(np.arange(n), np.linspace(0, n, max(2, n // 1600)), rng.random(max(2, n // 1600)))
        x = x * env.astype(np.float32)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-8)


def synthetic_rir(rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    rt60 = rng.uniform(0.15, 0.8)
    n = int(sr * rt60)
    t = np.arange(n) / sr
    rir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0 + abs(rir[0])
    return (rir / np.sqrt(np.sum(rir ** 2))).astype(np.float32)


def augment_waveform(x: np.ndarray, cfg: AugmentConfig, rng: np.random.Generator) -> np.ndarray:
    if cfg.speed_prob and rng.random() < cfg.speed_prob:
        speed = float(rng.choice(cfg.speeds))
        x = _resample(x, int(round(SAMPLE_RATE * speed)), SAMPLE_RATE)
    if cfg.reverb_prob and rng.random() < cfg.reverb_prob:
        rir = synthetic_rir(rng)
        y = np.convolve(x, rir)[: len(x)] if len(rir) < 64 else _fftconv(x, rir)
        x = y / (np.abs(y).max() + 1e-8) * (np.abs(x).max() + 1e-8)
    # background noise is added at the talker's end, i.e. before the phone line
    if cfg.noise_prob and rng.random() < cfg.noise_prob:
        snr = rng.uniform(*cfg.snr_db)
        sig = np.sqrt(np.mean(x ** 2)) + 1e-8
        x = x + colored_noise(len(x), rng) * sig / (10 ** (snr / 20))
    if cfg.telephone_prob and rng.random() < cfg.telephone_prob:
        from ..telephony import telephone_channel

        x = telephone_channel(x, rng)
    if cfg.gain_db:
        x = x * (10 ** (rng.uniform(-cfg.gain_db, cfg.gain_db) / 20))
    peak = np.abs(x).max()
    if peak > 1.0:
        x = x / peak
    return x.astype(np.float32)


def _fftconv(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(x) + len(h) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)
    return y[: len(x)].astype(np.float32)


def spec_augment(mel: torch.Tensor, cfg: AugmentConfig, rng: np.random.Generator) -> torch.Tensor:
    """mel: (n_mels, T). Masks are filled with the utterance mean."""
    n_mels, T = mel.shape
    fill = mel.mean()
    for _ in range(cfg.freq_masks):
        w = int(rng.integers(0, cfg.freq_width + 1))
        if w:
            f0 = int(rng.integers(0, max(1, n_mels - w)))
            mel[f0 : f0 + w] = fill
    n_time = int(cfg.time_masks_per_10s * T / 1000.0 + rng.random())
    max_w = max(1, int(cfg.time_width * T))
    for _ in range(n_time):
        w = int(rng.integers(0, max_w + 1))
        if w:
            t0 = int(rng.integers(0, max(1, T - w)))
            mel[:, t0 : t0 + w] = fill
    return mel


class CompactRecords:
    """A read-only list of manifest records packed into one bytes blob (plus offsets).

    A Python list of millions of dicts costs ~2 KB per record, and on Windows every DataLoader
    worker gets its own copy; packed records cost ~10x less and pickle to workers quickly.
    Only the fields training uses are kept. Indexing returns a fresh dict.
    """

    KEEP = ("audio", "text", "duration", "language", "offset")

    def __init__(self, records: Sequence[dict]):
        parts, offs, n = [], [0], 0
        for r in records:
            b = json.dumps({k: r[k] for k in self.KEEP if k in r}, ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8")
            parts.append(b)
            n += len(b)
            offs.append(n)
        self._blob = b"".join(parts)
        self._offs = np.asarray(offs, dtype=np.int64)

    def __len__(self) -> int:
        return len(self._offs) - 1

    def __getitem__(self, i: int) -> dict:
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        return json.loads(self._blob[self._offs[i]:self._offs[i + 1]])

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class SpeechDataset(Dataset):
    def __init__(self, records: List[dict], tokenizer: Tokenizer, augment: AugmentConfig = NO_AUGMENT,
                 n_mels: int = 80, max_text_len: int = 440, max_seconds: float = 29.5, seed: int = 0,
                 return_audio: bool = False):
        self.return_audio = return_audio  # leave feature extraction to the trainer (e.g. on GPU)
        self.records = records if isinstance(records, CompactRecords) else CompactRecords(records)
        self.tokenizer = tokenizer
        self.aug = augment
        self.n_mels = n_mels
        self.max_text_len = max_text_len
        self.max_seconds = max_seconds
        self.seed = seed
        self.epoch = 0
        self._text_cache: Dict[int, List[int]] = {}
        self._durs = [float(r.get("duration", 5.0)) for r in self.records]
        self.set_epoch(0)

    def __len__(self) -> int:
        return len(self.items)

    def durations(self) -> List[float]:
        """Upper-bound duration of every item of the current epoch (for batching)."""
        return self.item_durations

    def set_epoch(self, epoch: int) -> None:
        """Plan this epoch's items: single utterances and stitched multi-utterance clips.

        Planning up front (rather than stitching at random inside ``__getitem__``)
        keeps the true length of every item known to the batch sampler.
        """
        self.epoch = epoch
        rng = np.random.default_rng((self.seed, epoch, 7))
        n = len(self.records)
        items: List[List[int]] = [[i] for i in range(n)]
        durs = [d * 1.12 for d in self._durs]  # allow for speed perturbation
        if self.aug.concat_prob > 0 and n > 1:
            for k in np.nonzero(rng.random(n) < self.aug.concat_prob)[0]:
                group, total = [int(k)], durs[int(k)] + 0.6
                for _ in range(int(rng.integers(1, self.aug.max_concat))):
                    # a nearby record: usually the same recording/session (natural context), and
                    # close on disk, so stitched clips do not cost extra random seeks
                    j = min(n - 1, int(k) + int(rng.integers(1, 64)))
                    if total + 1.5 + durs[j] > self.max_seconds:
                        break
                    group.append(j)
                    total += 1.5 + durs[j]
                items[int(k)] = group
        self.items = items
        self.item_durations = [min(self.max_seconds, sum(durs[i] for i in g) + 1.5 * (len(g) - 1) + 0.6)
                               for g in items]

    def _load(self, r: dict) -> np.ndarray:
        if "offset" in r:
            import soundfile as sf

            info = sf.info(r["audio"])
            start = int(float(r["offset"]) * info.samplerate)
            stop = start + int(float(r["duration"]) * info.samplerate)
            x, sr = sf.read(r["audio"], start=start, stop=stop, dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            if sr != SAMPLE_RATE:
                x = _resample(x, sr, SAMPLE_RATE)
            return x
        return load_audio(r["audio"])

    def _safe_load(self, i: int):
        """Load record ``i``; None (with one warning per file) if it is unreadable or shorter than 50 ms."""
        r = self.records[i]
        try:
            x = self._load(r)
        except Exception as e:  # truncated / corrupt file, e.g. after a power cut
            x, why = None, f"{type(e).__name__}: {e}"
        else:
            why = None if len(x) >= SAMPLE_RATE // 20 else f"only {len(x)} samples"
        if why is None:
            return x
        bad = self.__dict__.setdefault("_bad_files", set())
        if r["audio"] not in bad:
            bad.add(r["audio"])
            print(f"warning: skipping {r['audio']}: {why}", flush=True)
        return None

    def _text_tokens(self, idx: int) -> List[int]:
        t = self._text_cache.get(idx)
        if t is None:
            t = self.tokenizer.encode(" " + self.records[idx]["text"].strip())
            self._text_cache[idx] = t
        return t

    def __getitem__(self, item: int) -> dict:
        rng = np.random.default_rng((self.seed, self.epoch, item))
        indices = list(self.items[item])
        idx = indices[0]
        tok = self.tokenizer
        aug = self.aug

        # --- no-speech clip --------------------------------------------------------
        if aug.nospeech_prob and rng.random() < aug.nospeech_prob:
            n = int(min(self.item_durations[item], 10.0) * rng.uniform(0.5, 1.0) * SAMPLE_RATE)
            audio = colored_noise(n, rng) * float(rng.uniform(0.001, 0.2))
            sot = [tok.sot, tok.no_speech, tok.eot]
            return self._finish(audio, prompt=[], sot_seq=sot[:2], target_body=[tok.eot], ctc=[], rng=rng,
                                augment=False)

        # --- speech: one utterance, or several stitched with pauses ------------------
        pieces, segments, t = [], [], 0.0
        lead = float(rng.uniform(0.0, 0.6)) if len(indices) > 1 or rng.random() < 0.3 else 0.0
        if lead:
            pieces.append(np.zeros(int(lead * SAMPLE_RATE), np.float32))
            t += lead
        for j, i in enumerate(indices):
            x = self._safe_load(i)
            if x is None:  # unreadable or empty file: skip it rather than kill the run
                continue
            x = augment_waveform(x, aug, rng) if aug is not NO_AUGMENT else x
            if len(x) == 0:
                continue
            dur = len(x) / SAMPLE_RATE
            if t + dur > self.max_seconds and j > 0:
                break
            pieces.append(x)
            segments.append((t, t + dur, i))
            t += dur
            gap = float(rng.uniform(0.05, 1.5))
            if j < len(indices) - 1 and t + gap < self.max_seconds:
                pieces.append(np.zeros(int(gap * SAMPLE_RATE), np.float32))
                t += gap
        if not segments:  # every file of this item was bad: train on a no-speech clip instead
            n = int(min(self.item_durations[item], 10.0) * rng.uniform(0.5, 1.0) * SAMPLE_RATE)
            audio = colored_noise(max(n, SAMPLE_RATE), rng) * float(rng.uniform(0.001, 0.2))
            sot = [tok.sot, tok.no_speech, tok.eot]
            return self._finish(audio, prompt=[], sot_seq=sot[:2], target_body=[tok.eot], ctc=[], rng=rng,
                                augment=False)
        audio = np.concatenate(pieces)[: int(self.max_seconds * SAMPLE_RATE)]
        if len(indices) > 1 and aug.noise_prob:  # same background over the whole clip
            sig = np.sqrt(np.mean(audio ** 2)) + 1e-8
            audio = audio + colored_noise(len(audio), rng) * sig / (10 ** (rng.uniform(15, 45) / 20))

        lang = self.records[idx].get("language", "en")
        try:
            lang_tok = tok.to_language_token(lang)
        except KeyError:
            lang_tok = tok.to_language_token("en")
        sot_seq = [tok.sot, lang_tok, tok.transcribe]
        use_ts = aug.timestamp_prob and rng.random() < aug.timestamp_prob
        body: List[int] = []
        ctc: List[int] = []
        if use_ts:
            for (s, e, i) in segments:
                body += [tok.timestamp_token(s)] + self._text_tokens(i) + [tok.timestamp_token(e)]
                ctc += self._text_tokens(i)
        else:
            sot_seq.append(tok.no_timestamps)
            for (_, _, i) in segments:
                body += self._text_tokens(i)
                ctc += self._text_tokens(i)
        body.append(tok.eot)

        prompt: List[int] = []
        if aug.prompt_prob and rng.random() < aug.prompt_prob:
            j = int(rng.integers(0, len(self.records)))
            prompt = [tok.sot_prev] + self._text_tokens(j)[-64:]
        return self._finish(audio, prompt, sot_seq, body, ctc, rng)

    def _finish(self, audio, prompt, sot_seq, target_body, ctc, rng, augment=True) -> dict:
        if self.return_audio:
            mel = None
        else:
            mel = log_mel_spectrogram(torch.from_numpy(audio), n_mels=self.n_mels)
            if augment and (self.aug.freq_masks or self.aug.time_masks_per_10s):
                mel = spec_augment(mel, self.aug, rng)
        tokens = prompt + sot_seq + target_body
        if len(tokens) > self.max_text_len + 1:
            # never truncate the target: drop the prompt first, then trim text
            tokens = (sot_seq + target_body)[: self.max_text_len] + [target_body[-1]]
            prompt = []
        n_ctx_loss_start = len(prompt) + len(sot_seq) - 1
        # loss on everything after the sot sequence; the very first prediction after <|sot|>
        # (language / nospeech) is also trained
        inp = tokens[:-1]
        tgt = list(tokens[1:])
        for k in range(len(tgt)):
            if k < len(prompt):
                tgt[k] = IGNORE_INDEX
        # do not train the model to predict <|transcribe|>/<|notimestamps|> (they are given)
        for k in range(len(prompt) + 1, n_ctx_loss_start):
            tgt[k] = IGNORE_INDEX
        out = {"tokens": inp, "targets": tgt, "ctc": ctc}
        if mel is None:
            out["audio"] = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
            out["spec_augment"] = bool(augment)
        else:
            out["mel"] = mel
        return out


def collate(batch: List[dict], pad_token: int = 0) -> dict:
    B = len(batch)
    L = max(len(b["tokens"]) for b in batch)
    tokens = torch.full((B, L), pad_token, dtype=torch.long)
    targets = torch.full((B, L), IGNORE_INDEX, dtype=torch.long)
    ctc_lengths = torch.tensor([len(b["ctc"]) for b in batch], dtype=torch.long)
    ctc_targets = torch.tensor([t for b in batch for t in b["ctc"]], dtype=torch.long)
    for i, b in enumerate(batch):
        tokens[i, : len(b["tokens"])] = torch.tensor(b["tokens"])
        targets[i, : len(b["targets"])] = torch.tensor(b["targets"])
    out = {"tokens": tokens, "targets": targets, "ctc_targets": ctc_targets, "ctc_lengths": ctc_lengths}
    if "audio" in batch[0]:
        n = max(len(b["audio"]) for b in batch)
        n = int(math.ceil(n / (2 * HOP_LENGTH)) * 2 * HOP_LENGTH)  # even number of Mel frames
        audio = torch.zeros(B, n)
        for i, b in enumerate(batch):
            audio[i, : len(b["audio"])] = b["audio"]
        out["audio"] = audio
        out["mel_lengths"] = torch.tensor([len(b["audio"]) // HOP_LENGTH for b in batch], dtype=torch.long)
        out["spec_augment"] = torch.tensor([b["spec_augment"] for b in batch])
        return out
    n_mels = batch[0]["mel"].shape[0]
    T = max(b["mel"].shape[1] for b in batch)
    T += T % 2  # even number of frames
    mel = torch.zeros(B, n_mels, T)
    mel_lengths = torch.zeros(B, dtype=torch.long)
    for i, b in enumerate(batch):
        n = b["mel"].shape[1]
        mel[i, :, :n] = b["mel"]
        mel_lengths[i] = n
    out["mel"] = mel
    out["mel_lengths"] = mel_lengths
    return out


def batch_features(audio: torch.Tensor, mel_lengths: torch.Tensor, n_mels: int, aug: Optional[AugmentConfig] = None,
                   apply_aug: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None
                   ) -> torch.Tensor:
    """Log-Mel + SpecAugment for a padded waveform batch, on whatever device ``audio`` lives.

    Per-utterance normalisation matches :func:`log_mel_spectrogram` on the unpadded
    audio; frames past each length are zeroed (as in the CPU collate path).

    Pass ``mel_lengths`` (and ``apply_aug``) as CPU tensors: the SpecAugment masks are then
    drawn on the CPU and applied in one vectorised step, with no GPU synchronisation.
    """
    mel = log_mel_spectrogram(audio, n_mels=n_mels)  # (B, n_mels, T)
    B, F_, T = mel.shape
    dev = mel.device
    lengths_dev = mel_lengths.to(dev, non_blocking=True)
    frames = torch.arange(T, device=dev)[None, :]
    valid = frames < lengths_dev[:, None]
    mel = mel * valid[:, None, :]
    if aug is None or (not aug.freq_masks and not aug.time_masks_per_10s):
        return mel
    lengths = mel_lengths.cpu().tolist()  # free when already on the CPU
    use = [True] * B if apply_aug is None else [bool(a) for a in apply_aug.cpu().tolist()]
    # same random draws, in the same order, as masking one utterance at a time
    fmask = torch.zeros(B, F_, dtype=torch.bool)
    tmask = torch.zeros(B, T, dtype=torch.bool)
    any_mask = False
    for i in range(B):
        if not use[i]:
            continue
        n = int(lengths[i])
        for _ in range(aug.freq_masks):
            w = int(torch.randint(0, aug.freq_width + 1, (1,), generator=generator))
            if w:
                f0 = int(torch.randint(0, max(1, F_ - w), (1,), generator=generator))
                fmask[i, f0 : f0 + w] = True
                any_mask = True
        n_time = int(aug.time_masks_per_10s * n / 1000.0 + float(torch.rand(1, generator=generator)))
        max_w = max(1, int(aug.time_width * n))
        for _ in range(n_time):
            w = int(torch.randint(0, max_w + 1, (1,), generator=generator))
            if w:
                t0 = int(torch.randint(0, max(1, n - w), (1,), generator=generator))
                tmask[i, t0 : t0 + w] = True
                any_mask = True
    if not any_mask:
        return mel
    # the fill value is each utterance's mean over its real frames, before any masking
    fill = mel.sum(dim=(1, 2)) / (lengths_dev.clamp(min=1) * F_).to(mel.dtype)
    fmask = fmask.to(dev, non_blocking=True)
    tmask = tmask.to(dev, non_blocking=True)
    masked = (fmask[:, :, None] & valid[:, None, :]) | tmask[:, None, :]
    return torch.where(masked, fill[:, None, None], mel)


class DurationBatchSampler(Sampler[List[int]]):
    """Buckets utterances of similar length and caps each batch by total seconds."""

    def __init__(self, durations: Sequence[float], max_seconds: float, max_batch: int = 256,
                 shuffle: bool = True, seed: int = 0, bucket_size: int = 2000, block_size: int = 0):
        """``block_size`` > 0: locality mode for data on a hard disk. Items are taken in blocks of
        ``block_size`` consecutive records (consecutive files on disk); each bucket of about
        ``bucket_size`` items is a few random blocks, and its batches are yielded together, so
        the loader reads near-sequential runs of files instead of seeking at random."""
        self.durations = list(durations)
        self.block_size = int(block_size)
        self.max_seconds = max_seconds
        self.max_batch = max_batch
        self.shuffle = shuffle
        self.seed = seed
        self.bucket_size = bucket_size
        self.epoch = 0
        self.start = 0  # batches of this epoch already consumed (resume mid-epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _pack(self, chunk: List[int]) -> List[List[int]]:
        batches: List[List[int]] = []
        cur: List[int] = []
        longest = 0.0
        for i in sorted(chunk, key=lambda i: self.durations[i]):
            d = self.durations[i]
            if cur and (max(longest, d) * (len(cur) + 1) > self.max_seconds or len(cur) >= self.max_batch):
                batches.append(cur)
                cur, longest = [], 0.0
            cur.append(i)
            longest = max(longest, d)
        if cur:
            batches.append(cur)
        return batches

    def _block_batches(self, rng: random.Random) -> List[List[int]]:
        n, b = len(self.durations), self.block_size
        blocks = [list(range(s, min(s + b, n))) for s in range(0, n, b)]
        if self.shuffle:
            rng.shuffle(blocks)
        per_bucket = max(1, self.bucket_size // b)
        out: List[List[int]] = []
        for c in range(0, len(blocks), per_bucket):
            batches = self._pack([i for blk in blocks[c : c + per_bucket] for i in blk])
            if self.shuffle:
                rng.shuffle(batches)
            out += [sorted(x) for x in batches]  # read each batch's files in disk order
        return out

    def _batches(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        if self.block_size > 0:
            return self._block_batches(rng)
        idx = list(range(len(self.durations)))
        if self.shuffle:
            rng.shuffle(idx)
        batches: List[List[int]] = []
        for s in range(0, len(idx), self.bucket_size):
            chunk = sorted(idx[s : s + self.bucket_size], key=lambda i: self.durations[i])
            cur: List[int] = []
            longest = 0.0
            for i in chunk:
                d = self.durations[i]
                if cur and (max(longest, d) * (len(cur) + 1) > self.max_seconds or len(cur) >= self.max_batch):
                    batches.append(cur)
                    cur, longest = [], 0.0
                cur.append(i)
                longest = max(longest, d)
            if cur:
                batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._batches()[self.start:])

    def __len__(self) -> int:
        return max(0, len(self._batches()) - self.start)
