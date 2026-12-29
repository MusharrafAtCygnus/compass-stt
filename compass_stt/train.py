"""Train a Compass STT model.

Example (CPU smoke test)::

    python -m compass_stt.train --train data/train.jsonl --dev data/dev.jsonl \
        --preset nano --out runs/nano --max-steps 20000 --batch-seconds 240

Joint objective: label-smoothed cross-entropy on the decoder plus a CTC loss on
the encoder (``--ctc-weight``). CTC aligns the encoder monotonically with the
transcript, which speeds up convergence and greatly reduces the attention
decoder's hallucination/looping failure modes; it is also usable as a fast
decoding path and for rescoring.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import threading
import time
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import checkpoint_dict, write_checkpoint
from .data.dataset import (IGNORE_INDEX, NO_AUGMENT, AugmentConfig, DurationBatchSampler, SpeechDataset,
                           batch_features, collate, read_manifest)
from .decoding import DecodingOptions, ctc_greedy_decode, decode
from .metrics import wer
from .model import PRESETS, CompassSTT, ModelDimensions
from .normalizers import EnglishTextNormalizer
from .process_priority import prefer_fast_cores, worker_init
from .tokenizer import Tokenizer, train_sentencepiece


def build_tokenizer(args, train_records: List[dict]) -> Tokenizer:
    if args.tokenizer and os.path.exists(args.tokenizer):
        return Tokenizer.from_file(args.tokenizer, languages=tuple(args.languages))
    texts = [r["text"] for r in train_records]
    for path in args.tokenizer_text or []:
        with open(path, encoding="utf-8", errors="ignore") as f:
            texts += [l.strip() for l in f if l.strip()]
    prefix = os.path.join(args.out, "tokenizer")
    model_path = train_sentencepiece(texts, prefix, vocab_size=args.vocab_size)
    return Tokenizer.from_file(model_path, languages=tuple(args.languages))


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}

        self._cache = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        d = min(self.decay, (1 + step) / (10 + step))
        key = (id(model), id(self.shadow))
        if self._cache is None or self._cache[0] != key:
            sd = model.state_dict()  # detached views that share storage with the live weights
            names = [k for k in self.shadow if k in sd]
            self._cache = (key, [self.shadow[k] for k in names], [sd[k] for k in names])
        _, dst, src = self._cache
        if all(s.dtype == x.dtype and s.device == x.device for s, x in zip(src, dst)):
            # two fused multi-tensor kernels instead of two small kernels per tensor
            torch._foreach_mul_(dst, d)
            torch._foreach_add_(dst, src, alpha=1 - d)
        else:
            for x, s in zip(dst, src):
                x.mul_(d).add_(s.detach().float(), alpha=1 - d)

    def state_dict(self, model: torch.nn.Module) -> dict:
        sd = model.state_dict()
        return {k: (self.shadow[k].to(v.dtype) if k in self.shadow else v) for k, v in sd.items()}


def _rss_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def lr_at(step: int, args, train_hours: float = 0.0) -> float:
    """Linear warm-up, then cosine decay to ``min_lr``.

    Decay progress is the larger of step progress (``step / max_steps``) and, when
    ``--schedule-hours`` is set, time progress (training hours so far, across resumed
    sessions, / ``schedule_hours``). The time-based schedule makes a run end fully
    annealed even when the achievable number of steps is not known in advance.
    """
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    if args.schedule_hours > 0:
        progress = max(progress, train_hours / args.schedule_hours)
    progress = min(1.0, progress)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def compute_loss(model: CompassSTT, batch: dict, args, device, aug: Optional[AugmentConfig] = None) -> tuple:
    # Lengths stay on the CPU (masks, SpecAugment and CTC read them there) and every
    # host-to-device copy is non_blocking (batches arrive in pinned memory): nothing in
    # this function waits for the GPU, so the CPU can queue work ahead of it.
    mel_lengths = batch["mel_lengths"].cpu()
    if "audio" in batch:  # features computed on the training device
        with torch.autocast(device.type, enabled=False):
            mel = batch_features(batch["audio"].to(device, non_blocking=True), mel_lengths, model.dims.n_mels,
                                 aug, batch.get("spec_augment"))
    else:
        mel = batch["mel"].to(device, non_blocking=True)
    tokens = batch["tokens"].to(device, non_blocking=True)
    targets = batch["targets"].to(device, non_blocking=True)
    xa, mask, ctc_logits = model.embed_audio(mel, mel_lengths, return_ctc=True)
    logits = model.decoder(tokens, xa, mask)
    ce = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1), ignore_index=IGNORE_INDEX,
                         label_smoothing=args.label_smoothing)
    loss = ce
    ctc = torch.zeros((), device=device)
    if ctc_logits is not None and args.ctc_weight > 0:
        enc_len = model.encoder.output_lengths(mel_lengths)
        lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)  # (T, B, V)
        ctc = F.ctc_loss(lp, batch["ctc_targets"].to(device, non_blocking=True), enc_len, batch["ctc_lengths"].cpu(),
                         blank=ctc_logits.shape[-1] - 1, reduction="sum", zero_infinity=True)
        ctc = ctc / max(1, int(batch["ctc_lengths"].sum()))
        loss = (1 - args.ctc_weight) * ce + args.ctc_weight * ctc
    with torch.no_grad():
        valid = targets != IGNORE_INDEX
        acc = ((logits.argmax(-1) == targets) & valid).sum().float() / valid.sum().clamp(min=1)
    return loss, ce.detach(), ctc.detach(), acc


@torch.no_grad()
def evaluate(model: CompassSTT, records: List[dict], tokenizer: Tokenizer, device, max_utts: int = 300,
             batch_size: int = 32, beam_size: int = 1, log_examples: int = 3) -> dict:
    model.eval()
    recs = records[:max_utts]
    ds = SpeechDataset(recs, tokenizer, NO_AUGMENT, n_mels=model.dims.n_mels)
    refs, hyps, ctc_hyps = [], [], []
    order = sorted(range(len(recs)), key=lambda i: float(recs[i].get("duration", 0)))
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        batch = collate([ds[i] for i in idx])
        mel, lengths = batch["mel"].to(device), batch["mel_lengths"].to(device)
        res = decode(model, mel, DecodingOptions(without_timestamps=True, beam_size=beam_size), mel_lengths=lengths)
        hyps += [r.text for r in res]
        refs += [recs[i]["text"] for i in idx]
        if model.ctc_head is not None:
            _, mask, ctc_logits = model.embed_audio(mel, lengths, return_ctc=True)
            enc_len = mask.sum(-1) if mask is not None else None
            ctc_hyps += ctc_greedy_decode(ctc_logits, enc_len, tokenizer)
    norm = EnglishTextNormalizer()
    out = {"wer": wer(refs, hyps, norm)["wer"], "cer": wer(refs, hyps, norm)["cer"], "n": len(refs)}
    if ctc_hyps:
        out["ctc_wer"] = wer(refs, ctc_hyps, norm)["wer"]
    out["examples"] = [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps))[:log_examples]]
    model.train()
    return out


def timed_iter(it, timing: dict):
    """Yield from ``it``, adding the time spent waiting for each item to ``timing['wait']``."""
    it = iter(it)
    while True:
        t = time.perf_counter()
        try:
            item = next(it)
        except StopIteration:
            return
        timing["wait"] = timing.get("wait", 0.0) + time.perf_counter() - t
        yield item


def echo_iter(it, timing: dict, max_echo: int = 1, pool: int = 8):
    """Yield ``(batch, fresh)`` pairs from ``it``, re-using recent batches while new ones are not ready.

    Data echoing (Choi et al., 2019): when the input pipeline is slower than the GPU, recent
    batches are trained on again (each up to ``max_echo`` times in all) instead of leaving the GPU
    idle; SpecAugment runs on the training device, so every repeat sees fresh masks. Batches from
    parallel loader workers arrive in bursts, so repeats come from a pool of the last ``pool``
    batches (least-used first), not only the latest one. A batch is only repeated while nothing
    new is waiting, so the rate at which new data arrives is unchanged. ``fresh`` is False for
    repeats. Time spent blocked on new data is added to ``timing['wait']``.
    """
    if max_echo <= 1:
        for item in timed_iter(it, timing):
            yield item, True
        return
    import collections
    import queue

    q: "queue.Queue" = queue.Queue(maxsize=2)
    end = object()

    def fill():
        try:
            for item in it:
                q.put(item)
        except BaseException as e:  # surface loader errors in the training thread
            q.put(e)
        q.put(end)

    threading.Thread(target=fill, name="echo-loader", daemon=True).start()
    recent: "collections.deque" = collections.deque(maxlen=max(1, pool))  # [batch, uses]

    def take(item):
        if isinstance(item, BaseException):
            raise item
        return item

    while True:
        try:
            nxt = q.get_nowait()
        except queue.Empty:
            spare = [e for e in recent if e[1] < max_echo]
            if spare:
                e = min(spare, key=lambda e: e[1])
                e[1] += 1
                yield e[0], False
                continue
            t = time.perf_counter()
            nxt = q.get()
            timing["wait"] = timing.get("wait", 0.0) + time.perf_counter() - t
        nxt = take(nxt)
        if nxt is end:
            return
        recent.append([nxt, 1])
        yield nxt, True


def cpu_snapshot(obj):
    """Deep copy of every tensor in a (nested) checkpoint payload onto the CPU."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: cpu_snapshot(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(cpu_snapshot(v) for v in obj)
    return obj


class AsyncCheckpointWriter:
    """Writes checkpoints on a background thread so the training loop never waits for the disk.

    The payload is copied to the CPU before ``submit`` returns, so training can keep
    updating the weights while the file is written. One write is in flight at a time.
    """

    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        # CPU copies are made into buffers kept from the previous save of the same layout: freshly
        # allocated snapshots of a few hundred MB were not returned to the OS by the Windows heap,
        # so every save left ~0.3 GB behind
        self._buffers: dict = {}

    def _snapshot(self, obj, key=()):
        if torch.is_tensor(obj):
            t = obj.detach()
            buf = self._buffers.get(key)
            if buf is None or buf.shape != t.shape or buf.dtype != t.dtype:
                buf = self._buffers[key] = torch.empty(t.shape, dtype=t.dtype, device="cpu")
            buf.copy_(t)
            return buf
        if isinstance(obj, dict):
            return {k: self._snapshot(v, key + (k,)) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(self._snapshot(v, key + (i,)) for i, v in enumerate(obj))
        return obj

    def _run(self, ckpt: dict, path: str) -> None:
        try:
            write_checkpoint(ckpt, path)
        except BaseException as e:  # surfaced on the next submit()/wait()
            self._error = e

    def submit(self, ckpt: dict, path: str) -> None:
        self.wait()  # the previous write is done, so its buffers can be overwritten
        snap = self._snapshot(ckpt, (path,))
        self._thread = threading.Thread(target=self._run, args=(snap, path), daemon=False)
        self._thread.start()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._error is not None:
            err, self._error = self._error, None
            raise RuntimeError(f"checkpoint write failed: {err}") from err


def main(argv=None):
    p = argparse.ArgumentParser(description="Train a Compass STT model")
    p.add_argument("--train", nargs="+", required=True, help="training manifest(s) (.jsonl)")
    p.add_argument("--dev", nargs="*", default=[], help="dev manifest(s) for WER evaluation")
    p.add_argument("--out", required=True)
    p.add_argument("--preset", default="nano", choices=sorted(PRESETS))
    p.add_argument("--dims", default=None, help="JSON overrides for ModelDimensions")
    p.add_argument("--tokenizer", default=None, help="existing SentencePiece .model (else trained)")
    p.add_argument("--tokenizer-text", nargs="*", default=None, help="extra text files for tokenizer training")
    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--languages", nargs="+", default=["en"])
    p.add_argument("--n-mels", type=int, default=80)
    p.add_argument("--init", default=None, help="initialise weights from a checkpoint (fine-tuning)")
    p.add_argument("--resume", action="store_true", help="resume from OUT/last.pt if present")
    p.add_argument("--fresh-epoch", action="store_true",
                   help="with --resume: start a new epoch instead of continuing the saved position (use after "
                        "changing the training data of a run whose checkpoint predates data signatures)")
    # optimisation
    p.add_argument("--max-steps", type=int, default=50000)
    p.add_argument("--time-budget", type=float, default=0,
                   help="stop this session after this many hours (0 = no limit)")
    p.add_argument("--schedule-hours", type=float, default=0,
                   help="total training hours (summed over resumed sessions) over which the LR decays; "
                        "training stops when they are used up (0 = step-based schedule only)")
    p.add_argument("--batch-seconds", type=float, default=300.0, help="audio seconds per batch")
    p.add_argument("--max-batch", type=int, default=128)
    p.add_argument("--max-item-seconds", type=float, default=29.5,
                   help="cap on the length of (stitched) training clips; lower it to save memory")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--max-echo", type=int, default=1,
                   help="data echoing: train on a batch up to this many times (fresh SpecAugment masks each "
                        "time) while the next batch is still loading; 1 = off. Helps when data loading, "
                        "not the GPU, limits speed (high data_wait_frac)")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=1500)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--ctc-weight", type=float, default=0.3)
    p.add_argument("--ema", type=float, default=0.9995, help="EMA decay (0 = off)")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--augment-from-step", type=int, default=3000,
                   help="train on clean audio until this step, then switch augmentation on (at the next epoch "
                        "boundary). Heavy augmentation from step 0 can leave the CTC head stuck emitting only "
                        "blanks on real speech; 0 = augment from the start")
    p.add_argument("--concat-prob", type=float, default=0.35)
    p.add_argument("--timestamp-prob", type=float, default=0.5)
    p.add_argument("--telephone-prob", type=float, default=0.08,
                   help="share of utterances passed through a simulated phone line (G.711, 8 kHz, packet loss)")
    p.add_argument("--noise-prob", type=float, default=0.6)
    p.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-pin-memory", action="store_true",
                   help="do not stage batches in pinned host memory (its cache grows with variable batch "
                        "shapes; costs nothing when training waits on the disk anyway)")
    p.add_argument("--locality-block", type=int, default=0,
                   help="batch from blocks of this many consecutive manifest records (data on a hard disk: "
                        "near-sequential reads instead of random seeks); 0 = fully random")
    p.add_argument("--device-features", default="auto", choices=["auto", "on", "off"],
                   help="compute log-Mel/SpecAugment on the training device (default: on when using CUDA)")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--priority", default="high", choices=["normal", "above_normal", "high"],
                   help="Windows: priority class of the training process (DataLoader workers stay normal); "
                        "power throttling (efficiency mode) is always turned off so the scheduler keeps the "
                        "GPU-feeding thread on fast cores")
    p.add_argument("--seed", type=int, default=0)
    # bookkeeping
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-utts", type=int, default=300)
    p.add_argument("--save-every", type=int, default=1000)
    args = p.parse_args(argv)

    if sys.platform == "win32":
        print(f"process: {prefer_fast_cores(args.priority)}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda" and args.amp != "off":
        native_bf16 = torch.cuda.get_device_capability()[0] >= 8  # Ampere+; T4/V100 only emulate bf16
        amp_dtype = torch.bfloat16 if (args.amp == "bf16" or (args.amp == "auto" and native_bf16)) else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_records = read_manifest(args.train)
    data_signature = f"{len(train_records)} utts, {sum(float(r.get('duration', 0)) for r in train_records):.0f} s"
    dev_records = read_manifest(args.dev) if args.dev else []
    random.Random(0).shuffle(dev_records)
    print(f"train utterances: {len(train_records)}  "
          f"({sum(float(r.get('duration', 0)) for r in train_records) / 3600:.1f} h)  dev: {len(dev_records)}",
          flush=True)

    last_path = os.path.join(args.out, "last.pt")
    resume_ckpt = torch.load(last_path, map_location="cpu", weights_only=False) if (
        args.resume and os.path.exists(last_path)) else None
    init_ckpt = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None

    if resume_ckpt is not None:
        tokenizer = Tokenizer.from_state_dict(resume_ckpt["tokenizer"])
        dims = ModelDimensions(**resume_ckpt["dims"])
    elif init_ckpt is not None:
        tokenizer = Tokenizer.from_state_dict(init_ckpt["tokenizer"])
        dims = ModelDimensions(**init_ckpt["dims"])
        dims.dropout = args.dropout
    else:
        tokenizer = build_tokenizer(args, train_records)
        cfg = dict(PRESETS[args.preset])
        if args.dims:
            cfg.update(json.loads(args.dims))
        dims = ModelDimensions(n_mels=args.n_mels, n_vocab=tokenizer.n_vocab, n_ctc_vocab=tokenizer.n_text_tokens + 1,
                               dropout=args.dropout, **cfg)
    tokenizer.save(os.path.join(args.out, "tokenizer.model"))

    model = CompassSTT(dims)
    model.tokenizer = tokenizer
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
    elif init_ckpt is not None:
        model.load_state_dict({k: v.float() for k, v in init_ckpt["model_state_dict"].items()})
    model.to(device)
    print(f"model: {model.num_parameters() / 1e6:.2f}M parameters  dims={dims.to_dict()}", flush=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"args": vars(args), "dims": dims.to_dict()}, f, indent=2)

    decay, no_decay = [], []
    for n, prm in model.named_parameters():
        (no_decay if prm.ndim < 2 or "embedding" in n or n.endswith(".bias") else decay).append(prm)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    ema = EMA(model, args.ema) if args.ema > 0 else None
    step, epoch, best_wer = 0, 0, float("inf")
    epoch_batches = 0
    prev_train_hours = 0.0
    if resume_ckpt is not None:
        prev_train_hours = float(resume_ckpt.get("train_hours", 0.0))
        opt.load_state_dict(resume_ckpt["optimizer"])
        step, epoch = resume_ckpt["step"], resume_ckpt["epoch"]
        # continue the epoch where it stopped instead of replaying its first batches; if the training
        # data changed (other manifests or mix), the old position means nothing: start a fresh epoch
        epoch_batches = int(resume_ckpt.get("epoch_batches", 0))
        old_sig = resume_ckpt.get("data_signature")
        if args.fresh_epoch or (old_sig is not None and old_sig != data_signature):
            print(f"training data changed ({old_sig} -> {data_signature}): starting epoch {epoch + 1} fresh",
                  flush=True)
            epoch, epoch_batches = epoch + 1, 0
        best_wer = resume_ckpt.get("best_wer", best_wer)
        if ema is not None and "ema_state_dict" in resume_ckpt:
            ema.shadow = {k: v.float().to(device) for k, v in resume_ckpt["ema_state_dict"].items()
                          if v.is_floating_point()}
        print(f"resumed from step {step}", flush=True)

    full_aug = NO_AUGMENT if args.no_augment else AugmentConfig(concat_prob=args.concat_prob,
                                                                 timestamp_prob=args.timestamp_prob,
                                                                 telephone_prob=args.telephone_prob,
                                                                 noise_prob=args.noise_prob)

    def aug_for(at_step: int) -> AugmentConfig:
        return full_aug if at_step >= args.augment_from_step else NO_AUGMENT

    aug = aug_for(step)
    device_features = args.device_features == "on" or (args.device_features == "auto" and device.type == "cuda")
    train_ds = SpeechDataset(train_records, tokenizer, aug, n_mels=dims.n_mels, max_text_len=dims.n_text_ctx - 8,
                             seed=args.seed, return_audio=device_features, max_seconds=args.max_item_seconds)
    del train_records  # the dataset keeps a packed copy (CompactRecords); free the list of dicts
    loader_kw = dict(collate_fn=collate, num_workers=args.workers,
                     pin_memory=device.type == "cuda" and not args.no_pin_memory)
    if args.workers > 0:
        loader_kw.update(persistent_workers=False, prefetch_factor=4, worker_init_fn=worker_init)

    fwd_model = torch.compile(model) if args.compile else model
    log_path = os.path.join(args.out, "log.jsonl")
    t_start = time.time()
    t_last = time.time()
    agg = {"loss": 0.0, "ce": 0.0, "ctc": 0.0, "acc": 0.0, "n": 0, "audio_s": 0.0, "echoes": 0}

    def save(path, extra=None):
        payload = {"optimizer": opt.state_dict(), "step": step, "epoch": epoch, "epoch_batches": epoch_batches,
                   "data_signature": data_signature,
                   "best_wer": best_wer,
                   "train_hours": prev_train_hours + (time.time() - t_start) / 3600}
        if ema is not None:
            payload["ema_state_dict"] = ema.state_dict(model)
        payload.update(extra or {})
        writer.submit(checkpoint_dict(model, payload), path)

    def export_best(path):
        # a small inference-only checkpoint with the EMA weights
        m = copy.deepcopy(model)
        if ema is not None:
            m.load_state_dict(ema.state_dict(model))
        m.dims.dropout = 0.0
        writer.submit(checkpoint_dict(m, {"step": step}), path)

    def epoch_loader(ep: int, at_step: int, skip: int = 0):
        """An iterator over epoch ``ep``'s batches, with its own copy of the dataset.

        Creating the iterator starts its worker processes, so the next epoch's loader
        is made shortly before the current one runs out: the workers' start-up (slow
        on Windows, where they are spawned) then overlaps with training.
        """
        ds = copy.copy(train_ds)
        ds.aug = aug_for(at_step)
        ds.set_epoch(ep)
        sampler = DurationBatchSampler(ds.durations(), args.batch_seconds, args.max_batch,
                                       seed=args.seed + ep, block_size=args.locality_block)
        sampler.start = skip
        if skip:
            print(f"epoch {ep}: skipping its first {skip} batches (already trained on)", flush=True)
        return ds.aug, len(sampler), iter(DataLoader(ds, batch_sampler=sampler, **loader_kw))

    writer = AsyncCheckpointWriter()
    # per-interval timing: host time waiting for data, and the GPU-timeline span of each step
    timing: dict = {}
    use_events = device.type == "cuda"
    step_events: list = []
    done = False
    n_oom = 0
    model.train()
    prefetch_batches = 300 if args.workers > 0 else 0
    pending = None
    while not done:
        new_aug, n_batches, loader = pending or epoch_loader(epoch, step, epoch_batches)
        first_batch = epoch_batches
        pending = None
        if new_aug is not aug or step == 0:
            print(f"step {step}: augmentation {'on' if new_aug is not NO_AUGMENT else 'off'}", flush=True)
        aug = train_ds.aug = new_aug
        i, micro = -1, 0
        for batch, fresh in echo_iter(loader, timing, args.max_echo):
            if fresh:
                i += 1
            epoch_batches = first_batch + i + 1
            if use_events:
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_start.record()
            if prefetch_batches and pending is None and i == max(0, n_batches - prefetch_batches):
                pending = epoch_loader(epoch + 1, step)
            train_hours = prev_train_hours + (time.time() - t_start) / 3600
            lr = lr_at(step, args, train_hours)
            for g in opt.param_groups:
                g["lr"] = lr
            try:
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss, ce, ctc, acc = compute_loss(fwd_model, batch, args, device, aug)
                scaler.scale(loss / args.accum).backward()
            except torch.OutOfMemoryError:
                # an unusually heavy batch: drop it instead of killing the run
                opt.zero_grad(set_to_none=True)
                loss = ce = ctc = acc = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                n_oom += 1
                print(f"OOM on a batch of {len(batch['tokens'])} items "
                      f"({float(batch['mel_lengths'].sum()) / 100:.0f}s audio), skipped ({n_oom} so far). "
                      f"Lower --batch-seconds if this repeats.", flush=True)
                if n_oom > 50:
                    raise
                continue
            # accumulate on the device; reading the values back only at log time avoids a
            # GPU synchronisation on every step
            agg["loss"] += loss.detach().float()
            agg["ce"] += ce.float()
            agg["ctc"] += ctc.float()
            agg["acc"] += acc.float()
            agg["n"] += 1
            if fresh:  # audio_x_realtime stays the rate of new audio
                agg["audio_s"] += float(batch["mel_lengths"].sum()) / 100.0
            else:
                agg["echoes"] += 1
            micro += 1
            if micro % args.accum != 0:
                continue
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model, step)
            if use_events:
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_end.record()
                step_events.append((ev_start, ev_end))
            step += 1

            if step % args.log_every == 0:
                dt = time.time() - t_last
                t_last = time.time()
                n = max(1, agg["n"])
                rec = {"step": step, "epoch": epoch, "lr": lr, "loss": float(agg["loss"]) / n,
                       "ce": float(agg["ce"]) / n, "ctc": float(agg["ctc"]) / n, "acc": float(agg["acc"]) / n,
                       "gnorm": float(gnorm),
                       "audio_x_realtime": agg["audio_s"] / max(dt, 1e-6),
                       "elapsed_h": (time.time() - t_start) / 3600, "rss_gb": _rss_gb()}
                rec["data_wait_frac"] = round(timing.pop("wait", 0.0) / max(dt, 1e-6), 3)
                if args.max_echo > 1:
                    rec["echo_frac"] = round(agg["echoes"] / n, 3)
                if step_events:
                    step_events[-1][1].synchronize()
                    gpu_s = sum(a.elapsed_time(b) for a, b in step_events) / 1000.0
                    rec["gpu_span_frac"] = round(gpu_s / max(dt, 1e-6), 3)
                    rec["gpu_ms_per_step"] = round(1000.0 * gpu_s / len(step_events), 1)
                    step_events.clear()
                if device.type == "cuda":
                    # allocator health: rising mallocs/retries mean the caching allocator is
                    # thrashing on varying batch shapes (slow, especially under Windows WDDM)
                    ms = torch.cuda.memory_stats(device)
                    rec.update(cuda_mallocs=int(ms.get("num_device_alloc", 0)),
                               cuda_alloc_retries=int(ms.get("num_alloc_retries", 0)),
                               cuda_reserved_gb=round(ms.get("reserved_bytes.all.current", 0) / 2**30, 2),
                               batch_items=int(batch["tokens"].shape[0]),
                               batch_frames=int(batch["mel_lengths"].max()))
                print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}),
                      flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                agg = {k: 0.0 for k in agg}
                agg["n"] = 0

            if step % args.save_every == 0:
                save(last_path)

            out_of_time = bool(args.time_budget and (time.time() - t_start) / 3600 >= args.time_budget)
            if args.schedule_hours and prev_train_hours + (time.time() - t_start) / 3600 >= args.schedule_hours:
                out_of_time = True
            if (dev_records and step % args.eval_every == 0) or step >= args.max_steps or out_of_time:
                if dev_records:
                    eval_model = model
                    if ema is not None:
                        eval_model = copy.deepcopy(model)
                        eval_model.load_state_dict(ema.state_dict(model))
                        eval_model.tokenizer = tokenizer
                    res = evaluate(eval_model, dev_records, tokenizer, device, args.eval_utts)
                    res["step"] = step
                    print("EVAL " + json.dumps(res), flush=True)
                    with open(log_path, "a") as f:
                        f.write(json.dumps({"eval": res}) + "\n")
                    if res["wer"] < best_wer:
                        best_wer = res["wer"]
                        export_best(os.path.join(args.out, "best.pt"))
                        print(f"new best dev WER {best_wer:.4f} -> {os.path.join(args.out, 'best.pt')}", flush=True)
                save(last_path)
            if step >= args.max_steps or out_of_time:
                done = True
                break
        epoch += 1
        epoch_batches = 0
    export_best(os.path.join(args.out, "final.pt"))
    writer.wait()
    print(f"done: step {step}, best dev WER {best_wer:.4f}", flush=True)


if __name__ == "__main__":
    main()
