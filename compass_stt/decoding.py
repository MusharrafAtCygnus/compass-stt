"""Inference: greedy / sampling / beam-search decoding with Whisper-style logit rules,
plus CTC decoding and joint CTC-attention rescoring.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .audio import TIME_PRECISION
from .tokenizer import Tokenizer


@dataclass(frozen=True)
class DecodingOptions:
    task: str = "transcribe"
    language: Optional[str] = "en"  # None = detect
    temperature: float = 0.0
    sample_len: Optional[int] = None  # max tokens to sample
    best_of: Optional[int] = None  # independent samples when temperature > 0
    beam_size: Optional[int] = None  # None/1 = greedy
    patience: Optional[float] = None
    length_penalty: Optional[float] = None  # None = average log-prob; else GNMT alpha
    ctc_weight: float = 0.0  # >0: rescore final hypotheses with the CTC head
    lm: Optional[Any] = None  # a compass_stt.lm.TokenLM for shallow fusion (default: the model's attached LM)
    use_model_lm: bool = True  # False: ignore an LM attached with compass_stt.lm.attach_lm
    lm_weight: float = 0.0  # >0 with ``lm``: add lm_weight * log p_lm to every step's scores
    lm_bonus: float = 0.0  # per-token reward with fusion (offsets the LM's preference for short output)
    prompt: Optional[Union[str, List[int]]] = None  # previous-context text
    prefix: Optional[Union[str, List[int]]] = None  # forced start of the transcript
    suppress_tokens: Optional[Union[str, Sequence[int]]] = "-1"
    suppress_blank: bool = True
    without_timestamps: bool = False
    max_initial_timestamp: Optional[float] = 1.0
    fp16: bool = False


@dataclass
class DecodingResult:
    audio_features: Optional[Tensor]
    language: str
    language_probs: Optional[Dict[str, float]] = None
    tokens: List[int] = field(default_factory=list)
    text: str = ""
    avg_logprob: float = float("nan")
    no_speech_prob: float = float("nan")
    temperature: float = float("nan")
    compression_ratio: float = float("nan")


def compression_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / max(1, len(zlib.compress(b)))


# ---------------------------------------------------------------------------
# Logit filters
# ---------------------------------------------------------------------------

class LogitFilter:
    def apply(self, logits: Tensor, tokens: Tensor) -> None:
        raise NotImplementedError


class SuppressBlank(LogitFilter):
    def __init__(self, tokenizer: Tokenizer, sample_begin: int):
        self.sample_begin = sample_begin
        self.ids = sorted(set(tokenizer.encode(" ")) | {tokenizer.eot} | {tokenizer.sp.PieceToId("\u2581")})

    def apply(self, logits: Tensor, tokens: Tensor) -> None:
        if tokens.shape[1] == self.sample_begin:
            logits[:, self.ids] = -np.inf


class SuppressTokens(LogitFilter):
    def __init__(self, ids: Sequence[int]):
        self.ids = list(ids)

    def apply(self, logits: Tensor, tokens: Tensor) -> None:
        if self.ids:
            logits[:, self.ids] = -np.inf


class ApplyTimestampRules(LogitFilter):
    """Constrain timestamp tokens: paired, monotonic, within the audio duration."""

    def __init__(self, tokenizer: Tokenizer, sample_begin: int, max_initial_timestamp_index: Optional[int],
                 max_timestamp_index: Optional[Tensor] = None):
        self.tokenizer = tokenizer
        self.sample_begin = sample_begin
        self.max_initial_timestamp_index = max_initial_timestamp_index
        self.max_timestamp_index = max_timestamp_index  # (B,) per row, or None

    def apply(self, logits: Tensor, tokens: Tensor) -> None:
        tb = self.tokenizer.timestamp_begin
        eot = self.tokenizer.eot
        logits[:, self.tokenizer.no_timestamps] = -np.inf

        for k in range(tokens.shape[0]):
            seq = tokens[k, self.sample_begin :].tolist()
            last_ts = len(seq) >= 1 and seq[-1] >= tb
            penult_ts = len(seq) < 2 or seq[-2] >= tb
            if last_ts:
                if penult_ts:  # a pair just closed: next must be text (or eot)
                    logits[k, tb:] = -np.inf
                else:  # inside a pair: next must be a timestamp (or eot)
                    logits[k, :eot] = -np.inf
            stamps = [t for t in seq if t >= tb]
            if stamps:
                # timestamps never go backwards; a new segment can start where the last ended
                floor = stamps[-1] if (last_ts and not penult_ts) else stamps[-1] + 1
                logits[k, tb:floor] = -np.inf
            if self.max_timestamp_index is not None:
                logits[k, tb + int(self.max_timestamp_index[k]) + 1 :] = -np.inf

        if tokens.shape[1] == self.sample_begin:
            logits[:, :tb] = -np.inf  # the transcript must start with a timestamp
            if self.max_initial_timestamp_index is not None:
                logits[:, tb + self.max_initial_timestamp_index + 1 :] = -np.inf

        # if a timestamp is more likely than any single text token, emit a timestamp
        logprobs = F.log_softmax(logits.float(), dim=-1)
        ts_lp = logprobs[:, tb:].logsumexp(dim=-1)
        text_max = logprobs[:, :tb].max(dim=-1).values
        force = ts_lp > text_max
        if force.any():
            logits[force, :tb] = -np.inf


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_suppress_tokens(tokenizer: Tokenizer, suppress: Optional[Union[str, Sequence[int]]]) -> List[int]:
    if suppress is None:
        ids: List[int] = []
    elif isinstance(suppress, str):
        ids = [int(t) for t in suppress.split(",") if t.strip()]
    else:
        ids = list(suppress)
    if -1 in ids:
        ids = [t for t in ids if t >= 0] + list(tokenizer.non_speech_tokens)
    ids += [tokenizer.transcribe, tokenizer.translate, tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
            tokenizer.no_speech]
    ids += list(tokenizer.all_language_tokens)
    return sorted(set(ids))


@torch.no_grad()
def detect_language(model, mel: Tensor, tokenizer: Optional[Tokenizer] = None,
                    mel_lengths: Optional[Tensor] = None) -> Tuple[List[str], List[Dict[str, float]]]:
    """Return the most likely language code and the per-language probabilities for each audio."""
    tokenizer = tokenizer or model.tokenizer
    single = mel.ndim == 2
    if single:
        mel = mel.unsqueeze(0)
    xa, mask = model.embed_audio(mel.to(model.device), mel_lengths)
    tokens = torch.full((mel.shape[0], 1), tokenizer.sot, device=model.device)
    logits = model.logits(tokens, xa, mask)[:, 0]
    lang_ids = list(tokenizer.all_language_tokens)
    probs = logits[:, lang_ids].softmax(dim=-1).cpu()
    codes = tokenizer.all_language_codes
    best = [codes[int(i)] for i in probs.argmax(dim=-1)]
    all_probs = [{c: float(p) for c, p in zip(codes, row)} for row in probs]
    return best, all_probs


def ctc_greedy_decode(ctc_logits: Tensor, lengths: Optional[Tensor], tokenizer: Tokenizer) -> List[str]:
    """Best-path CTC decoding (blank is the last CTC class)."""
    blank = ctc_logits.shape[-1] - 1
    best = ctc_logits.argmax(dim=-1).cpu()
    texts = []
    for i in range(best.shape[0]):
        n = int(lengths[i]) if lengths is not None else best.shape[1]
        seq = best[i, :n].tolist()
        out, prev = [], None
        for t in seq:
            if t != prev and t != blank:
                out.append(t)
            prev = t
        texts.append(tokenizer.decode(out))
    return texts


def ctc_sequence_logprob(ctc_logprobs: Tensor, length: int, text_tokens: List[int]) -> float:
    """log P_ctc(text | audio) for one utterance. ``ctc_logprobs``: ``(T, V)``."""
    blank = ctc_logprobs.shape[-1] - 1
    if not text_tokens:
        return float(ctc_logprobs[:length, blank].sum())
    loss = F.ctc_loss(
        ctc_logprobs[:length].unsqueeze(1),
        torch.tensor([text_tokens], dtype=torch.long),
        torch.tensor([length]), torch.tensor([len(text_tokens)]),
        blank=blank, reduction="sum", zero_infinity=False,
    )
    return -float(loss)


# ---------------------------------------------------------------------------
# Main decoding routine
# ---------------------------------------------------------------------------

class _Decoder:
    def __init__(self, model, options: DecodingOptions, tokenizer: Tokenizer):
        self.model = model
        self.options = options
        self.tokenizer = tokenizer.with_options(language=options.language or "en", task=options.task)
        self.n_ctx = model.dims.n_text_ctx
        self.sample_len = options.sample_len or self.n_ctx // 2

    def _initial_tokens(self) -> List[int]:
        tok = self.tokenizer
        tokens = list(tok.sot_sequence)
        if self.options.without_timestamps:
            tokens.append(tok.no_timestamps)
        if self.options.prefix:
            prefix = self.options.prefix
            ptoks = tok.encode(" " + prefix.strip()) if isinstance(prefix, str) else list(prefix)
            if self.sample_len is not None:
                ptoks = ptoks[-(self.n_ctx // 2 - self.sample_len) :] if self.n_ctx // 2 > self.sample_len else ptoks
            tokens += ptoks
        if self.options.prompt:
            prompt = self.options.prompt
            ptoks = tok.encode(" " + prompt.strip()) if isinstance(prompt, str) else list(prompt)
            ptoks = [t for t in ptoks if t < tok.eot]
            ptoks = ptoks[-(self.n_ctx // 2 - 1) :]
            tokens = [tok.sot_prev] + ptoks + tokens
        return tokens

    def _filters(self, sample_begin: int, max_ts_index: Optional[Tensor]) -> List[LogitFilter]:
        o = self.options
        filters: List[LogitFilter] = []
        if o.suppress_blank:
            filters.append(SuppressBlank(self.tokenizer, sample_begin))
        if o.suppress_tokens:
            filters.append(SuppressTokens(get_suppress_tokens(self.tokenizer, o.suppress_tokens)))
        if not o.without_timestamps:
            max_init = None
            if o.max_initial_timestamp:
                max_init = round(o.max_initial_timestamp / TIME_PRECISION)
            filters.append(ApplyTimestampRules(self.tokenizer, sample_begin, max_init, max_ts_index))
        else:
            filters.append(SuppressTokens(list(range(self.tokenizer.timestamp_begin, self.tokenizer.n_vocab))))
        return filters

    @torch.no_grad()
    def run(self, mel: Tensor, mel_lengths: Optional[Tensor] = None) -> List[DecodingResult]:
        model, tok, o = self.model, self.tokenizer, self.options
        device = model.device
        mel = mel.to(device)
        if o.fp16 and device.type == "cuda":
            mel = mel.half()
        n_audio = mel.shape[0]
        xa, xa_mask, ctc_logits = model.embed_audio(mel, mel_lengths.to(device) if mel_lengths is not None else None,
                                                    return_ctc=True)
        enc_lengths = (xa_mask.sum(-1) if xa_mask is not None
                       else torch.full((n_audio,), xa.shape[1], device=device))

        languages = [o.language] * n_audio
        lang_probs = [None] * n_audio
        if o.language is None:
            languages, lang_probs = detect_language(model, mel, tok, mel_lengths)

        initial = self._initial_tokens()
        sample_begin = len(initial)
        sot_index = initial.index(tok.sot)
        tokens = torch.tensor([initial] * n_audio, device=device)
        if o.language is None:
            lang_col = sot_index + 1
            tokens[:, lang_col] = torch.tensor([tok.to_language_token(l) for l in languages], device=device)

        # each encoder frame is one 0.02 s timestamp step
        max_ts_index = (enc_lengths - 0).clamp(max=1500).cpu()

        beam = o.beam_size if (o.beam_size or 0) > 1 else 0
        n_group = beam if beam else (o.best_of or 1) if o.temperature > 0 else 1
        if n_group > 1:
            tokens = tokens.repeat_interleave(n_group, dim=0)
            xa = xa.repeat_interleave(n_group, dim=0)
            xa_mask = xa_mask.repeat_interleave(n_group, dim=0) if xa_mask is not None else None
            max_ts_index = max_ts_index.repeat_interleave(n_group, dim=0)
        filters = self._filters(sample_begin, max_ts_index)

        if beam:
            seqs, logps, no_speech = self._beam_search(tokens, xa, xa_mask, filters, n_audio, beam, sot_index)
        else:
            seqs, logps, no_speech = self._sample(tokens, xa, xa_mask, filters, n_audio, n_group, sot_index)

        results = []
        chosen = []
        ctc_lp = F.log_softmax(ctc_logits, dim=-1).cpu() if (ctc_logits is not None and o.ctc_weight > 0) else None
        for i in range(n_audio):
            cands = seqs[i]  # list of (token list after sample_begin, sum logprob)
            best_score, best = -np.inf, None
            for toks, lp in cands:
                toks = [t for t in toks if t != tok.eot]
                length = max(1, len(toks) + 1)
                if o.length_penalty is None:
                    att = lp / length
                else:
                    att = lp / (((5 + length) / 6) ** o.length_penalty)
                score = att
                if ctc_lp is not None:
                    text_toks = [t for t in toks if t < tok.n_text_tokens]
                    c = ctc_sequence_logprob(ctc_lp[i], int(enc_lengths[i]), text_toks)
                    score = (1 - o.ctc_weight) * lp + o.ctc_weight * c
                    score = score / length
                # the first candidate is the fallback: CTC can rate every candidate impossible (-inf,
                # e.g. more tokens than encoder frames) or a score can be NaN
                if best is None or score > best_score:
                    best_score, best = score, (toks, lp, length)
            toks, lp, length = best
            chosen.append(toks)
            text = tok.decode(toks).strip()
            results.append(DecodingResult(
                audio_features=None,
                language=languages[i],
                language_probs=lang_probs[i],
                tokens=toks,
                text=text,
                avg_logprob=lp / length,
                no_speech_prob=float(no_speech[i]),
                temperature=o.temperature,
                compression_ratio=compression_ratio(text),
            ))
        if self._fusion_active():
            # with LM fusion the beam scores include LM log-probs and the per-token bonus, so they
            # are no longer the model's confidence: report the speech model's own average
            # log-prob of the chosen tokens instead (fallback/no-speech thresholds rely on it)
            for r, lp_avg in zip(results, self._acoustic_avg_logprob(initial, chosen, xa, xa_mask, n_group)):
                r.avg_logprob = lp_avg
        return results

    def _fusion_active(self) -> bool:
        o = self.options
        if o.lm is not None:
            return o.lm_weight > 0
        return o.use_model_lm and getattr(self.model, "lm", None) is not None and self.model.lm_weight > 0

    @torch.no_grad()
    def _acoustic_avg_logprob(self, initial: List[int], chosen: List[List[int]], xa: Tensor,
                              xa_mask: Optional[Tensor], n_group: int) -> List[float]:
        """Teacher-forced average log-prob (text tokens + end-of-text) under the speech model alone."""
        eot = self.tokenizer.eot
        seqs = [list(initial) + list(t) + [eot] for t in chosen]
        seqs = [q[: self.n_ctx] for q in seqs]
        T = max(len(q) for q in seqs)
        inp = torch.full((len(seqs), T), eot, dtype=torch.long, device=xa.device)
        for b, q in enumerate(seqs):
            inp[b, : len(q)] = torch.tensor(q, device=xa.device)
        rows = torch.arange(len(seqs), device=xa.device) * n_group
        xa_i = xa.index_select(0, rows)
        mask_i = xa_mask.index_select(0, rows) if xa_mask is not None else None
        lp = F.log_softmax(self.model.logits(inp[:, :-1], xa_i, mask_i).float(), dim=-1)
        out = []
        start = len(initial)
        for b, q in enumerate(seqs):
            n = len(q) - start
            if n <= 0:
                out.append(float("nan"))
                continue
            tgt = torch.tensor(q[start:], device=xa.device)
            pos = torch.arange(start - 1, len(q) - 1, device=xa.device)
            out.append(float(lp[b, pos, tgt].mean()))
        return out

    def _fuse(self, logprobs: Tensor, tokens: Tensor, sample_begin: int) -> Tensor:
        """Shallow fusion: add the LM's next-token log-probs (text tokens and end-of-text)."""
        o, tok = self.options, self.tokenizer
        lm, weight, bonus = o.lm, o.lm_weight, o.lm_bonus
        if lm is None and o.use_model_lm and getattr(self.model, "lm", None) is not None:
            lm, weight, bonus = self.model.lm, self.model.lm_weight, self.model.lm_bonus
        if lm is None or weight <= 0:
            return logprobs
        n_text = tok.n_text_tokens
        lm_lp = lm.next_logprobs(tokens[:, sample_begin:]).to(logprobs.device)
        out = logprobs.clone()
        out[:, :n_text] += weight * lm_lp[:, :n_text] + bonus
        out[:, tok.eot] += weight * lm_lp[:, n_text]
        return out

    # -- greedy / sampling -------------------------------------------------
    def _step(self, tokens: Tensor, xa: Tensor, xa_mask: Optional[Tensor], cache: dict, first: bool) -> Tensor:
        inp = tokens if first else tokens[:, -1:]
        return self.model.logits(inp, xa, xa_mask, cache)

    def _sample(self, tokens, xa, xa_mask, filters, n_audio, n_group, sot_index):
        tok, o = self.tokenizer, self.options
        sample_begin = tokens.shape[1]
        cache: dict = {}
        sum_lp = torch.zeros(tokens.shape[0], device=tokens.device)
        done = torch.zeros(tokens.shape[0], dtype=torch.bool, device=tokens.device)
        no_speech = torch.zeros(n_audio)
        for step in range(self.sample_len):
            logits = self._step(tokens, xa, xa_mask, cache, step == 0)
            if step == 0:
                ns = logits[:, sot_index].float().softmax(-1)[:, tok.no_speech]
                no_speech = ns.view(n_audio, -1)[:, 0].cpu()
            logits = logits[:, -1].clone()
            for f in filters:
                f.apply(logits, tokens)
            logprobs = self._fuse(F.log_softmax(logits.float(), dim=-1), tokens, sample_begin)
            if o.temperature == 0:
                nxt = logprobs.argmax(dim=-1)  # = logits.argmax without fusion
            else:
                nxt = torch.distributions.Categorical(logits=logprobs / o.temperature).sample()
            cur = logprobs.gather(1, nxt[:, None]).squeeze(1)
            sum_lp = sum_lp + torch.where(done, torch.zeros_like(cur), cur)
            nxt = torch.where(done, torch.full_like(nxt, tok.eot), nxt)
            tokens = torch.cat([tokens, nxt[:, None]], dim=1)
            done = done | (nxt == tok.eot)
            if bool(done.all()) or tokens.shape[1] >= self.n_ctx:
                break
        seqs = []
        for i in range(n_audio):
            group = []
            for j in range(n_group):
                r = i * n_group + j
                group.append((tokens[r, sample_begin:].tolist(), float(sum_lp[r])))
            seqs.append(group)
        return seqs, sum_lp, no_speech

    # -- beam search -------------------------------------------------------
    def _beam_search(self, tokens, xa, xa_mask, filters, n_audio, beam, sot_index):
        tok, o = self.tokenizer, self.options
        device = tokens.device
        sample_begin = tokens.shape[1]
        patience = o.patience or 1.0
        max_cands = round(beam * patience)
        cache: dict = {}
        sum_lp = torch.zeros(n_audio * beam, device=device)
        sum_lp.view(n_audio, beam)[:, 1:] = -np.inf  # all beams start identical: keep one
        finished: List[List[Tuple[List[int], float]]] = [[] for _ in range(n_audio)]
        no_speech = torch.zeros(n_audio)
        for step in range(self.sample_len):
            logits = self._step(tokens, xa, xa_mask, cache, step == 0)
            if step == 0:
                ns = logits[:, sot_index].float().softmax(-1)[:, tok.no_speech]
                no_speech = ns.view(n_audio, beam)[:, 0].cpu()
            logits = logits[:, -1].clone()
            for f in filters:
                f.apply(logits, tokens)
            logprobs = self._fuse(F.log_softmax(logits.float(), dim=-1), tokens, sample_begin)
            V = logprobs.shape[-1]
            scores = (sum_lp[:, None] + logprobs).view(n_audio, beam * V)
            top_s, top_i = scores.topk(min(2 * beam + 1, beam * V), dim=-1)
            top_s, top_i = top_s.cpu(), top_i.cpu()

            src_rows, new_tok, new_lp = [], [], []
            for g in range(n_audio):
                kept = 0
                done_group = len(finished[g]) >= max_cands
                for s, idx in zip(top_s[g].tolist(), top_i[g].tolist()):
                    if s == -np.inf:
                        break
                    b, t = divmod(idx, V)
                    row = g * beam + b
                    if t == tok.eot:
                        if not done_group and len(finished[g]) < max_cands:
                            finished[g].append((tokens[row, sample_begin:].tolist(), s))
                        continue
                    if kept < beam:
                        src_rows.append(row)
                        new_tok.append(t)
                        new_lp.append(s)
                        kept += 1
                while kept < beam:  # pad dead beams
                    src_rows.append(g * beam)
                    new_tok.append(tok.eot)
                    new_lp.append(-np.inf)
                    kept += 1
            index = torch.tensor(src_rows, device=device)
            tokens = torch.cat([tokens.index_select(0, index), torch.tensor(new_tok, device=device)[:, None]], dim=1)
            sum_lp = torch.tensor(new_lp, device=device, dtype=torch.float)
            self.model.reorder_cache(cache, index)
            if all(len(f) >= max_cands for f in finished) or tokens.shape[1] >= self.n_ctx:
                break
            if bool(torch.isinf(sum_lp).all()):
                break

        seqs = []
        for g in range(n_audio):
            cands = list(finished[g])
            if not cands:  # nothing finished: fall back to the live beams
                for b in range(beam):
                    row = g * beam + b
                    if not np.isinf(float(sum_lp[row])):
                        cands.append((tokens[row, sample_begin:].tolist(), float(sum_lp[row])))
            if not cands:
                cands = [([], -1e9)]
            seqs.append(cands)
        return seqs, sum_lp, no_speech


def decode(model, mel: Tensor, options: DecodingOptions = DecodingOptions(),
           mel_lengths: Optional[Tensor] = None, **kwargs) -> Union[DecodingResult, List[DecodingResult]]:
    """Decode one ``(n_mels, T)`` or a batch ``(B, n_mels, T)`` of log-Mel spectrograms."""
    if kwargs:
        options = replace(options, **kwargs)
    single = mel.ndim == 2
    if single:
        mel = mel.unsqueeze(0)
    results = _Decoder(model, options, model.tokenizer).run(mel, mel_lengths)
    return results[0] if single else results
