"""A small token-level language model for shallow fusion with the Compass decoder.

The LM works on the same SentencePiece text tokens as the speech model's decoder, so its
next-token log-probabilities can be added to the decoder's during beam search
(``score = log p_asr + lm_weight * log p_lm``). It is trained on transcript text only.

Token ids: ``0 .. n_text - 1`` are text pieces; ``n_text`` is both begin- and end-of-sentence.

Train::

    python -m compass_stt.lm --train a.jsonl b.jsonl --tokenizer-from model.pt --out lm.pt --hours 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LMDims:
    n_vocab: int  # n_text + 1 (shared BOS/EOS)
    n_ctx: int = 192
    n_state: int = 512
    n_head: int = 8
    n_layer: int = 8
    dropout: float = 0.1


class _Block(nn.Module):
    def __init__(self, d: LMDims):
        super().__init__()
        self.ln1 = nn.LayerNorm(d.n_state)
        self.qkv = nn.Linear(d.n_state, 3 * d.n_state)
        self.proj = nn.Linear(d.n_state, d.n_state)
        self.ln2 = nn.LayerNorm(d.n_state)
        self.mlp = nn.Sequential(nn.Linear(d.n_state, 4 * d.n_state), nn.GELU(), nn.Linear(4 * d.n_state, d.n_state))
        self.n_head = d.n_head
        self.drop = nn.Dropout(d.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, C)))
        return x + self.drop(self.mlp(self.ln2(x)))


class TokenLM(nn.Module):
    def __init__(self, dims: LMDims):
        super().__init__()
        self.dims = dims
        self.tok = nn.Embedding(dims.n_vocab, dims.n_state)
        self.pos = nn.Embedding(dims.n_ctx, dims.n_state)
        self.blocks = nn.ModuleList([_Block(dims) for _ in range(dims.n_layer)])
        self.ln = nn.LayerNorm(dims.n_state)
        self.drop = nn.Dropout(dims.dropout)
        self.apply(self._init)
        for b in self.blocks:  # GPT-2: scale the residual projections by depth
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * dims.n_layer))
            nn.init.normal_(b.mlp[2].weight, std=0.02 / math.sqrt(2 * dims.n_layer))

    @staticmethod
    def _init(m):
        # small init: with the output tied to the token embedding, N(0, 1) embeddings give
        # logits of std ~sqrt(n_state) and training diverges
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    @property
    def bos(self) -> int:
        return self.dims.n_vocab - 1

    @property
    def device(self):
        return self.tok.weight.device

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids``: (B, T) -> logits (B, T, n_vocab). Inputs longer than ``n_ctx`` keep their last tokens."""
        ids = ids[:, -self.dims.n_ctx:]
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.drop(self.tok(ids) + self.pos(pos))
        for b in self.blocks:
            x = b(x)
        return self.ln(x) @ self.tok.weight.T  # tied output embedding

    @torch.no_grad()
    def next_logprobs(self, prefixes: torch.Tensor) -> torch.Tensor:
        """``prefixes``: (B, T) token ids *without* BOS (any id >= n_text is treated as BOS, so
        padding/ended rows are harmless) -> (B, n_vocab) log-probs of the next token."""
        n_text = self.bos
        p = prefixes.to(self.device).long()
        p = torch.where((p >= n_text) | (p < 0), torch.full_like(p, n_text), p)
        inp = torch.cat([torch.full((p.shape[0], 1), n_text, device=p.device, dtype=torch.long), p], dim=1)
        return F.log_softmax(self.forward(inp)[:, -1].float(), dim=-1)


def save_lm(lm: TokenLM, path: str, tokenizer_id: str, extra: Optional[dict] = None) -> None:
    payload = {"dims": asdict(lm.dims), "state": {k: v.detach().cpu() for k, v in lm.state_dict().items()},
               "tokenizer_id": tokenizer_id, **(extra or {})}
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_lm(path: str, device=None, tokenizer=None) -> TokenLM:
    """Load an LM (weights only, safe). Pass the speech model's tokenizer to check they match."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    lm = TokenLM(LMDims(**ck["dims"]))
    lm.load_state_dict(ck["state"])
    if tokenizer is not None and ck.get("tokenizer_id") not in (None, tokenizer_id(tokenizer)):
        raise ValueError(f"{path} was trained with a different tokenizer than this model")
    return lm.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()


# weights tuned on a 400-clip dev mix (audiobooks, meetings, parliament, talks) with beam 8 and
# CTC rescoring 0.3: dev WER 15.26% -> 13.96%
DEFAULT_LM_WEIGHT = 0.2
DEFAULT_LM_BONUS = 1.5


def attach_lm(model, lm, weight: float = DEFAULT_LM_WEIGHT, bonus: float = DEFAULT_LM_BONUS):
    """Fuse ``lm`` (a TokenLM or a path) into every decode of ``model``: transcribe, streaming,
    the server and evaluation all pick it up. Returns the model."""
    if isinstance(lm, str):
        lm = load_lm(lm, model.device, model.tokenizer)
    # stored outside the module tree: the LM must not become part of the speech model's
    # state_dict (checkpoints, weight averaging) or move/train with it
    model.__dict__["lm"] = lm.to(model.device).eval()
    model.lm_weight, model.lm_bonus = float(weight), float(bonus)
    return model


def tokenizer_id(tokenizer) -> str:
    """A fingerprint of a tokenizer's text pieces."""
    import hashlib
    h = hashlib.sha1()
    for i in range(tokenizer.n_text_tokens):
        h.update(tokenizer.sp.IdToPiece(i).encode("utf-8") + b"\0")
    return h.hexdigest()[:16]


# -- training -----------------------------------------------------------------------------

def read_texts(paths: Iterable[str]) -> List[str]:
    """Unique transcript texts from JSONL manifests (repeated manifests count once)."""
    seen, out = set(), []
    for p in dict.fromkeys(paths):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                t = json.loads(line).get("text", "").strip()
                if t and t not in seen:
                    seen.add(t)
                    out.append(t)
    return out


def encode_corpus(texts: List[str], tokenizer, n_ctx: int) -> List[np.ndarray]:
    n_text = tokenizer.n_text_tokens
    seqs = []
    for t in texts:
        ids = tokenizer.encode(" " + t)[: n_ctx - 1]  # same text form as the decoder's targets
        seqs.append(np.asarray([n_text] + ids + [n_text], dtype=np.int16))
    return seqs


def _batches(seqs: List[np.ndarray], max_tokens: int, rng: random.Random):
    order = sorted(range(len(seqs)), key=lambda i: (len(seqs[i]), rng.random()))
    batches, cur, cur_len = [], [], 0
    for i in order:
        L = len(seqs[i])
        if cur and max(cur_len, L) * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, cur_len = [], 0
        cur.append(i)
        cur_len = max(cur_len, L)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def _collate(seqs, idx, pad: int):
    L = max(len(seqs[i]) for i in idx)
    x = np.full((len(idx), L), pad, dtype=np.int64)
    for r, i in enumerate(idx):
        x[r, : len(seqs[i])] = seqs[i]
    x = torch.from_numpy(x)
    inp, tgt = x[:, :-1], x[:, 1:].clone()
    lens = torch.tensor([len(seqs[i]) - 1 for i in idx])
    tgt[torch.arange(tgt.shape[1])[None, :] >= lens[:, None]] = -100
    return inp, tgt


@torch.no_grad()
def perplexity(lm: TokenLM, seqs, max_tokens: int = 32000) -> float:
    lm.eval()
    tot, n = 0.0, 0
    for idx in _batches(seqs, max_tokens, random.Random(0)):
        inp, tgt = _collate(seqs, idx, lm.bos)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=lm.device.type == "cuda"):
            logits = lm(inp.to(lm.device))
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.to(lm.device).reshape(-1),
                               ignore_index=-100, reduction="sum")
        tot += float(loss)
        n += int((tgt != -100).sum())
    lm.train()
    return math.exp(tot / max(1, n))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", required=True, help="JSONL manifests whose 'text' fields are the corpus")
    p.add_argument("--tokenizer-from", required=True, help="a Compass checkpoint whose tokenizer the LM uses")
    p.add_argument("--out", required=True)
    p.add_argument("--hours", type=float, default=1.0, help="training time budget")
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--n-state", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=8)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-ctx", type=int, default=192)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--max-tokens", type=int, default=24000, help="tokens per batch")
    p.add_argument("--heldout", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", default=None, help="start from this LM's weights (fine-tuning); its size wins")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--cache", default=None, help="save/load the tokenised corpus here (.npz) to skip re-reading it")
    a = p.parse_args(argv)

    from . import load_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_model(a.tokenizer_from, "cpu").tokenizer
    if a.cache and os.path.exists(a.cache):
        z = np.load(a.cache)
        seqs = np.split(z["ids"], z["offsets"][1:-1])
    else:
        texts = read_texts(a.train)
        random.Random(a.seed).shuffle(texts)
        seqs = encode_corpus(texts, tok, a.n_ctx)
        if a.cache:
            offsets = np.cumsum([0] + [len(x) for x in seqs])
            np.savez(a.cache, ids=np.concatenate(seqs), offsets=offsets)
    n_held = max(1, int(len(seqs) * a.heldout))
    held, train = seqs[:n_held], seqs[n_held:]
    n_tok = sum(len(s) - 1 for s in train)
    print(f"LM corpus: {len(train)} sentences, {n_tok / 1e6:.1f}M tokens; held out {len(held)}", flush=True)

    dims = LMDims(n_vocab=tok.n_text_tokens + 1, n_ctx=a.n_ctx, n_state=a.n_state, n_head=a.n_head,
                  n_layer=a.n_layer, dropout=a.dropout)
    if a.init:
        lm = load_lm(a.init, device, tok)
        dims = lm.dims
        lm.train()
    else:
        lm = TokenLM(dims).to(device)
    print(f"LM parameters: {sum(p.numel() for p in lm.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(lm.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1)
    tid = tokenizer_id(tok)
    t0, step, best = time.time(), 0, float("inf")
    budget = a.hours * 3600
    est_steps = None
    for ep in range(a.max_epochs):
        batches = _batches(train, a.max_tokens, random.Random(a.seed + ep))
        for idx in batches:
            frac = (time.time() - t0) / budget
            if frac >= 1:
                break
            lr = a.lr * min(1.0, (step + 1) / max(1, a.warmup)) * 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            inp, tgt = _collate(train, idx, lm.bos)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = lm(inp.to(device))
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.to(device).reshape(-1),
                                   ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 200 == 0:
                print(json.dumps({"step": step, "epoch": ep, "loss": round(float(loss), 4), "lr": round(lr, 6),
                                  "elapsed_h": round((time.time() - t0) / 3600, 3)}), flush=True)
            if step % 2000 == 0:
                ppl = perplexity(lm, held)
                print(json.dumps({"step": step, "heldout_ppl": round(ppl, 3)}), flush=True)
                if ppl < best:
                    best = ppl
                    save_lm(lm, a.out, tid, {"heldout_ppl": ppl, "step": step})
        else:
            continue
        break
    ppl = perplexity(lm, held)
    if ppl < best:
        save_lm(lm, a.out, tid, {"heldout_ppl": ppl, "step": step})
        best = ppl
    print(f"done: step {step}, best held-out perplexity {best:.3f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
