"""Encoder-decoder Transformer for speech recognition (Whisper-style architecture).

* Encoder: two 1-D convolutions over the log-Mel spectrogram (the second with
  stride 2, so 50 frames/s), fixed sinusoidal positions, pre-LayerNorm
  Transformer blocks.
* Decoder: token embeddings + learned positions, pre-LN blocks with causal
  self-attention and cross-attention, output projection tied to the embedding.

Unlike the reference Whisper models this implementation supports *variable
length* audio inside a batch via an encoder padding mask, which makes CPU/GPU
training on short utterances far cheaper than padding everything to 30 s.
Incremental decoding uses an explicit key/value cache.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class ModelDimensions:
    n_mels: int = 80
    n_audio_ctx: int = 1500
    n_audio_state: int = 256
    n_audio_head: int = 4
    n_audio_layer: int = 4
    n_vocab: int = 2700
    n_text_ctx: int = 448
    n_text_state: int = 256
    n_text_head: int = 4
    n_text_layer: int = 4
    dropout: float = 0.0
    # Conformer-style depthwise-conv module in every encoder block (0 = plain Transformer, as Whisper)
    conv_kernel: int = 15
    # CTC head on the encoder over the text vocabulary (+1 blank); 0 disables it
    n_ctc_vocab: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# Architecture presets. The vocabulary sizes are filled in from the tokenizer.
#
# Compass presets are "deep encoder, shallow decoder" Conformer-Transformers with an
# English-sized vocabulary. Compared to the Whisper model of similar quality class,
# most of the parameters sit in the encoder (run once per 30 s window) and the
# autoregressive decoder (run once per token) is 2-4 layers, so decoding is several
# times cheaper. Sizes with the default 1024-piece vocabulary (total / encoder / decoder):
#   nano   9.4M / 6.2M / 2.9M    (Whisper tiny.en:   39M)
#   tiny  27.0M / 18.3M / 8.3M   (Whisper base.en:   74M)
#   base  67.2M / 48.3M / 18.4M  (Whisper small.en: 244M)
#   small  185M / 144M / 40M     (Whisper medium.en: 769M)
# Whisper spends a large share of its parameters on a 51,864-token embedding; an
# English-only 1k-piece vocabulary needs a small fraction of that.
PRESETS: Dict[str, dict] = {
    "nano": dict(n_audio_state=256, n_audio_head=4, n_audio_layer=6, n_text_state=256, n_text_head=4, n_text_layer=2),
    "tiny": dict(n_audio_state=384, n_audio_head=6, n_audio_layer=8, n_text_state=384, n_text_head=6, n_text_layer=3),
    "base": dict(n_audio_state=512, n_audio_head=8, n_audio_layer=12, n_text_state=512, n_text_head=8, n_text_layer=4),
    "small": dict(n_audio_state=768, n_audio_head=12, n_audio_layer=16, n_text_state=768, n_text_head=12, n_text_layer=4),
    # plain-Transformer equivalents of the original Whisper shapes, for comparison
    "whisper-tiny-shape": dict(n_audio_state=384, n_audio_head=6, n_audio_layer=4, n_text_state=384, n_text_head=6, n_text_layer=4, conv_kernel=0),
    "whisper-base-shape": dict(n_audio_state=512, n_audio_head=8, n_audio_layer=6, n_text_state=512, n_text_head=8, n_text_layer=6, conv_kernel=0),
}


class LayerNorm(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).type(x.dtype)


class Linear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.weight.to(x.dtype), bias)


class Conv1d(nn.Conv1d):
    def _conv_forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor]) -> Tensor:
        return super()._conv_forward(x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype))


def sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> Tensor:
    """Fixed sinusoidal position embeddings, shape ``(length, channels)``."""
    assert channels % 2 == 0
    log_inc = math.log(max_timescale) / (channels // 2 - 1)
    inv = torch.exp(-log_inc * torch.arange(channels // 2))
    scaled = torch.arange(length)[:, None] * inv[None, :]
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)


KVCache = Dict[str, Tensor]


class MultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        assert n_state % n_head == 0
        self.n_head = n_head
        self.query = Linear(n_state, n_state)
        self.key = Linear(n_state, n_state, bias=False)
        self.value = Linear(n_state, n_state)
        self.out = Linear(n_state, n_state)
        self.dropout = dropout

    def _split(self, x: Tensor) -> Tensor:
        b, t, c = x.shape
        return x.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        cache: Optional[KVCache] = None,
        cache_prefix: str = "",
    ) -> Tensor:
        """``mask`` is boolean, broadcastable to ``(B, H, T_q, T_k)``; True = may attend."""
        q = self._split(self.query(x))
        if xa is not None:  # cross-attention: keys/values from the encoder, computed once
            if cache is not None and cache_prefix + "k" in cache:
                k, v = cache[cache_prefix + "k"], cache[cache_prefix + "v"]
            else:
                k, v = self._split(self.key(xa)), self._split(self.value(xa))
                if cache is not None:
                    cache[cache_prefix + "k"], cache[cache_prefix + "v"] = k, v
        else:
            k, v = self._split(self.key(x)), self._split(self.value(x))
            if cache is not None:
                if cache_prefix + "k" in cache:
                    k = torch.cat([cache[cache_prefix + "k"], k], dim=2)
                    v = torch.cat([cache[cache_prefix + "v"], v], dim=2)
                cache[cache_prefix + "k"], cache[cache_prefix + "v"] = k, v
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        b, h, t, d = out.shape
        return self.out(out.transpose(1, 2).reshape(b, t, h * d))


class ConvModule(nn.Module):
    """Conformer convolution module (LayerNorm instead of BatchNorm so padding is harmless)."""

    def __init__(self, n_state: int, kernel_size: int, dropout: float = 0.0):
        super().__init__()
        self.ln = LayerNorm(n_state)
        self.pointwise1 = Conv1d(n_state, 2 * n_state, kernel_size=1)
        self.depthwise = Conv1d(n_state, n_state, kernel_size, padding=kernel_size // 2, groups=n_state)
        self.norm = LayerNorm(n_state)
        self.pointwise2 = Conv1d(n_state, n_state, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, pad_mask: Optional[Tensor] = None) -> Tensor:
        y = self.ln(x).transpose(1, 2)  # (B, C, T)
        y = F.glu(self.pointwise1(y), dim=1)
        if pad_mask is not None:
            y = y * pad_mask[:, None, :].to(y.dtype)
        y = self.depthwise(y)
        y = F.silu(self.norm(y.transpose(1, 2))).transpose(1, 2)
        y = self.pointwise2(y).transpose(1, 2)
        return self.drop(y)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, cross_attention: bool = False, dropout: float = 0.0,
                 conv_kernel: int = 0):
        super().__init__()
        self.attn = MultiHeadAttention(n_state, n_head, dropout)
        self.conv = ConvModule(n_state, conv_kernel, dropout) if conv_kernel > 0 else None
        self.attn_ln = LayerNorm(n_state)
        self.cross_attn = MultiHeadAttention(n_state, n_head, dropout) if cross_attention else None
        self.cross_attn_ln = LayerNorm(n_state) if cross_attention else None
        n_mlp = n_state * 4
        self.mlp = nn.Sequential(Linear(n_state, n_mlp), nn.GELU(), Linear(n_mlp, n_state))
        self.mlp_ln = LayerNorm(n_state)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        xa: Optional[Tensor] = None,
        self_mask: Optional[Tensor] = None,
        cross_mask: Optional[Tensor] = None,
        cache: Optional[KVCache] = None,
        layer: int = 0,
        pad_mask: Optional[Tensor] = None,
    ) -> Tensor:
        x = x + self.drop(self.attn(self.attn_ln(x), mask=self_mask, cache=cache, cache_prefix=f"{layer}.self."))
        if self.conv is not None:
            x = x + self.conv(x, pad_mask)
        if self.cross_attn is not None:
            x = x + self.drop(
                self.cross_attn(self.cross_attn_ln(x), xa, mask=cross_mask, cache=cache, cache_prefix=f"{layer}.cross.")
            )
        x = x + self.drop(self.mlp(self.mlp_ln(x)))
        return x


class AudioEncoder(nn.Module):
    def __init__(self, n_mels: int, n_ctx: int, n_state: int, n_head: int, n_layer: int, dropout: float = 0.0,
                 conv_kernel: int = 0):
        super().__init__()
        self.conv1 = Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state), persistent=False)
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head, dropout=dropout, conv_kernel=conv_kernel) for _ in range(n_layer)]
        )
        self.ln_post = LayerNorm(n_state)
        self.n_ctx = n_ctx

    @staticmethod
    def output_lengths(mel_lengths: Tensor) -> Tensor:
        """Encoder frames produced for the given Mel frame counts (stride-2 conv)."""
        return (mel_lengths - 1) // 2 + 1

    def forward(self, mel: Tensor, mel_lengths: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        """mel: ``(B, n_mels, T)``. Returns ``(features (B, T', C), padding mask (B, T') or None)``.

        The mask is True for real frames. It is ``None`` when no lengths are given
        (every frame is valid).
        """
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)
        t = x.shape[1]
        if t > self.n_ctx:
            raise ValueError(f"audio too long: {t} encoder frames > n_audio_ctx={self.n_ctx}")
        x = (x + self.positional_embedding[:t]).to(x.dtype)

        mask = None
        attn_mask = None
        if mel_lengths is not None:
            lengths = self.output_lengths(mel_lengths)
            if lengths.device.type == "cpu":  # decide on the host: no GPU synchronisation
                padded = bool((lengths < t).any())
                lengths = lengths.to(x.device, non_blocking=True)
            else:
                padded = None
            mask = torch.arange(t, device=x.device)[None, :] < lengths[:, None]
            if padded if padded is not None else not bool(mask.all()):
                attn_mask = mask[:, None, None, :]
                x = x * mask[..., None].to(x.dtype)
            else:
                mask = None
        for block in self.blocks:
            x = block(x, self_mask=attn_mask, pad_mask=mask)
        return self.ln_post(x), mask


class TextDecoder(nn.Module):
    def __init__(self, n_vocab: int, n_ctx: int, n_state: int, n_head: int, n_layer: int, dropout: float = 0.0):
        super().__init__()
        self.token_embedding = nn.Embedding(n_vocab, n_state)
        self.positional_embedding = nn.Parameter(torch.empty(n_ctx, n_state))
        nn.init.normal_(self.positional_embedding, std=0.01)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head, cross_attention=True, dropout=dropout) for _ in range(n_layer)]
        )
        self.ln = LayerNorm(n_state)
        self.drop = nn.Dropout(dropout)
        self.n_ctx = n_ctx

    def forward(
        self,
        tokens: Tensor,
        xa: Tensor,
        xa_mask: Optional[Tensor] = None,
        cache: Optional[KVCache] = None,
        token_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """tokens ``(B, T)``; xa ``(B, T_a, C)``; xa_mask ``(B, T_a)`` True = valid frame.

        ``token_padding_mask`` (``(B, T)``, True = real token) is only needed for
        left-padded prompts in batched inference; right padding needs no mask
        because of causality.
        """
        offset = 0
        if cache is not None and "0.self.k" in cache:
            offset = cache["0.self.k"].shape[2]
        t = tokens.shape[-1]
        if offset + t > self.n_ctx:
            raise ValueError(f"text too long: {offset + t} tokens > n_text_ctx={self.n_ctx}")
        x = self.token_embedding(tokens) + self.positional_embedding[offset : offset + t]
        x = self.drop(x).to(xa.dtype)

        self_mask = None
        if t > 1 or token_padding_mask is not None:
            q_idx = torch.arange(t, device=tokens.device)[:, None] + offset
            k_idx = torch.arange(offset + t, device=tokens.device)[None, :]
            self_mask = (k_idx <= q_idx)[None, None]  # (1,1,T,offset+T)
            if token_padding_mask is not None:
                self_mask = self_mask & token_padding_mask[:, None, None, : offset + t]
                # A fully padded query row would attend to nothing (NaN): let it see itself.
                eye = (k_idx == q_idx)[None, None]
                self_mask = self_mask | eye
        cross_mask = None if xa_mask is None else xa_mask[:, None, None, :]

        for i, block in enumerate(self.blocks):
            x = block(x, xa, self_mask=self_mask, cross_mask=cross_mask, cache=cache, layer=i)
        x = self.ln(x)
        return (x @ self.token_embedding.weight.to(x.dtype).T).float()


class CompassSTT(nn.Module):
    """The full speech-to-text model."""

    def __init__(self, dims: ModelDimensions):
        super().__init__()
        self.dims = dims
        self.encoder = AudioEncoder(
            dims.n_mels, dims.n_audio_ctx, dims.n_audio_state, dims.n_audio_head, dims.n_audio_layer, dims.dropout,
            dims.conv_kernel,
        )
        self.decoder = TextDecoder(
            dims.n_vocab, dims.n_text_ctx, dims.n_text_state, dims.n_text_head, dims.n_text_layer, dims.dropout
        )
        if dims.n_audio_state != dims.n_text_state:
            self.bridge = Linear(dims.n_audio_state, dims.n_text_state)
        else:
            self.bridge = None
        self.ctc_head = Linear(dims.n_audio_state, dims.n_ctc_vocab) if dims.n_ctc_vocab > 0 else None

    # -- core ---------------------------------------------------------------
    def embed_audio(
        self, mel: Tensor, mel_lengths: Optional[Tensor] = None, return_ctc: bool = False
    ):
        """Encode audio. Returns ``(features, mask)`` or ``(features, mask, ctc_logits)``."""
        enc, mask = self.encoder(mel, mel_lengths)
        xa = self.bridge(enc) if self.bridge is not None else enc
        if return_ctc:
            ctc = self.ctc_head(enc).float() if self.ctc_head is not None else None
            return xa, mask, ctc
        return xa, mask

    def logits(self, tokens: Tensor, audio_features: Tensor, audio_mask: Optional[Tensor] = None,
               cache: Optional[KVCache] = None) -> Tensor:
        return self.decoder(tokens, audio_features, audio_mask, cache=cache)

    def forward(self, mel: Tensor, tokens: Tensor, mel_lengths: Optional[Tensor] = None) -> Tensor:
        xa, mask = self.embed_audio(mel, mel_lengths)
        return self.decoder(tokens, xa, mask)

    # -- helpers ------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def is_multilingual(self) -> bool:
        return getattr(self, "tokenizer", None) is not None and len(self.tokenizer.languages) > 1

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def reorder_cache(cache: KVCache, index: Tensor) -> KVCache:
        """Select batch rows of the self-attention cache (beam search).

        Cross-attention entries are identical within a beam group and beams never
        move between groups, so they need no reordering.
        """
        for key in list(cache.keys()):
            if ".self." in key:
                cache[key] = cache[key].index_select(0, index)
        return cache

    # decoding entry points are attached in compass_stt/__init__.py
