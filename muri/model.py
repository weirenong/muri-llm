"""muri: a small, fast-training transformer for social media rewriting.

Architecture (all chosen for fast convergence at <100M params on Apple Silicon):
  - RMSNorm pre-norm blocks, RoPE, QK-norm attention, ReLU^2 MLP
  - zero-initialised residual projections (speedrun trick)
  - embedding skip connection into every block (learned per-block scalar gate)
  - optional Engram-style hashed n-gram memory (bigram + trigram lookup tables)
    added to the residual stream at every block, gated by a learned scalar.
  - tied input/output embeddings
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, fields
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn


@dataclass
class MuriConfig:
    vocab_size: int = 8192
    dim: int = 384
    n_layers: int = 10
    n_heads: int = 6
    n_kv_heads: int = 6
    head_dim: int = 64
    mlp_dim: int = 1536
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    use_engram: bool = True
    engram_buckets: int = 65536
    engram_dim: int = 192
    init_std: float = 0.02

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json_file(cls, path: str) -> "MuriConfig":
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def rope(x: mx.array, dims: int, theta: float, offset: int = 0) -> mx.array:
    return mx.fast.rope(
        x, dims, traditional=False, base=theta, scale=1.0, offset=offset
    )


class Attention(nn.Module):
    def __init__(self, cfg: MuriConfig):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim ** -0.5
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.norm_eps)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.norm_eps)
        # zero-init residual projection (speedrun trick)
        self.wo.weight = mx.zeros_like(self.wo.weight)

    def __call__(self, x: mx.array, mask=None, window: int = -1, cache=None, layer_idx: int = 0) -> mx.array:
        B, T, _ = x.shape
        q = self.wq(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # QK-norm before RoPE
        q = self.q_norm(q)
        k = self.k_norm(k)
        if cache is not None:
            prev = cache[layer_idx]
            offset = 0 if prev is None else prev[0].shape[2]
            q = rope(q, self.head_dim, self.cfg.rope_theta, offset=offset)
            k = rope(k, self.head_dim, self.cfg.rope_theta, offset=offset)
            if prev is not None:
                k = mx.concatenate([prev[0], k], axis=2)
                v = mx.concatenate([prev[1], v], axis=2)
            cache[layer_idx] = (k, v)
            if T == 1:
                mask = None
            elif mask is None:
                mask = "causal"
        else:
            q = rope(q, self.head_dim, self.cfg.rope_theta)
            k = rope(k, self.head_dim, self.cfg.rope_theta)

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = mx.repeat(k, rep, axis=1)
            v = mx.repeat(v, rep, axis=1)

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask, window_size=window
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, T, -1)
        return self.wo(out)


class FeedForward(nn.Module):
    def __init__(self, cfg: MuriConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.dim, cfg.mlp_dim, bias=False)
        self.w2 = nn.Linear(cfg.mlp_dim, cfg.dim, bias=False)
        self.w2.weight = mx.zeros_like(self.w2.weight)

    def __call__(self, x: mx.array) -> mx.array:
        h = mx.maximum(self.w1(x), 0.0)
        return self.w2(mx.square(h))


class Block(nn.Module):
    def __init__(self, cfg: MuriConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = FeedForward(cfg)
        # learned scalar to mix the initial embedding back into the residual stream
        self.skip_gate = mx.zeros((1,))

    def __call__(self, x: mx.array, x0: mx.array, mask=None, window: int = -1, cache=None, layer_idx: int = 0) -> mx.array:
        x = x + self.skip_gate * x0
        h = self.norm1(x)
        x = x + self.attn(h, mask=mask, window=window, cache=cache, layer_idx=layer_idx)
        h = self.norm2(x)
        x = x + self.ffn(h)
        return x


class Engram(nn.Module):
    """Hashed bigram + trigram memory tables, injected into the residual stream."""

    def __init__(self, cfg: MuriConfig):
        super().__init__()
        self.buckets = cfg.engram_buckets
        self.bigram = nn.Embedding(cfg.engram_buckets, cfg.engram_dim)
        self.trigram = nn.Embedding(cfg.engram_buckets, cfg.engram_dim)
        self.proj = nn.Linear(2 * cfg.engram_dim, cfg.dim, bias=False)

    def __call__(self, tokens: mx.array, prev1: mx.array | None = None, prev2: mx.array | None = None) -> mx.array:
        B, T = tokens.shape
        if prev1 is None:
            zero = mx.zeros((B, 1), dtype=tokens.dtype)
            prev1 = mx.concatenate([zero, tokens[:, :-1]], axis=1)
            prev2 = mx.concatenate([zero, zero, tokens[:, :-2]], axis=1)

        h2 = (prev1 * 8191 + tokens * 17) % self.buckets
        h3 = (prev2 * 131071 + prev1 * 8191 + tokens * 17) % self.buckets

        e = mx.concatenate([self.bigram(h2), self.trigram(h3)], axis=-1)
        return self.proj(e)


class Muri(nn.Module):
    def __init__(self, cfg: MuriConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = [Block(cfg) for _ in range(cfg.n_layers)]
        self.norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.use_engram:
            self.engram = Engram(cfg)
            self.engram_gates = mx.zeros((cfg.n_layers,))
        self._init_weights()

    def _init_weights(self):
        std = self.cfg.init_std
        self.tok_emb.weight = mx.random.normal(self.tok_emb.weight.shape) * std
        if not self.cfg.tie_embeddings:
            self.lm_head.weight = mx.random.normal(self.lm_head.weight.shape) * std
        if self.cfg.use_engram:
            self.engram.bigram.weight = (
                mx.random.normal(self.engram.bigram.weight.shape) * std
            )
            self.engram.trigram.weight = (
                mx.random.normal(self.engram.trigram.weight.shape) * std
            )
            self.engram.proj.weight = (
                mx.random.normal(self.engram.proj.weight.shape) * std
            )

    def __call__(self, tokens: mx.array, cache=None, history: mx.array | None = None) -> mx.array:
        x0 = self.tok_emb(tokens)
        x = x0
        if self.cfg.use_engram:
            if history is not None and tokens.shape[1] == 1:
                B, L = history.shape
                zero = mx.zeros((B, 1), dtype=history.dtype)
                prev1 = history[:, -2:-1] if L >= 2 else zero
                prev2 = history[:, -3:-2] if L >= 3 else zero
                engram_out = self.engram(tokens, prev1=prev1, prev2=prev2)
            else:
                engram_out = self.engram(tokens)
        else:
            engram_out = None
        T = tokens.shape[1]
        mask = "causal" if not (cache is not None and T == 1) else None
        window = -1

        for i, block in enumerate(self.blocks):
            if engram_out is not None:
                x = x + self.engram_gates[i] * engram_out
            x = block(x, x0, mask=mask, window=window, cache=cache, layer_idx=i)
        x = self.norm(x)
        if self.cfg.tie_embeddings:
            logits = self.tok_emb.as_linear(x)
        else:
            logits = self.lm_head(x)
        return logits


def count_params(model: nn.Module) -> int:
    total = 0
    for _, v in nn.utils.tree_flatten(model.parameters()):
        if hasattr(v, "size"):
            total += v.size
    return total
