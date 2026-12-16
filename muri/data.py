from __future__ import annotations

import numpy as np
import mlx.core as mx


class TokenBin:
    """Memory-mapped packed token stream with random contiguous windows."""

    def __init__(self, path: str, dtype=np.uint16):
        self.data = np.memmap(path, dtype=dtype, mode="r")
        self.n = len(self.data)

    def get_batch(self, batch_size: int, seq_len: int, rng: np.random.Generator) -> mx.array:
        ndata = self.n - seq_len - 2
        if ndata <= 0:
            raise ValueError(f"token bin too small: {self.n} tokens for seq_len {seq_len}")
        starts = rng.integers(0, ndata, size=batch_size)
        out = np.empty((batch_size, seq_len + 1), dtype=np.int32)
        for i, s in enumerate(starts):
            out[i] = self.data[s : s + seq_len + 1]
        return mx.array(out)


class MaskedTokenBin:
    """Packed instruction tokens + per-token loss mask."""

    def __init__(self, tokens_path: str, mask_path: str):
        self.tokens = np.memmap(tokens_path, dtype=np.uint16, mode="r")
        self.mask = np.memmap(mask_path, dtype=np.uint8, mode="r")
        assert len(self.tokens) == len(self.mask), (len(self.tokens), len(self.mask))
        self.n = len(self.tokens)

    def get_batch(self, batch_size: int, seq_len: int, rng: np.random.Generator):
        ndata = self.n - seq_len - 2
        starts = rng.integers(0, ndata, size=batch_size)
        tok = np.empty((batch_size, seq_len + 1), dtype=np.int32)
        msk = np.empty((batch_size, seq_len + 1), dtype=np.float32)
        for i, s in enumerate(starts):
            tok[i] = self.tokens[s : s + seq_len + 1]
            msk[i] = self.mask[s : s + seq_len + 1]
        return mx.array(tok), mx.array(msk)
