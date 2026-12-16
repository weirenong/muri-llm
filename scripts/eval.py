"""Evaluate a muri checkpoint on the held-out validation bins."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from muri.data import MaskedTokenBin, TokenBin  # noqa: E402
from muri.model import Muri, MuriConfig, count_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints/muri-sft"))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data-dir", default=str(ROOT / "data/processed"))
    ap.add_argument("--arch", choices=["pretrain", "sft"], default="sft")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    cfg = MuriConfig.from_json_file(str(ckpt / "config.json"))
    model = Muri(cfg)
    wpath = Path(args.weights) if args.weights else None
    if wpath is None:
        for name in ("model_best.safetensors", "model.safetensors", "model_last.safetensors"):
            if (ckpt / name).exists():
                wpath = ckpt / name
                break
    model.load_weights(str(wpath))
    print(f"muri {count_params(model)/1e6:.2f}M params | weights {wpath}")

    data_dir = Path(args.data_dir)
    rng = np.random.default_rng(42)
    losses = []
    toks_correct = total = 0
    for i in range(args.batches):
        if args.arch == "pretrain":
            ds = TokenBin(str(data_dir / "val_lm.bin"))
            tokens = ds.get_batch(args.batch_size, args.seq_len, rng)
            x, y = tokens[:, :-1], tokens[:, 1:]
            logits = model(x)
            ce = nn.losses.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            mx.eval(ce)
            losses.append(float(ce.item()))
            toks_correct += int((logits.argmax(-1) == y).sum().item())
            total += y.size
        else:
            ds = MaskedTokenBin(str(data_dir / "val_sft.bin"), str(data_dir / "val_sft_mask.bin"))
            tokens, mask = ds.get_batch(args.batch_size, args.seq_len, rng)
            x, y, m = tokens[:, :-1], tokens[:, 1:], mask[:, 1:]
            logits = model(x)
            ce_all = nn.losses.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
            ).reshape(y.shape)
            mx.eval(ce_all)
            denom = float(m.sum().item())
            losses.append(float((ce_all * m).sum().item() / max(denom, 1.0)))
            preds = logits.argmax(-1)
            toks_correct += int(((preds == y) * (m > 0.5)).sum().item())
            total += int(denom)
    loss = float(np.mean(losses))
    print(f"val loss {loss:.4f} | ppl {np.exp(loss):.2f} | token acc {toks_correct/max(total,1):.3f}")


if __name__ == "__main__":
    main()
