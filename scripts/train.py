"""Train muri (pretraining and SFT) with MLX.

Examples:
  # pretrain
  python scripts/train.py --arch pretrain --out-dir checkpoints/muri-pre \
      --steps 6000 --batch-size 8 --seq-len 2048 --muon-lr 0.02 --adam-lr 0.004

  # sft from a pretrained checkpoint
  python scripts/train.py --arch sft --load checkpoints/muri-pre/model.safetensors \
      --config checkpoints/muri-pre/config.json --out-dir checkpoints/muri-sft \
      --steps 1500 --muon-lr 0.005 --adam-lr 0.001 --seq-len 2048
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from muri.data import MaskedTokenBin, TokenBin  # noqa: E402
from muri.model import Muri, MuriConfig, count_params  # noqa: E402


def lr_at(step: int, total: int, warmup: int, peak: float, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    t = min(max((step - warmup) / max(1, total - warmup), 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * t))
    return peak * (min_ratio + (1.0 - min_ratio) * cos)


def make_loss(masked: bool):
    def loss_fn(model: Muri, tokens: mx.array, mask: mx.array | None):
        x = tokens[:, :-1]
        y = tokens[:, 1:]
        logits = model(x)
        V = logits.shape[-1]
        ce = nn.losses.cross_entropy(
            logits.reshape(-1, V), y.reshape(-1), reduction="none"
        )
        if masked:
            m = mask[:, 1:].reshape(-1)
            denom = mx.maximum(m.sum(), 1.0)
            return (ce * m).sum() / denom
        return ce.mean()
    return loss_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["pretrain", "sft"], default="pretrain")
    ap.add_argument("--data-dir", default=str(ROOT / "data/processed"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/muri"))
    ap.add_argument("--config", default=None, help="existing MuriConfig json to reuse")
    ap.add_argument("--load", default=None, help="weights file to initialize from")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=0.004)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--time-budget", type=float, default=0.0, help="seconds, 0=off")
    # architecture flags (used when --config not given)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--kv-heads", type=int, default=6)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--mlp-dim", type=int, default=1536)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--engram-buckets", type=int, default=65536)
    ap.add_argument("--engram-dim", type=int, default=192)
    ap.add_argument("--no-engram", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.config and Path(args.config).exists():
        cfg = MuriConfig.from_json_file(args.config)
        print("loaded config from", args.config)
    else:
        cfg = MuriConfig(
            vocab_size=args.vocab_size,
            dim=args.dim,
            n_layers=args.layers,
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            mlp_dim=args.mlp_dim,
            use_engram=not args.no_engram,
            engram_buckets=args.engram_buckets,
            engram_dim=args.engram_dim,
        )
    (out_dir / "config.json").write_text(cfg.to_json())

    mx.random.seed(args.seed)
    model = Muri(cfg)
    n_params = count_params(model)
    print(f"muri params: {n_params/1e6:.2f}M (engram={'on' if cfg.use_engram else 'off'})")
    if args.load:
        model.load_weights(args.load)
        print("loaded weights from", args.load)

    # ---- data ----
    data_dir = Path(args.data_dir)
    if args.arch == "pretrain":
        train_ds = TokenBin(str(data_dir / "lm.bin"))
        val_ds = TokenBin(str(data_dir / "val_lm.bin"))
        masked = False
    else:
        train_ds = MaskedTokenBin(
            str(data_dir / "sft.bin"), str(data_dir / "sft_mask.bin")
        )
        val_ds = MaskedTokenBin(
            str(data_dir / "val_sft.bin"), str(data_dir / "val_sft_mask.bin")
        )
        masked = True
    print(f"train tokens: {train_ds.n:,}  val tokens: {val_ds.n:,}")

    loss_fn = make_loss(masked)
    # ---- optimizers: Muon on hidden 2D matrices, AdamW on everything else ----
    def is_muon(path: str, g: mx.array) -> bool:
        if g.ndim != 2:
            return False
        if any(k in path for k in ("tok_emb", "lm_head", "engram")):
            return False
        return True

    muon = optim.Muon(learning_rate=args.muon_lr, momentum=0.95, weight_decay=args.weight_decay)
    adam = optim.AdamW(learning_rate=args.adam_lr, weight_decay=args.weight_decay)
    optimizer = optim.MultiOptimizer([muon, adam], [is_muon])

    state = [model.state, optimizer.state]
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    best_val = float("inf")
    log_path = out_dir / "train.log"

    def evaluate():
        vals = []
        erng = np.random.default_rng(1234)
        for _ in range(args.eval_batches):
            b = val_ds.get_batch(args.batch_size, args.seq_len, erng)
            if masked:
                loss = loss_fn(model, b[0], b[1])
            else:
                loss = loss_fn(model, b, None)
            mx.eval(loss)
            vals.append(float(loss.item()))
        return float(np.mean(vals))

    for step in range(args.steps):
        # lr schedule
        lr_m = lr_at(step, args.steps, args.warmup, args.muon_lr, args.min_lr_ratio)
        lr_a = lr_at(step, args.steps, args.warmup, args.adam_lr, args.min_lr_ratio)
        muon.learning_rate = lr_m
        adam.learning_rate = lr_a

        loss_and_grad = nn.value_and_grad(
            model, lambda m, x, mk: loss_fn(m, x, mk)
        )
        total_loss = 0.0
        accum = args.grad_accum
        accum_grads = None
        for _ in range(accum):
            b = train_ds.get_batch(args.batch_size, args.seq_len, rng)
            if masked:
                tokens, msk = b
                loss, grads = loss_and_grad(model, tokens, msk)
            else:
                loss, grads = loss_and_grad(model, b, None)
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, c: a + c, accum_grads, grads)
            total_loss += float(loss.item()) / accum
            mx.eval(loss, grads)
        # clip
        if args.grad_clip > 0:
            sq = [(g.astype(mx.float32) ** 2).sum() for _, g in tree_flatten(accum_grads)]
            norm = mx.sqrt(sum(sq))
            coef = mx.minimum(1.0, args.grad_clip / (norm + 1e-6))
            accum_grads = tree_map(lambda g: g * coef, accum_grads)
        accum_grads = tree_map(lambda g: g / accum, accum_grads)
        model.update(optimizer.apply_gradients(accum_grads, model))
        mx.eval(state)

        if step % args.log_every == 0 or step == args.steps - 1:
            dt = time.time() - t0
            tok_s = (step + 1) * args.batch_size * args.grad_accum * args.seq_len / max(dt, 1e-6)
            print(
                f"step {step:5d}/{args.steps} loss {total_loss:.4f} lr_m {lr_m:.4g} "
                f"lr_a {lr_a:.4g} tok/s {tok_s:.0f} elapsed {dt/60:.1f}m",
                flush=True,
            )
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "loss": total_loss, "tokens_per_s": tok_s, "elapsed_s": dt}) + "\n")

        if args.eval_every and (step + 1) % args.eval_every == 0:
            val = evaluate()
            print(f"  [eval] step {step+1} val_loss {val:.4f}", flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step + 1, "val_loss": val}) + "\n")
            if val < best_val:
                best_val = val
                model.save_weights(str(out_dir / "model_best.safetensors"))
                (out_dir / "meta_best.json").write_text(json.dumps({"step": step + 1, "val_loss": val}))

        if args.save_every and (step + 1) % args.save_every == 0:
            model.save_weights(str(out_dir / "model.safetensors"))
            (out_dir / "meta.json").write_text(json.dumps({"step": step + 1, "loss": total_loss}))
            print(f"  [saved] step {step+1} -> {out_dir}", flush=True)

        if args.time_budget and (time.time() - t0) > args.time_budget:
            print("time budget reached at step", step + 1)
            break

    model.save_weights(str(out_dir / "model_last.safetensors"))
    (out_dir / "meta.json").write_text(json.dumps({"step": args.steps, "loss": total_loss}))
    print("done in", f"{time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
