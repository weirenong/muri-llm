"""Generate a social-media rewrite from a muri checkpoint.

Usage:
  python scripts/generate.py --checkpoint checkpoints/muri-sft \
      --source "Long article text..." --max-tokens 200 --temp 0.8 --top-k 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from muri.model import Muri, MuriConfig  # noqa: E402

DEFAULT_INSTRUCTION = (
    "Rewrite the text below into a scroll-stopping social media post. "
    "Lead with a strong hook and write punchy, interesting prose."
)


def pick_weights(ckpt: Path, weights: str | None) -> Path:
    if weights:
        return Path(weights)
    for name in ("model_best.safetensors", "model.safetensors", "model_last.safetensors"):
        p = ckpt / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no weights found in {ckpt}")


def sample_next(logits: np.ndarray, temp: float, top_k: int, rng: np.random.Generator, seen=None, repeat_penalty=1.0):
    logits = logits.astype(np.float64).copy()
    if seen and repeat_penalty != 1.0:
        for t in set(seen):
            if logits[t] > 0:
                logits[t] /= repeat_penalty
            else:
                logits[t] *= repeat_penalty
    if temp <= 0:
        return int(np.argmax(logits))
    logits = logits / temp
    if top_k > 0 and top_k < len(logits):
        idx = np.argpartition(-logits, top_k)[:top_k]
        mask = np.full_like(logits, -np.inf)
        mask[idx] = logits[idx]
        logits = mask
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    return int(rng.choice(len(logits), p=probs))


def generate(
    model: Muri,
    tok: Tokenizer,
    instruction: str,
    source: str,
    max_tokens: int = 220,
    temp: float = 0.8,
    top_k: int = 50,
    repeat_penalty: float = 1.15,
    seed: int = 0,
):
    BOS = tok.token_to_id("<|bos|>")
    EOS = tok.token_to_id("<|eos|>")
    SRC = tok.token_to_id("<|src|>")
    TGT = tok.token_to_id("<|tgt|>")

    inst_ids = tok.encode(instruction).ids
    src_ids = tok.encode(source).ids
    max_src = max(64, 2048 - len(inst_ids) - max_tokens - 16)
    src_ids = src_ids[:max_src]
    prompt = [BOS] + inst_ids + [SRC] + src_ids + [TGT]

    rng = np.random.default_rng(seed)
    ids = list(prompt)
    cache = [None] * model.cfg.n_layers
    all_ids = mx.array([prompt], dtype=mx.int32)
    logits = model(all_ids, cache=cache)
    last = logits[0, -1, :]
    for _ in range(max_tokens):
        last_np = np.array(last.astype(mx.float32))
        nxt = sample_next(last_np, temp, top_k, rng, seen=ids, repeat_penalty=repeat_penalty)
        if nxt == EOS:
            break
        ids.append(nxt)
        all_ids = mx.concatenate([all_ids, mx.array([[nxt]], dtype=mx.int32)], axis=1)
        logits = model(mx.array([[nxt]], dtype=mx.int32), cache=cache, history=all_ids)
        last = logits[0, -1, :]
    out_ids = ids[len(prompt):]
    return tok.decode(out_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints/muri-sft"))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--tokenizer", default=str(ROOT / "data/processed/tokenizer.json"))
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--source", default=None)
    ap.add_argument("--source-file", default=None)
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--repeat-penalty", type=float, default=1.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    cfg = MuriConfig.from_json_file(str(ckpt / "config.json"))
    model = Muri(cfg)
    wpath = pick_weights(ckpt, args.weights)
    model.load_weights(str(wpath))
    print(f"loaded {wpath}", file=sys.stderr)

    tok = Tokenizer.from_file(args.tokenizer)
    source = args.source
    if args.source_file:
        source = Path(args.source_file).read_text()
    if not source:
        source = (
            "Sleep researchers say most people need 7 to 9 hours of sleep, but a new survey "
            "of 2,000 adults found that people who kept a consistent bedtime slept better than "
            "those who slept the same number of hours at varying times. The effect was largest "
            "for people who varied their bedtime by more than an hour."
        )

    for i in range(args.n):
        out = generate(
            model, tok, args.instruction, source,
            max_tokens=args.max_tokens, temp=args.temp, top_k=args.top_k,
            repeat_penalty=args.repeat_penalty, seed=args.seed + i,
        )
        print(f"--- sample {i} ---")
        print(out)


if __name__ == "__main__":
    main()
