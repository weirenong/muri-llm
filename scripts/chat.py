"""Interactive terminal session with muri — paste content, get a social rewrite.

Commands:
  /inst <text>     set the rewriting instruction
  /temp <float>    sampling temperature (0 = greedy)
  /topk <int>      top-k sampling
  /penalty <float> repetition penalty
  /max <int>       max new tokens
  /sample          toggle streaming vs full-output display (always streams)
  /help            show commands
  /quit            exit
"""

from __future__ import annotations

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

BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RESET = "\033[0m"


def load(checkpoint: str):
    ckpt = Path(checkpoint)
    cfg = MuriConfig.from_json_file(str(ckpt / "config.json"))
    model = Muri(cfg)
    for name in ("model_best.safetensors", "model.safetensors", "model_last.safetensors"):
        p = ckpt / name
        if p.exists():
            model.load_weights(str(p))
            break
    tok = Tokenizer.from_file(str(ROOT / "data/processed/tokenizer.json"))
    return model, tok


def generate_stream(
    model: Muri,
    tok: Tokenizer,
    instruction: str,
    source: str,
    max_tokens: int,
    temp: float,
    top_k: int,
    repeat_penalty: float,
    rng: np.random.Generator,
):
    BOS = tok.token_to_id("<|bos|>")
    EOS = tok.token_to_id("<|eos|>")
    SRC = tok.token_to_id("<|src|>")
    TGT = tok.token_to_id("<|tgt|>")

    inst_ids = tok.encode(instruction).ids
    src_ids = tok.encode(source).ids
    max_src = max(16, 2048 - len(inst_ids) - max_tokens - 16)
    src_ids = src_ids[:max_src]
    prompt = [BOS] + inst_ids + [SRC] + src_ids + [TGT]

    ids = list(prompt)
    out_ids: list[int] = []
    cache = [None] * model.cfg.n_layers
    all_ids = mx.array([prompt], dtype=mx.int32)
    logits = model(all_ids, cache=cache)
    last = logits[0, -1, :]

    printed = ""
    for _ in range(max_tokens):
        last_np = np.array(last.astype(mx.float32))
        logits_np = last_np.astype(np.float64).copy()
        if repeat_penalty != 1.0:
            for t in set(ids):
                if logits_np[t] > 0:
                    logits_np[t] /= repeat_penalty
                else:
                    logits_np[t] *= repeat_penalty
        if temp <= 0:
            nxt = int(np.argmax(logits_np))
        else:
            logits_np /= temp
            if 0 < top_k < len(logits_np):
                idx = np.argpartition(-logits_np, top_k)[:top_k]
                mask = np.full_like(logits_np, -np.inf)
                mask[idx] = logits_np[idx]
                logits_np = mask
            logits_np -= logits_np.max()
            probs = np.exp(logits_np)
            probs /= probs.sum()
            nxt = int(rng.choice(len(logits_np), p=probs))
        if nxt == EOS:
            break
        ids.append(nxt)
        out_ids.append(nxt)
        # stream decoded delta
        full = tok.decode(out_ids)
        if full.startswith(printed):
            delta = full[len(printed):]
            if delta:
                print(delta, end="", flush=True)
            printed = full
        all_ids = mx.concatenate([all_ids, mx.array([[nxt]], dtype=mx.int32)], axis=1)
        logits = model(mx.array([[nxt]], dtype=mx.int32), cache=cache, history=all_ids)
        last = logits[0, -1, :]
    print()
    return printed


def main():
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "checkpoints/muri-sft")
    print(f"{DIM}loading muri from {checkpoint}...{RESET}", flush=True)
    model, tok = load(checkpoint)
    print(f"{BOLD}{CYAN}🐟 muri v1{RESET} — 46.2M params · 2048 ctx · social-media rewriter")
    print(f"{DIM}Paste content below, then press Enter on a blank line to rewrite.")
    print(f"Type /help for commands, /quit to exit.{RESET}\n")

    instruction = DEFAULT_INSTRUCTION
    temp = 0.6
    top_k = 40
    max_tokens = 160
    repeat_penalty = 1.2
    rng = np.random.default_rng()

    while True:
        try:
            lines: list[str] = []
            while True:
                prompt = f"{GREEN}you>{RESET} " if not lines else f"{DIM}...>{RESET} "
                line = input(prompt)
                if not lines and line.startswith("/"):
                    break
                if line.strip() == "":
                    if lines:
                        break
                    continue
                lines.append(line)
            if lines and lines[0].startswith("/"):
                cmd = lines[0]
            else:
                cmd = None
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        if cmd is not None:
            parts = cmd.strip().split(" ", 1)
            name = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if name in ("/quit", "/exit", "/q"):
                print("bye")
                break
            elif name in ("/help", "/h"):
                print(DIM + __doc__ + RESET)
            elif name == "/inst":
                if arg:
                    instruction = arg
                print(f"{DIM}instruction: {instruction}{RESET}")
            elif name == "/temp":
                temp = float(arg)
                print(f"{DIM}temp = {temp}{RESET}")
            elif name == "/topk":
                top_k = int(arg)
                print(f"{DIM}top_k = {top_k}{RESET}")
            elif name == "/penalty":
                repeat_penalty = float(arg)
                print(f"{DIM}repeat_penalty = {repeat_penalty}{RESET}")
            elif name == "/max":
                max_tokens = int(arg)
                print(f"{DIM}max_tokens = {max_tokens}{RESET}")
            elif name == "/params":
                print(DIM + f"temp={temp} top_k={top_k} max={max_tokens} penalty={repeat_penalty}\ninstruction={instruction}" + RESET)
            else:
                print(f"{YELLOW}unknown command {name} — try /help{RESET}")
            continue

        source = "\n".join(lines).strip()
        if not source:
            continue
        print(f"{CYAN}muri>{RESET} ", end="", flush=True)
        try:
            generate_stream(
                model, tok, instruction, source,
                max_tokens=max_tokens, temp=temp, top_k=top_k,
                repeat_penalty=repeat_penalty, rng=rng,
            )
        except Exception as e:
            print(f"\n{YELLOW}error: {e}{RESET}")
        print()


if __name__ == "__main__":
    main()
