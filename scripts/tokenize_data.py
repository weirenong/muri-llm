"""Tokenize prepared data into packed binary files for muri.

Outputs (data/processed/):
  lm.bin          pretraining mixture: tweets + formatted instruction docs (full loss)
  val_lm.bin      held-out slice of the same mixture
  sft.bin         packed instruction examples (BOS inst SRC source TGT target EOS)
  sft_mask.bin    per-token loss mask for sft.bin (1 = learn, 0 = context)
  val_sft.bin / val_sft_mask.bin
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

MAX_LEN = 2048
MAX_SRC_TOKENS = 1600
MAX_TGT_TOKENS = 400


def encode_doc(tok, rec):
    """Return (ids, mask) for an instruction record. mask=1 on target + eos."""
    BOS = tok.token_to_id("<|bos|>")
    EOS = tok.token_to_id("<|eos|>")
    SRC = tok.token_to_id("<|src|>")
    TGT = tok.token_to_id("<|tgt|>")

    inst_ids = tok.encode(rec["instruction"]).ids
    src_ids = tok.encode(rec["source"]).ids
    tgt_ids = tok.encode(rec["target"]).ids[:MAX_TGT_TOKENS]

    budget = MAX_LEN - (1 + len(inst_ids) + 1 + 1 + len(tgt_ids) + 1)
    if budget < 32:
        # instruction is huge: clip it
        inst_ids = inst_ids[: max(16, MAX_LEN - 1 - 1 - 1 - len(tgt_ids) - 1 - 64)]
        budget = MAX_LEN - (1 + len(inst_ids) + 1 + 1 + len(tgt_ids) + 1)
    src_ids = src_ids[: min(MAX_SRC_TOKENS, max(budget, 8))]

    ids = [BOS] + inst_ids + [SRC] + src_ids + [TGT] + tgt_ids + [EOS]
    mask = [0] * (1 + len(inst_ids) + 1 + len(src_ids) + 1) + [1] * (len(tgt_ids) + 1)
    assert len(ids) == len(mask) <= MAX_LEN, (len(ids), len(mask))
    return ids, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=str(PROC / "tokenizer.json"))
    ap.add_argument("--max-tweets", type=int, default=400_000)
    ap.add_argument("--max-sft", type=int, default=450_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    rng = random.Random(args.seed)

    # ---- load tweets ----
    tweets = []
    with open(PROC / "style.txt") as f:
        for line in f:
            line = line.strip()
            if line:
                tweets.append(line)
    rng.shuffle(tweets)
    if len(tweets) > args.max_tweets:
        tweets = tweets[: args.max_tweets]

    # ---- load instructions ----
    records = []
    with open(PROC / "instruct.jsonl") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    rng.shuffle(records)
    if len(records) > args.max_sft:
        records = records[: args.max_sft]

    EOS = tok.token_to_id("<|eos|>")

    # ---------- LM mixture: build interleaved doc list ----------
    # Each entry: ("tweet", text) or ("instr", record)
    docs = [("tweet", t) for t in tweets] + [("instr", r) for r in records]
    rng.shuffle(docs)

    lm_ids = []
    val_lm_ids = []
    sft_ids = []
    sft_mask = []
    val_sft_ids = []
    val_sft_mask = []

    n_tweet = n_instr = n_val = 0
    for i, (kind, obj) in enumerate(docs):
        is_val = (i % 97 == 0)
        if kind == "tweet":
            ids = tok.encode(obj).ids[:MAX_LEN] + [EOS]
            if is_val:
                val_lm_ids.extend(ids)
                n_val += 1
            else:
                lm_ids.extend(ids)
                n_tweet += 1
        else:
            ids, mask = encode_doc(tok, obj)
            lm_ids.extend(ids)
            n_instr += 1
            if is_val:
                val_sft_ids.extend(ids)
                val_sft_mask.extend(mask)
            else:
                sft_ids.extend(ids)
                sft_mask.extend(mask)

    # cap val sizes
    val_lm_ids = val_lm_ids[: 2_000_000]
    val_sft_ids = val_sft_ids[: 2_000_000]
    val_sft_mask = val_sft_mask[: len(val_sft_ids)]

    def write_bin(name, arr, dtype):
        p = PROC / name
        np.asarray(arr, dtype=dtype).tofile(p)
        print(f"wrote {name}: {len(arr):,} tokens")
        return p

    write_bin("lm.bin", lm_ids, np.uint16)
    write_bin("val_lm.bin", val_lm_ids, np.uint16)
    write_bin("sft.bin", sft_ids, np.uint16)
    write_bin("sft_mask.bin", sft_mask, np.uint8)
    write_bin("val_sft.bin", val_sft_ids, np.uint16)
    write_bin("val_sft_mask.bin", val_sft_mask, np.uint8)
    print(
        f"docs: {n_tweet} tweets, {n_instr} instr; lm tokens {len(lm_ids):,}, "
        f"sft tokens {len(sft_ids):,}"
    )


if __name__ == "__main__":
    main()
