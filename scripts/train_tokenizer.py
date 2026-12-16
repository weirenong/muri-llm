"""Train a compact byte-level BPE tokenizer for muri."""

from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|src|>", "<|tgt|>"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(PROC / "corpus.txt"))
    ap.add_argument("--out", default=str(PROC / "tokenizer.json"))
    ap.add_argument("--vocab-size", type=int, default=8192)
    args = ap.parse_args()

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )

    def lines():
        with open(args.corpus) as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line

    tok.train_from_iterator(lines(), trainer=trainer)
    tok.save(args.out)
    print("saved", args.out, "vocab", tok.get_vocab_size())

    test = "Rewrite this into a social post: The quick brown fox jumps over 13 lazy dogs! 🚀"
    ids = tok.encode(test).ids
    print("sample ids:", ids[:20], "...")
    print("decoded:", tok.decode(ids))


if __name__ == "__main__":
    main()
