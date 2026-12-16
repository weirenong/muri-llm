"""Prepare muri's datasets from raw parquet files.

Outputs (in data/processed/):
  style.txt        high-engagement English tweets, one per line
  instruct.jsonl   {"kind","instruction","source","target"} records
  corpus.txt       text used to train the tokenizer

Design:
  - Pre-training style corpus: engagement-filtered tweets from twitter100m.
  - Instruction pairs:
      * reddit TL;DR   (post -> tldr summary)         ~ CarperAI/openai_summarize_tldr
      * xsum           (news -> punchy one-liner)     ~ EdinburghNLP/xsum
      * tiktok hooks   (hook/caption generation)      ~ benxh/tiktok-hooks-finetune
      * tweet polish   (flattened tweet -> styled tweet) from engagement tweets
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
RT_RE = re.compile(r"^RT @\w+:\s*")
EMOJI_RE = re.compile(
    "[" "\U0001F000-\U0001FAFF" "\u2600-\u27BF" "\U0001F1E6-\U0001F1FF" "]+"
)
WS_RE = re.compile(r"[ \t]+")

STOPWORDS = {
    "the", "and", "to", "of", "a", "in", "is", "that", "it", "you", "for",
    "on", "this", "with", "be", "are", "not", "your", "my", "i", "was",
    "have", "but", "they", "we", "as", "at", "so", "if", "or", "from", "an",
}

INSTRUCTIONS = [
    "Rewrite the text below into a scroll-stopping social media post. Lead with a strong hook and write punchy, interesting prose.",
    "Turn this into a social media post with a killer hook and vivid, punchy prose.",
    "Rewrite for social media: open with a hook, keep it tight, make every line earn the next.",
    "Condense this into an engaging social post. Hook first, then the good stuff. No fluff.",
    "Write a viral-style social post based on this: strong hook, punchy prose, zero filler.",
    "Rewrite this as an attention-grabbing social media post. Start with a hook that makes people stop scrolling.",
]


def to_int(v) -> int:
    try:
        return int(float(v))
    except Exception:
        return 0


def is_english(text: str) -> bool:
    letters = sum(1 for c in text if c.isascii() and c.isalpha())
    if letters < 15:
        return False
    if letters / max(len(text), 1) < 0.55:
        return False
    low = text.lower()
    toks = re.findall(r"[a-z']+", low)
    if not toks:
        return False
    hits = sum(1 for t in toks if t in STOPWORDS)
    return hits >= max(2, len(toks) * 0.08)


def clean_tweet(t: str) -> str:
    t = html.unescape(t or "")
    t = RT_RE.sub("", t)
    t = URL_RE.sub("", t)
    t = WS_RE.sub(" ", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t


def flatten_tweet(t: str) -> str:
    s = URL_RE.sub("", t)
    s = HASHTAG_RE.sub("", s)
    s = EMOJI_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_tweets(max_tweets: int, min_engagement: int, seed: int):
    path = RAW / "twitter_shard0.parquet"
    if not path.exists():
        return []
    tab = pq.read_table(path, columns=["tweet", "likes", "retweets", "replies", "quotes"])
    cols = {c: tab.column(c).to_pylist() for c in tab.column_names}
    n = tab.num_rows
    rng = random.Random(seed)
    seen = set()
    kept = []
    for i in range(n):
        tw = clean_tweet(cols["tweet"][i] or "")
        if not (40 <= len(tw) <= 500):
            continue
        if not is_english(tw):
            continue
        if "http" in tw.lower():
            continue
        eng = (
            to_int(cols["likes"][i])
            + 3 * to_int(cols["retweets"][i])
            + to_int(cols["replies"][i])
            + 2 * to_int(cols["quotes"][i])
        )
        if eng < min_engagement:
            continue
        key = tw.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append((eng, tw))
    # keep highest-engagement tweets, then shuffle for mixture
    kept.sort(key=lambda x: -x[0])
    kept = kept[:max_tweets]
    rng.shuffle(kept)
    print(f"tweets: {len(kept)} kept from {n} rows (min_eng={min_engagement})")
    return kept


def load_tldr(max_rows: int | None = None):
    path = RAW / "tldr_train.parquet"
    if not path.exists():
        return []
    tab = pq.read_table(path, columns=["prompt", "label"])
    prompts = tab.column("prompt").to_pylist()
    labels = tab.column("label").to_pylist()
    out = []
    for i, (p, l) in enumerate(zip(prompts, labels)):
        if max_rows and i >= max_rows:
            break
        if not p or not l:
            continue
        p = p.strip()[:3000]
        l = l.strip()
        if len(l) > 40:
            l = l[:400]
        out.append(("reddit_tldr", p, l))
    print(f"tldr: {len(out)} pairs")
    return out


def load_xsum(max_rows: int | None = None):
    path = RAW / "xsum_train.parquet"
    if not path.exists():
        return []
    tab = pq.read_table(path, columns=["document", "summary"])
    docs = tab.column("document").to_pylist()
    sums = tab.column("summary").to_pylist()
    out = []
    for i, (d, s) in enumerate(zip(docs, sums)):
        if max_rows and i >= max_rows:
            break
        if not d or not s:
            continue
        out.append(("xsum", d.strip()[:3000], s.strip()[:400]))
    print(f"xsum: {len(out)} pairs")
    return out


def load_tiktok():
    path = RAW / "tiktok_hooks.parquet"
    if not path.exists():
        return []
    tab = pq.read_table(path)
    cols = {c: tab.column(c).to_pylist() for c in tab.column_names}
    n = tab.num_rows
    out = []
    for i in range(n):
        for field in ("conversations_text_hook", "conversations_caption", "conversations"):
            raw = cols.get(field, [None] * n)[i]
            if not raw:
                continue
            try:
                conv = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:
                continue
            if not isinstance(conv, list) or len(conv) < 2:
                continue
            msgs = [m for m in conv if isinstance(m, dict) and m.get("value")]
            user = next((m["value"] for m in msgs if m.get("from") == "user"), None)
            asst = next((m["value"] for m in msgs if m.get("from") == "assistant"), None)
            if not user or not asst:
                continue
            kind = "tiktok_hook" if field != "conversations_caption" else "caption"
            out.append((kind, user.strip()[:1500], asst.strip()[:500]))
    print(f"tiktok: {len(out)} conversations")
    return out


def load_tweet_polish(kept, max_pairs: int, seed: int):
    """(flattened tweet -> styled tweet) pairs for direct style transfer training."""
    rng = random.Random(seed)
    cand = [(eng, tw) for eng, tw in kept if len(tw) >= 90]
    rng.shuffle(cand)
    out = []
    for eng, tw in cand[:max_pairs]:
        src = flatten_tweet(tw)
        if len(src) < 40 or src.lower() == tw.lower():
            continue
        out.append(("tweet_polish", src, tw))
    print(f"tweet_polish: {len(out)} pairs")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tweets", type=int, default=400_000)
    ap.add_argument("--min-engagement", type=int, default=20)
    ap.add_argument("--tldr-rows", type=int, default=200_000)
    ap.add_argument("--xsum-rows", type=int, default=120_000)
    ap.add_argument("--polish-pairs", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    PROC.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    kept = load_tweets(args.max_tweets, args.min_engagement, args.seed)
    tldr = load_tldr(args.tldr_rows)
    xsum = load_xsum(args.xsum_rows)
    tiktok = load_tiktok()
    polish = load_tweet_polish(kept, args.polish_pairs, args.seed)

    # style.txt
    style_path = PROC / "style.txt"
    with open(style_path, "w") as f:
        for _, tw in kept:
            f.write(tw.replace("\n", " ") + "\n")
    print("wrote", style_path)

    # instruct.jsonl
    n = 0
    with open(PROC / "instruct.jsonl", "w") as f:
        for kind, src, tgt in tldr + xsum + tiktok + polish:
            if kind in ("tiktok_hook", "caption"):
                # instructions already natural for these
                if kind == "caption":
                    inst = "Rewrite the following into a punchy social media caption with a strong hook."
                else:
                    inst = "Rewrite the following into a scroll-stopping social media post with a strong hook and punchy prose."
            else:
                inst = rng.choice(INSTRUCTIONS)
            rec = {"kind": kind, "instruction": inst, "source": src, "target": tgt}
            f.write(json.dumps(rec) + "\n")
            n += 1
    print("wrote", PROC / "instruct.jsonl", n, "records")

    # corpus.txt for tokenizer training
    with open(PROC / "corpus.txt", "w") as f:
        for _, tw in kept:
            f.write(tw.replace("\n", " ") + "\n")
        for kind, src, tgt in tldr + xsum + tiktok + polish:
            f.write(src + "\n" + tgt + "\n")
        for inst in INSTRUCTIONS:
            f.write(inst + "\n")
    print("wrote", PROC / "corpus.txt")


if __name__ == "__main__":
    main()
