# muri-llm

**muri** is a sub-100M parameter, 2048-context, instruct-tuned language model that rewrites content into social media style — strong hooks, punchy prose, scroll-stopping rhythm. Designed to be trained from scratch on a single Apple Silicon Mac (M2 Pro / 16 GB) using MLX.

## Architecture

`muri` = modern dense causal transformer + Engram-style hashed n-gram memory:

| Component | Details |
|---|---|
| Parameters | **46.16M** total (21.0M backbone + 25.2M lookup tables) |
| Context | 2048 tokens |
| Tokenizer | byte-level BPE, 8192 vocab (`data/processed/tokenizer.json`) |
| Blocks | 10 layers, d=384, 6 heads (head_dim 64), ReLU² MLP (1536), RMSNorm pre-norm |
| Positional | RoPE (theta 10000) |
| Attention | QK-norm, causal SDPA |
| Stability tricks | zero-init residual projections, learned embedding-skip gate per block |
| Memory | **Engram**: hashed bigram + trigram embedding tables (65536 buckets × 192 dims each), added to the residual stream before every block through learned gates |
| Embeddings | tied input/output |

`muri/model.py` — model definition. `muri/data.py` — memmap batch loaders.

## Training recipe

- **Optimizer**: Muon on hidden 2D matrices + AdamW on embeddings/norms/Engram tables (`mlx.optimizers.MultiOptimizer`), cosine LR with warmup.
- **Data** (all from public Hugging Face datasets):
  - Pretraining mixture `lm.bin`: 148.8M tokens — engagement-filtered English tweets (`enryu43/twitter100m_tweets`) + instruction-formatted articles/posts.
  - Instruction SFT `sft.bin` (134.7M tokens, 16.7M target tokens, loss masked to the target only):
    - `CarperAI/openai_summarize_tldr` — Reddit post → TL;DR (116.7k pairs)
    - `EdinburghNLP/xsum` — news article → punchy one-liner (120k pairs)
    - `benxh/tiktok-hooks-finetune` — hook/caption generation conversations (137.8k pairs)
    - Tweet polish pairs — flattened tweet → styled tweet (18.8k pairs)
  - Total: 393.3k instruction pairs, 239.6k style tweets.
- **Precision**: fp16/bf16 MLX on Metal.

## Pipeline

```bash
# 0) environment
export PATH="/opt/homebrew/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx numpy pyarrow tokenizers<1 requests

# 1) raw data -> processed text + instruction pairs
python scripts/prepare_data.py
python scripts/train_tokenizer.py
python scripts/tokenize_data.py

# 2) pretrain (46.2M params, batch 8, seq 2048)
python scripts/train.py --arch pretrain --data-dir data/processed \
    --out-dir checkpoints/muri-pre --steps 5000 --batch-size 8 --seq-len 2048 \
    --warmup 100 --muon-lr 0.02 --adam-lr 0.004 \
    --eval-every 500 --save-every 500

# 3) instruction tuning (masked loss, from pretrained weights)
python scripts/train.py --arch sft --data-dir data/processed \
    --load checkpoints/muri-pre/model_best.safetensors \
    --config checkpoints/muri-pre/config.json \
    --out-dir checkpoints/muri-sft --steps 2000 --batch-size 8 --seq-len 2048 \
    --warmup 50 --muon-lr 0.005 --adam-lr 0.001 \
    --eval-every 250 --save-every 250

# 4) evaluate + rewrite
python scripts/eval.py --checkpoint checkpoints/muri-sft --arch sft
python scripts/generate.py --checkpoint checkpoints/muri-sft --source "..."
```

## Layout

```
muri/                model + data loaders
scripts/             prepare_data.py, train_tokenizer.py, tokenize_data.py,
                     train.py, eval.py, generate.py
data/raw/            downloaded parquet shards
data/processed/      style.txt, instruct.jsonl, tokenizer.json, *.bin
checkpoints/         muri-pre/, muri-sft/
logs/                training logs
```

## Results (run 1, M2 Pro 16 GB)

| Stage | Steps | Tokens seen | Wall time | Val loss | Notes |
|---|---|---|---|---|---|
| Pretrain | 5000 | 82M | 1.77h | 4.84 (ppl 126) | train loss 9.26 → 3.70 |
| SFT (masked) | 3000 | ~6.1M target tokens | 1.05h | 3.62 (ppl 37.5) | checkpoint best @ step 2750 |
| Eval SFT | — | 8 batches | — | 3.65 | token acc 0.356 |

Status: the pipeline trains end-to-end at ~12.9k tok/s, the model produces fluent English
sentence shapes and learned the task format, but it is **heavily undertrained** (46M params
on only ~88M tokens; typical small-LM recipes use 10–100× more tokens) and does not yet
reliably follow the source. Engram residual gates stayed small (~0.0–0.1), so the lookup
tables were barely used in this run.

Sample (temp 0.5, top-k 30, repeat penalty 1.3):

> Source: "Most people think they need to drink 8 glasses of water a day. But a 2022 study
> of 5,600 people found no evidence for the 8x8 rule..."
>
> muri: "The number of cake in which a dog are still being closed by three days later after
> the body was discovered at a house in Saskatchewan."

Next steps to raise quality:
1. **Scale tokens, not params**: continue pretraining to 300M–1B tokens (~6–24h awake on
   this Mac) and SFT for 2–3 epochs over targets.
2. **Fix Engram usage**: initialise `engram_gates` around 0.1–0.15 (or drop them and use
   per-block gating) and verify table loss contribution with a twin run.
3. **Sharpen data**: much more (plain → styled) tweet pairs (240k available, 18.8k used),
   shorter source caps for SFT density, tighter English filter on tweets.
4. **Resume on wake**: keep the Mac awake (`caffeinate -i`) during long runs — wall time
   spikes when macOS sleeps mid-training.
