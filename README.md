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

## Results

_(filled in after training)_
