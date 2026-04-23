# Minimal LLaMA Pretraining

This repo trains a small from-scratch LLaMA-style language model on C4.

It includes:

- local model code in `llama/model.py`
- simple causal LM training in `train.py`
- optional KL-Shampoo optimizer in `optim/kl_shampoo.py`
- C4-to-token-bin preprocessing in `prepare_c4_bin.py`
- a ready-to-run skipless + KL-Shampoo script in `scripts/run_skipless_klshampoo.sh`

## 1. Create Environment

Conda is recommended:

```bash
conda create -n llm311 python=3.11 -y
conda activate llm311
```

Install PyTorch with CUDA. For CUDA 12.6:

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Install the rest:

```bash
python -m pip install -r requirements.txt
```

Check GPU:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## 2. Prepare C4 Data

The Hugging Face C4 dataset is stored as compressed JSON text. For faster
training, first tokenize it into a local `uint32` token stream.

Small test file:

```bash
python prepare_c4_bin.py \
  --dataset_name allenai/c4 \
  --dataset_config en \
  --split train \
  --max_tokens 10000000 \
  --output_bin data/c4_en_10m.bin
```

Larger 1B-token file:

```bash
python prepare_c4_bin.py \
  --dataset_name allenai/c4 \
  --dataset_config en \
  --split train \
  --max_tokens 1000000000 \
  --output_bin data/c4_en_1b.bin
```

Approximate disk usage:

```text
10M tokens  -> 40 MB
100M tokens -> 400 MB
1B tokens   -> 4 GB
```

This writes:

```text
data/c4_en_1b.bin
data/c4_en_1b.bin.meta.json
```

## 3. Smoke Test

Use the tiny bin file path if you created `c4_en_10m.bin`:

```bash
python train.py \
  --train_bin data/c4_en_10m.bin \
  --bf16 \
  --batch_size 2 \
  --block_size 64 \
  --max_steps 5 \
  --logging_steps 1 \
  --output_dir outputs/smoke
```

If your GPU does not support bf16, use `--fp16` instead.

## 4. Run Skipless + KL-Shampoo

Default script:

```bash
./scripts/run_skipless_klshampoo.sh
```

Defaults:

```text
CUDA_VISIBLE_DEVICES=0,1
train_bin=data/c4_en_1b.bin
hidden_size=192
num_layers=24
num_attention_heads=3
head_dim=64
intermediate_size=768
block_size=128
batch_size=128 per GPU
optimizer=klshampoo
skipless=true
ortho_init=1.0
max_steps=20000
warmup_ratio=0.1
```

Output name is generated automatically, for example:

```text
outputs/l24_lr1e-3_bs256_skipless_ortho1.0_steps20000_klshampoo
```

Override settings:

```bash
MAX_STEPS=10000 ./scripts/run_skipless_klshampoo.sh
```

Run a non-skipless baseline:

```bash
USE_SKIPLESS=0 MAX_STEPS=10000 ./scripts/run_skipless_klshampoo.sh
```

Run AdamW instead of KL-Shampoo:

```bash
OPTIMIZER=adamw USE_SKIPLESS=0 MAX_STEPS=10000 ./scripts/run_skipless_klshampoo.sh
```

Use one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/run_skipless_klshampoo.sh
```

## 5. Direct Training Command

You can also call `train.py` directly:

```bash
python train.py \
  --train_bin data/c4_en_1b.bin \
  --bf16 \
  --optimizer klshampoo \
  --skipless \
  --ortho_init 1.0 \
  --hidden_size 192 \
  --num_layers 24 \
  --num_attention_heads 3 \
  --intermediate_size 768 \
  --block_size 128 \
  --batch_size 128 \
  --learning_rate 1e-3 \
  --max_steps 20000 \
  --warmup_ratio 0.1 \
  --output_dir outputs/my-run
```

## 6. Output Files

Each run writes:

```text
outputs/<run_name>/
  config.json
  train_log.jsonl
  grad_norm_by_block.jsonl
  checkpoint-*/
  model.safetensors
  tokenizer.json
  tokenizer_config.json
```

`config.json` records the training args, model config, parameter count, and
visible GPU count.

`train_log.jsonl` stores training metrics such as loss, learning rate, and
global grad norm.

`grad_norm_by_block.jsonl` stores per-block and per-parameter gradient norms at
the configured interval:

```bash
--grad_norm_steps 50
```

## 7. Checkpoint Schedule

Warmup is 10% of total steps by default:

```text
warmup_steps = int(max_steps * warmup_ratio)
```

During warmup:

```text
save every 200 steps
```

After warmup:

```text
save every 4000 steps
```

The final step is always saved.

## 8. Notes

- The model implementation does not use FlashAttention.
- `--skipless` automatically enables orthogonal Q/K initialization using `--ortho_init`.
- C4 preprocessing requires network access to Hugging Face.
- `data/*.bin`, `outputs/`, and checkpoints should usually not be committed to GitHub.
