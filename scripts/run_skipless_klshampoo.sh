#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

TRAIN_BIN="${TRAIN_BIN:-data/c4_en_1b.bin}"
NUM_LAYERS="${NUM_LAYERS:-24}"
LEARNING_RATE="${LEARNING_RATE:-1e-3}"
BATCH_SIZE="${BATCH_SIZE:-128}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MAX_STEPS="${MAX_STEPS:-20000}"
OPTIMIZER="${OPTIMIZER:-klshampoo}"
USE_SKIPLESS="${USE_SKIPLESS:-1}"
ORTHO_INIT="${ORTHO_INIT:-1.0}"

IFS=',' read -ra GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS="${#GPU_IDS[@]}"
TOTAL_BS="$((BATCH_SIZE * GRAD_ACCUM * NUM_GPUS))"

if [[ "$USE_SKIPLESS" == "1" ]]; then
  SKIPLESS_NAME="_skipless_ortho${ORTHO_INIT}"
  SKIPLESS_ARGS=(--skipless)
else
  SKIPLESS_NAME=""
  SKIPLESS_ARGS=()
fi

if [[ "$OPTIMIZER" == "klshampoo" ]]; then
  OPTIMIZER_NAME="klshampoo"
else
  OPTIMIZER_NAME="adamw"
fi

OUTPUT_DIR="outputs/l${NUM_LAYERS}_lr${LEARNING_RATE}_bs${TOTAL_BS}${SKIPLESS_NAME}_steps${MAX_STEPS}_${OPTIMIZER_NAME}"

python train.py \
  --train_bin "$TRAIN_BIN" \
  --output_dir "$OUTPUT_DIR" \
  --bf16 \
  --optimizer "$OPTIMIZER" \
  "${SKIPLESS_ARGS[@]}" \
  --hidden_size 192 \
  --num_layers "$NUM_LAYERS" \
  --num_attention_heads 3 \
  --intermediate_size 768 \
  --hidden_act gelumlp \
  --block_size 128 \
  --ortho_init "$ORTHO_INIT" \
  --batch_size "$BATCH_SIZE" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --learning_rate "$LEARNING_RATE" \
  --weight_decay 0.01 \
  --max_steps "$MAX_STEPS" \
  --warmup_ratio 0.1 \
  --warmup_save_steps 200 \
  --post_warmup_save_steps 4000 \
  --logging_steps 10 \
  --grad_norm_steps 50 \
  --kl_beta1 0.9 \
  --kl_beta2 0.98 \
  --kl_precondition_frequency 10 \
  --kl_max_precondition_dim 2048 \
  --kl_init_factor 0.1
