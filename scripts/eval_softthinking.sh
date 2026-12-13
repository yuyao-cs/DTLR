#!/usr/bin/env bash
# Run DTLR checkpoints with the upstream Soft Thinking inference engine.
set -euo pipefail

: "${SOFT_THINKING_DIR:?Set SOFT_THINKING_DIR to the Soft-Thinking checkout.}"
: "${MODEL_PATH:?Set MODEL_PATH to a merged model directory or Hugging Face model ID.}"

if [[ ! -f "${SOFT_THINKING_DIR}/run_sglang_softthinking.py" ]]; then
  echo "Cannot find run_sglang_softthinking.py under SOFT_THINKING_DIR." >&2
  exit 1
fi

SOFT_THINKING_DIR="$(cd "${SOFT_THINKING_DIR}" && pwd)"
if [[ -d "${MODEL_PATH}" ]]; then
  MODEL_PATH="$(cd "${MODEL_PATH}" && pwd)"
fi

DATASET="${DATASET:-gsm8k}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/eval/${DATASET}}"
mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

EXTRA_ARGS=()
if [[ "${REEVAL:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--reeval)
fi

cd "${SOFT_THINKING_DIR}"
exec "${PYTHON_BIN}" run_sglang_softthinking.py \
  --dataset "${DATASET}" \
  --model_name "${MODEL_PATH}" \
  --num_gpus "${NUM_GPUS:-1}" \
  --num_samples "${NUM_SAMPLES:-1}" \
  --random_seed "${SEED:-0}" \
  --start_idx "${START_IDX:-0}" \
  --end_idx "${END_IDX:-10000}" \
  --max_generated_tokens "${MAX_GENERATED_TOKENS:-31500}" \
  --max_running_requests "${MAX_RUNNING_REQUESTS:-32}" \
  --mem_fraction_static "${MEM_FRACTION_STATIC:-0.8}" \
  --temperature 0.6 --top_p 1.0 --top_k 50 --min_p 0.0 \
  --after_thinking_temperature 0.6 \
  --after_thinking_top_p 0.95 --after_thinking_top_k 30 \
  --after_thinking_min_p 0.0 \
  --early_stopping_entropy_threshold 0.01 \
  --early_stopping_length_threshold 256 \
  --enable_soft_thinking \
  --add_noise_gumbel_softmax --gumbel_softmax_temperature 0.5 \
  --max_topk 50 \
  --output_dir "${OUTPUT_DIR}" \
  "${EXTRA_ARGS[@]}" "$@"
