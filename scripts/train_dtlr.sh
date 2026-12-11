#!/usr/bin/env bash
# Reproduce the DTLR training configuration used by this supplement.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to the local backbone directory.}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ "${CUDA_VISIBLE_DEVICES}" == *,* ]]; then
  echo "Error: DTLR currently supports exactly one visible GPU." >&2
  exit 1
fi

TRAIN_FILE="${TRAIN_FILE:-${PROJECT_DIR}/data/train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs/dtlr}"
LOG_FILE="${LOG_FILE:-${OUTPUT_DIR}/train_$(date +%Y%m%d_%H%M%S).log}"

MIN_THINK_STEPS="${MIN_THINK_STEPS:-1}"
MAX_THINK_STEPS="${MAX_THINK_STEPS:-200}"
TOP_K="${TOP_K:-50}"
DISTRIBUTION_TEMPERATURE="${DISTRIBUTION_TEMPERATURE:-0.6}"
GUMBEL_TEMPERATURE="${GUMBEL_TEMPERATURE:-0.5}"
STOP_TOKEN="${STOP_TOKEN:-</think>}"

LORA_R="${LORA_R:-64}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"

BATCH_SIZE="${BATCH_SIZE:-6}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
LEARNING_RATE="${LEARNING_RATE:-3e-6}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
MAX_ANSWER_LENGTH="${MAX_ANSWER_LENGTH:-128}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
SAVE_STEPS="${SAVE_STEPS:-50}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-0}"
SEED=42
MERGE_AND_SAVE="${MERGE_AND_SAVE:-1}"

mkdir -p "${OUTPUT_DIR}"

EXTRA_ARGS=()
if [[ "${MERGE_AND_SAVE}" == "1" ]]; then
  EXTRA_ARGS+=(--merge_and_save)
fi
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  EXTRA_ARGS+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi

echo "Model: ${MODEL_PATH}"
echo "Data: ${TRAIN_FILE}"
echo "Output: ${OUTPUT_DIR}"
echo "Objective: final-answer cross-entropy only"
echo "Random seed: ${SEED}"

python "${PROJECT_DIR}/train.py" \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file "${TRAIN_FILE}" \
  --output_dir "${OUTPUT_DIR}" \
  --min_steps "${MIN_THINK_STEPS}" \
  --max_steps "${MAX_THINK_STEPS}" \
  --top_k "${TOP_K}" \
  --base_temperature "${DISTRIBUTION_TEMPERATURE}" \
  --tau "${GUMBEL_TEMPERATURE}" \
  --stop_token "${STOP_TOKEN}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_dropout "${LORA_DROPOUT}" \
  --per_device_train_batch_size "${BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --learning_rate "${LEARNING_RATE}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
  --max_length "${MAX_PROMPT_LENGTH}" \
  --max_answer_length "${MAX_ANSWER_LENGTH}" \
  --logging_steps "${LOGGING_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "${LOG_FILE}"
