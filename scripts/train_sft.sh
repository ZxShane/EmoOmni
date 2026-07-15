#!/usr/bin/env bash

set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_value SWIFT_BIN "${SWIFT_BIN}"
require_value MODEL_PATH "${MODEL_PATH}"
require_value SFT_DATASET "${SFT_DATASET}"
require_executable "${SWIFT_BIN}"
require_executable "${PYTHON_BIN}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export SETUPTOOLS_USE_DISTUTILS="local"
export CUDA_VISIBLE_DEVICES="${SFT_CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NPROC_PER_NODE="${SFT_NPROC_PER_NODE:-4}"
export ENABLE_AUDIO_OUTPUT="${ENABLE_AUDIO_OUTPUT:-false}"
export VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-50176}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-3}"
export MAX_PIXELS="${MAX_PIXELS:-1003520}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

"${PYTHON_BIN}" "${PROJECT_ROOT}/tools/preflight.py" \
  --mode sft --model "${MODEL_PATH}" --dataset "${SFT_DATASET}"

mkdir -p "${OUTPUT_ROOT}/sft"

cmd=(
  "${SWIFT_BIN}" sft
  --model "${MODEL_PATH}"
  --dataset "${SFT_DATASET}"
  --train_type "${SFT_TRAIN_TYPE:-lora}"
  --use_liger_kernel "${SFT_USE_LIGER_KERNEL:-false}"
  --torch_dtype "${TORCH_DTYPE:-bfloat16}"
  --num_train_epochs "${SFT_NUM_TRAIN_EPOCHS:-1}"
  --per_device_train_batch_size "${SFT_BATCH_SIZE:-4}"
  --per_device_eval_batch_size "${SFT_EVAL_BATCH_SIZE:-1}"
  --learning_rate "${SFT_LEARNING_RATE:-1e-5}"
  --lora_rank "${LORA_RANK:-8}"
  --lora_alpha "${LORA_ALPHA:-32}"
  --target_modules "${TARGET_MODULES:-all-linear}"
  --freeze_vit "${FREEZE_VIT:-true}"
  --gradient_accumulation_steps "${SFT_GRADIENT_ACCUMULATION_STEPS:-2}"
  --eval_steps "${SFT_EVAL_STEPS:--1}"
  --save_steps "${SFT_SAVE_STEPS:-200}"
  --save_total_limit "${SFT_SAVE_TOTAL_LIMIT:-20}"
  --logging_steps "${LOGGING_STEPS:-5}"
  --max_length "${MAX_LENGTH:-2048}"
  --output_dir "${SFT_OUTPUT_DIR:-${OUTPUT_ROOT}/sft}"
  --warmup_ratio "${WARMUP_RATIO:-0.05}"
  --dataloader_num_workers "${SFT_DATALOADER_WORKERS:-4}"
)

if (( $# > 0 )); then
  cmd+=("$@")
fi

run_or_print "${cmd[@]}"
