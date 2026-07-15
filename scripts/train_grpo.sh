#!/usr/bin/env bash

set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_value SWIFT_BIN "${SWIFT_BIN}"
require_value MODEL_PATH "${MODEL_PATH}"
require_value GRPO_DATASET "${GRPO_DATASET}"
require_executable "${SWIFT_BIN}"
require_executable "${PYTHON_BIN}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export SETUPTOOLS_USE_DISTUTILS="local"
export CUDA_VISIBLE_DEVICES="${GRPO_CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NPROC_PER_NODE="${GRPO_NPROC_PER_NODE:-4}"
export ENABLE_AUDIO_OUTPUT="${ENABLE_AUDIO_OUTPUT:-0}"
export VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-50176}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-12}"
export MAX_PIXELS="${MAX_PIXELS:-1003520}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export EMOOMNI_DYME_ALPHA="${EMOOMNI_DYME_ALPHA:-0.1}"

"${PYTHON_BIN}" "${PROJECT_ROOT}/tools/preflight.py" \
  --mode grpo --model "${MODEL_PATH}" --dataset "${GRPO_DATASET}"
if [[ "${DRY_RUN:-0}" != "1" ]]; then
  "${PYTHON_BIN}" "${PROJECT_ROOT}/tools/check_ms_swift.py"
fi

mkdir -p "${OUTPUT_ROOT}/grpo"

SYSTEM_PROMPT='Reason about the emotion using exactly this structure: <think>[vision] visual evidence [audio] acoustic evidence [dialogue] spoken content [analysis] integrated reasoning</think><answer>emotion label</answer>.'

cmd=(
  "${SWIFT_BIN}" rlhf
  --rlhf_type grpo
  --model "${MODEL_PATH}"
  --reward_funcs dyme_reward
  --external_plugins "${PROJECT_ROOT}/plugins/dyme_reward.py"
  --train_type "${GRPO_TRAIN_TYPE:-lora}"
  --lora_rank "${LORA_RANK:-8}"
  --lora_alpha "${LORA_ALPHA:-32}"
  --target_modules "${TARGET_MODULES:-all-linear}"
  --torch_dtype "${TORCH_DTYPE:-bfloat16}"
  --dataset "${GRPO_DATASET}"
  --max_completion_length "${GRPO_MAX_COMPLETION_LENGTH:-1024}"
  --num_train_epochs "${GRPO_NUM_TRAIN_EPOCHS:-1}"
  --per_device_train_batch_size "${GRPO_BATCH_SIZE:-4}"
  --per_device_eval_batch_size "${GRPO_EVAL_BATCH_SIZE:-2}"
  --learning_rate "${GRPO_LEARNING_RATE:-1e-5}"
  --gradient_accumulation_steps "${GRPO_GRADIENT_ACCUMULATION_STEPS:-2}"
  --eval_steps "${GRPO_EVAL_STEPS:--1}"
  --save_steps "${GRPO_SAVE_STEPS:-400}"
  --save_total_limit "${GRPO_SAVE_TOTAL_LIMIT:-10}"
  --logging_steps "${LOGGING_STEPS:-5}"
  --max_length "${MAX_LENGTH:-2048}"
  --output_dir "${GRPO_OUTPUT_DIR:-${OUTPUT_ROOT}/grpo}"
  --warmup_ratio "${WARMUP_RATIO:-0.05}"
  --dataloader_num_workers "${GRPO_DATALOADER_WORKERS:-8}"
  --dataset_num_proc "${GRPO_DATASET_NUM_PROC:-4}"
  --num_generations "${GRPO_NUM_GENERATIONS:-4}"
  --temperature "${GRPO_TEMPERATURE:-1.0}"
  --top_p "${GRPO_TOP_P:-0.99}"
  --top_k "${GRPO_TOP_K:-50}"
  --system "${GRPO_SYSTEM_PROMPT:-${SYSTEM_PROMPT}}"
  --deepspeed "${GRPO_DEEPSPEED:-zero2}"
  --log_completions "${GRPO_LOG_COMPLETIONS:-true}"
  --beta "${GRPO_BETA:-0.001}"
  --padding_free false
  --dynamic_sample false
  --remove_unused_columns false
)

if (( $# > 0 )); then
  cmd+=("$@")
fi

run_or_print "${cmd[@]}"
