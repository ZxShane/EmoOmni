#!/usr/bin/env bash

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
fi

SWIFT_BIN="${SWIFT_BIN:-$(command -v swift || true)}"
MODEL_PATH="${MODEL_PATH:-}"
SFT_DATASET="${SFT_DATASET:-}"
GRPO_DATASET="${GRPO_DATASET:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DRY_RUN="${DRY_RUN:-0}"

require_value() {
  local name="$1"
  local value="$2"
  if [[ -z "${value}" ]]; then
    echo "ERROR: ${name} is not configured. Copy .env.example to .env and edit it." >&2
    exit 2
  fi
}

require_executable() {
  local path="$1"
  if [[ ! -x "${path}" ]]; then
    echo "ERROR: executable not found: ${path}" >&2
    exit 2
  fi
}

run_or_print() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'DRY RUN command:'
    printf ' %q' "$@"
    printf '\n'
  else
    exec "$@"
  fi
}
