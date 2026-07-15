#!/usr/bin/env bash
# Install a reproducible editable ms-swift 3.11.1 with the EmoOmni DyME patch.

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_DIR="${MS_SWIFT_SOURCE_DIR:-${PROJECT_ROOT}/third_party/ms-swift}"
MS_SWIFT_REPO="${MS_SWIFT_REPO:-https://github.com/modelscope/ms-swift.git}"
MS_SWIFT_REF="${MS_SWIFT_REF:-v3.11.1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PATCH_FILE="${PROJECT_ROOT}/patches/ms-swift-3.11.1-dyme.patch"

if [[ ! -d "${SOURCE_DIR}/.git" ]]; then
  git clone --branch "${MS_SWIFT_REF}" --depth 1 "${MS_SWIFT_REPO}" "${SOURCE_DIR}"
else
  current_ref="$(git -C "${SOURCE_DIR}" describe --tags --always)"
  if [[ "${current_ref}" != "${MS_SWIFT_REF}" ]]; then
    echo "ERROR: ${SOURCE_DIR} is at ${current_ref}; expected ${MS_SWIFT_REF}." >&2
    exit 2
  fi
fi

if git -C "${SOURCE_DIR}" apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
  echo "EmoOmni patch is already applied."
else
  git -C "${SOURCE_DIR}" apply --check "${PATCH_FILE}"
  git -C "${SOURCE_DIR}" apply "${PATCH_FILE}"
fi

"${PYTHON_BIN}" -m pip install -e "${SOURCE_DIR}"
"${PYTHON_BIN}" "${PROJECT_ROOT}/tools/check_ms_swift.py"
