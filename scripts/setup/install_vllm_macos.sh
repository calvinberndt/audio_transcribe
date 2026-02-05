#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This installer is intended for macOS."
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install from https://docs.astral.sh/uv/ first."
  exit 1
fi

if ! xcode-select -p >/dev/null 2>&1; then
  echo "Xcode Command Line Tools are required. Run: xcode-select --install"
  exit 1
fi

VLLM_SRC_DIR="${1:-.vendor/vllm}"

if [[ ! -d "${VLLM_SRC_DIR}/.git" ]]; then
  echo "Cloning vLLM source into ${VLLM_SRC_DIR}"
  git clone https://github.com/vllm-project/vllm.git "${VLLM_SRC_DIR}"
else
  echo "Using existing vLLM source at ${VLLM_SRC_DIR}"
fi

if [[ ! -d ".venv" ]]; then
  uv venv --python 3.12 --seed
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "Installing client dependencies from this project..."
uv sync

echo "Installing vLLM CPU dependencies..."
uv pip install -r "${VLLM_SRC_DIR}/requirements/cpu.txt" --index-strategy unsafe-best-match

echo "Installing vLLM editable build..."
uv pip install -e "${VLLM_SRC_DIR}"

echo "Done. Activate your environment with: source .venv/bin/activate"
