#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install from https://docs.astral.sh/uv/ first."
  exit 1
fi

WITH_VLLM="${1:-}"

if [[ ! -d ".venv" ]]; then
  uv venv --python 3.12 --seed
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "Installing Qwen3-ASR project dependencies..."
uv sync

if [[ "${WITH_VLLM}" == "--with-vllm" ]]; then
  echo "Installing optional qwen-asr vLLM backend dependencies..."
  uv pip install -U "qwen-asr[vllm]"
fi

echo "Done. Activate with: source .venv/bin/activate"
