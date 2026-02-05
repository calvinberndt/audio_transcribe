#!/usr/bin/env bash
set -euo pipefail

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

MODEL="${QWEN_ASR_MODEL_ID:-Qwen/Qwen3-ASR-1.7B}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"
GPU_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-0.8}"

if command -v qwen-asr-serve >/dev/null 2>&1; then
  cmd=(
    qwen-asr-serve "${MODEL}"
    --host "${HOST}"
    --port "${PORT}"
    --gpu-memory-utilization "${GPU_UTIL}"
  )
else
  cmd=(
    vllm serve "${MODEL}"
    --host "${HOST}"
    --port "${PORT}"
  )
fi

if [[ -n "${VLLM_API_KEY:-}" ]]; then
  cmd+=(--api-key "${VLLM_API_KEY}")
fi

echo "Launching Qwen3-ASR vLLM server for model: ${MODEL}"
exec "${cmd[@]}"
