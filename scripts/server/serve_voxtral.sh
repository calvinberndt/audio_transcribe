#!/usr/bin/env bash
set -euo pipefail

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

MODEL="${VOXTRAL_LOCAL_PATH:-${VOXTRAL_MODEL_ID:-mistralai/Voxtral-Mini-4B-Realtime-2602}}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-131072}"

cmd=(
  vllm serve "${MODEL}"
  --host "${HOST}"
  --port "${PORT}"
  --dtype float16
  --enforce-eager
  --max-model-len "${MAX_MODEL_LEN}"
)

if [[ -n "${VLLM_API_KEY:-}" ]]; then
  cmd+=(--api-key "${VLLM_API_KEY}")
fi

echo "Launching vLLM for model: ${MODEL}"
exec "${cmd[@]}"
