from __future__ import annotations

import os

DEFAULT_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_LOCAL_PATH = "models/Qwen3-ASR-1.7B"
DEFAULT_BACKEND = "transformers"


def get_model_id() -> str:
    return os.getenv("QWEN_ASR_MODEL_ID", DEFAULT_MODEL_ID)


def get_local_model_path() -> str:
    return os.getenv("QWEN_ASR_LOCAL_PATH", DEFAULT_LOCAL_PATH)


def get_backend() -> str:
    return os.getenv("QWEN_ASR_BACKEND", DEFAULT_BACKEND)


def get_device() -> str:
    return os.getenv("QWEN_ASR_DEVICE", "auto")


def get_dtype() -> str:
    return os.getenv("QWEN_ASR_DTYPE", "auto")


def get_max_inference_batch_size() -> int:
    return int(os.getenv("QWEN_ASR_MAX_INFERENCE_BATCH_SIZE", "8"))


def get_max_new_tokens() -> int:
    return int(os.getenv("QWEN_ASR_MAX_NEW_TOKENS", "256"))


def get_forced_aligner_model() -> str | None:
    value = os.getenv("QWEN_ASR_FORCED_ALIGNER_MODEL", "").strip()
    return value or None


def get_vllm_base_url(explicit_url: str | None = None) -> str:
    if explicit_url:
        return explicit_url.rstrip("/")
    host = os.getenv("VLLM_HOST", "localhost")
    port = os.getenv("VLLM_PORT", "8000")
    return f"http://{host}:{port}/v1"
