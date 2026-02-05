from __future__ import annotations

import os

DEFAULT_MODEL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"


def get_model_id() -> str:
    return os.getenv("VOXTRAL_MODEL_ID", DEFAULT_MODEL_ID)


def get_server_url(explicit_url: str | None) -> str:
    if explicit_url:
        return explicit_url
    host = os.getenv("VLLM_HOST", "localhost")
    port = os.getenv("VLLM_PORT", "8000")
    return f"ws://{host}:{port}/v1/realtime"


def get_auth_headers() -> dict[str, str] | None:
    api_key = os.getenv("VLLM_API_KEY")
    if not api_key:
        return None
    return {"Authorization": f"Bearer {api_key}"}
