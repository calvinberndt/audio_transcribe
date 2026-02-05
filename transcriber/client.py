from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class TranscriptResult:
    audio: str
    language: str
    text: str
    time_stamps: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_torch_dtype(dtype: str, device_map: str):
    import torch

    normalized = dtype.lower()
    if normalized == "auto":
        if device_map.startswith("cuda"):
            return torch.bfloat16
        if device_map == "mps":
            return torch.float16
        return torch.float32

    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[normalized]


def _resolve_device_map(device: str) -> str:
    import torch

    normalized = device.lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if normalized == "cuda":
        return "cuda:0"
    if normalized in {"cuda:0", "mps", "cpu"}:
        return normalized
    raise ValueError(f"Unsupported device value: {device}")


def _normalize_languages(audio_count: int, languages: list[str] | None) -> str | list[str] | None:
    if not languages:
        return None
    if len(languages) == 1:
        return languages[0] if audio_count == 1 else [languages[0]] * audio_count
    if len(languages) != audio_count:
        raise ValueError("Number of --language values must be 1 or match number of audio files.")
    return languages


def transcribe_transformers(
    *,
    model_id: str,
    audio_paths: list[str],
    languages: list[str] | None,
    device: str,
    dtype: str,
    max_inference_batch_size: int,
    max_new_tokens: int,
    return_time_stamps: bool,
    forced_aligner_model: str | None,
) -> list[TranscriptResult]:
    try:
        from qwen_asr import Qwen3ASRModel
    except ImportError as exc:
        raise RuntimeError("qwen-asr is not installed. Run `uv sync` first.") from exc

    device_map = _resolve_device_map(device)
    torch_dtype = _get_torch_dtype(dtype, device_map)
    language_arg = _normalize_languages(len(audio_paths), languages)

    init_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": device_map,
        "max_inference_batch_size": max_inference_batch_size,
        "max_new_tokens": max_new_tokens,
    }
    if return_time_stamps:
        if not forced_aligner_model:
            raise ValueError(
                "Timestamps require a forced aligner model. Set QWEN_ASR_FORCED_ALIGNER_MODEL "
                "or pass --forced-aligner-model."
            )
        init_kwargs["forced_aligner"] = forced_aligner_model
        init_kwargs["forced_aligner_kwargs"] = {
            "dtype": torch_dtype,
            "device_map": device_map,
        }

    model = Qwen3ASRModel.from_pretrained(model_id, **init_kwargs)

    audio_arg: str | list[str]
    if len(audio_paths) == 1:
        audio_arg = audio_paths[0]
    else:
        audio_arg = audio_paths

    raw_results = model.transcribe(
        audio=audio_arg,
        language=language_arg,
        return_time_stamps=return_time_stamps,
    )

    results: list[TranscriptResult] = []
    for idx, item in enumerate(raw_results):
        stamps = getattr(item, "time_stamps", None)
        results.append(
            TranscriptResult(
                audio=audio_paths[idx],
                language=str(getattr(item, "language", "")),
                text=str(getattr(item, "text", "")),
                time_stamps=stamps,
            )
        )
    return results


def transcribe_vllm_backend(
    *,
    model_id: str,
    audio_paths: list[str],
    languages: list[str] | None,
    max_inference_batch_size: int,
    max_new_tokens: int,
    gpu_memory_utilization: float,
    return_time_stamps: bool,
    forced_aligner_model: str | None,
    device: str,
    dtype: str,
) -> list[TranscriptResult]:
    try:
        from qwen_asr import Qwen3ASRModel
    except ImportError as exc:
        raise RuntimeError("qwen-asr is not installed. Run `uv sync` first.") from exc

    # vLLM backend is primarily designed for CUDA inference.
    _ = _resolve_device_map(device)
    torch_dtype = _get_torch_dtype(dtype, "cuda:0")
    language_arg = _normalize_languages(len(audio_paths), languages)

    init_kwargs: dict[str, Any] = {
        "model": model_id,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_inference_batch_size": max_inference_batch_size,
        "max_new_tokens": max_new_tokens,
    }
    if return_time_stamps and forced_aligner_model:
        init_kwargs["forced_aligner"] = forced_aligner_model
        init_kwargs["forced_aligner_kwargs"] = {
            "dtype": torch_dtype,
            "device_map": "cuda:0",
        }

    model = Qwen3ASRModel.LLM(**init_kwargs)

    audio_arg: str | list[str]
    if len(audio_paths) == 1:
        audio_arg = audio_paths[0]
    else:
        audio_arg = audio_paths

    raw_results = model.transcribe(
        audio=audio_arg,
        language=language_arg,
        return_time_stamps=return_time_stamps,
    )

    results: list[TranscriptResult] = []
    for idx, item in enumerate(raw_results):
        stamps = getattr(item, "time_stamps", None)
        results.append(
            TranscriptResult(
                audio=audio_paths[idx],
                language=str(getattr(item, "language", "")),
                text=str(getattr(item, "text", "")),
                time_stamps=stamps,
            )
        )
    return results
