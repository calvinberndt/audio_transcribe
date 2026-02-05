#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from transcriber.client import (
    TranscriptResult,
    transcribe_transformers,
    transcribe_vllm_backend,
)
from transcriber.config import (
    get_backend,
    get_device,
    get_dtype,
    get_forced_aligner_model,
    get_max_inference_batch_size,
    get_max_new_tokens,
    get_model_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe audio with Qwen3-ASR-1.7B."
    )
    parser.add_argument(
        "--audio-path",
        nargs="+",
        required=True,
        help="One or more local audio file paths.",
    )
    parser.add_argument(
        "--model",
        default=get_model_id(),
        help="Model id or local model path.",
    )
    parser.add_argument(
        "--backend",
        choices=["transformers", "vllm"],
        default=get_backend(),
        help="Inference backend.",
    )
    parser.add_argument(
        "--language",
        action="append",
        default=None,
        help="Optional language hint. Repeat for multiple files.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda", "cuda:0"],
        default=get_device(),
        help="Execution device.",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default=get_dtype(),
        help="Torch dtype.",
    )
    parser.add_argument(
        "--max-inference-batch-size",
        type=int,
        default=get_max_inference_batch_size(),
        help="Batch-size limit for inference.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=get_max_new_tokens(),
        help="Maximum generated tokens per request.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
        help="vLLM backend GPU memory utilization.",
    )
    parser.add_argument(
        "--return-time-stamps",
        action="store_true",
        help="Return timestamps (requires forced aligner model).",
    )
    parser.add_argument(
        "--forced-aligner-model",
        default=get_forced_aligner_model(),
        help="Forced aligner checkpoint (e.g., Qwen/Qwen3-ForcedAligner-0.6B).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output file path (.json recommended for structured output).",
    )
    return parser.parse_args()


def write_output(results: list[TranscriptResult], out_path: str | None) -> None:
    if not out_path:
        return

    output_file = Path(out_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    payload = [result.to_dict() for result in results]
    if output_file.suffix.lower() == ".json":
        output_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        lines = [
            f"[{item['audio']}] ({item['language']}) {item['text']}".strip()
            for item in payload
        ]
        output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote transcript: {output_file}")


def print_results(results: list[TranscriptResult]) -> None:
    for result in results:
        print(f"[{result.audio}]")
        if result.language:
            print(f"language: {result.language}")
        print(result.text)
        if result.time_stamps:
            print(f"time_stamps: {len(result.time_stamps)} segments")
        print()


def main() -> None:
    load_dotenv()
    args = parse_args()

    if args.backend == "transformers":
        results = transcribe_transformers(
            model_id=args.model,
            audio_paths=args.audio_path,
            languages=args.language,
            device=args.device,
            dtype=args.dtype,
            max_inference_batch_size=args.max_inference_batch_size,
            max_new_tokens=args.max_new_tokens,
            return_time_stamps=args.return_time_stamps,
            forced_aligner_model=args.forced_aligner_model,
        )
    else:
        results = transcribe_vllm_backend(
            model_id=args.model,
            audio_paths=args.audio_path,
            languages=args.language,
            max_inference_batch_size=args.max_inference_batch_size,
            max_new_tokens=args.max_new_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            return_time_stamps=args.return_time_stamps,
            forced_aligner_model=args.forced_aligner_model,
            device=args.device,
            dtype=args.dtype,
        )

    print_results(results)
    write_output(results, args.out)


if __name__ == "__main__":
    main()

