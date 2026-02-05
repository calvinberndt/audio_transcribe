#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv

from transcriber.client import transcribe_audio_file
from transcriber.config import get_model_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Realtime transcription client for a vLLM Voxtral endpoint."
    )
    parser.add_argument(
        "--audio-path",
        required=True,
        help="Path to local audio file.",
    )
    parser.add_argument(
        "--server-url",
        default=None,
        help="WebSocket URL, e.g. ws://localhost:8000/v1/realtime",
    )
    parser.add_argument(
        "--model",
        default=get_model_id(),
        help="Model id to use for session.update.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Input sample rate to send (Hz).",
    )
    parser.add_argument(
        "--chunk-bytes",
        type=int,
        default=4096,
        help="Raw PCM chunk size in bytes.",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Throttle chunk send speed to emulate realtime stream.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output text file path.",
    )
    return parser.parse_args()


def write_output(text: str, out_path: str | None) -> None:
    if not out_path:
        return
    output_file = Path(out_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote transcript: {output_file}")


def main() -> None:
    load_dotenv()
    args = parse_args()
    text = asyncio.run(
        transcribe_audio_file(
            audio_path=args.audio_path,
            model=args.model,
            sample_rate=args.sample_rate,
            chunk_bytes=args.chunk_bytes,
            realtime=args.realtime,
            server_url=args.server_url,
        )
    )
    write_output(text, args.out)


if __name__ == "__main__":
    main()
