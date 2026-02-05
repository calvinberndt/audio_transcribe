from __future__ import annotations

import asyncio
import base64
import json

import websockets

from transcriber.audio.file_input import audio_file_to_pcm16
from transcriber.config import get_auth_headers, get_server_url


async def transcribe_audio_file(
    *,
    audio_path: str,
    model: str,
    sample_rate: int,
    chunk_bytes: int,
    realtime: bool,
    server_url: str | None,
) -> str:
    target_url = get_server_url(server_url)
    headers = get_auth_headers()

    audio_bytes = audio_file_to_pcm16(audio_path, sample_rate)
    print(f"Loaded {len(audio_bytes)} bytes of PCM16 audio from {audio_path}")
    print(f"Connecting to {target_url}")

    async with websockets.connect(
        target_url,
        additional_headers=headers,
        max_size=None,
    ) as ws:
        first_event = json.loads(await ws.recv())
        if first_event.get("type") != "session.created":
            raise RuntimeError(f"Unexpected first event: {first_event}")

        await ws.send(json.dumps({"type": "session.update", "model": model}))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        for start in range(0, len(audio_bytes), chunk_bytes):
            chunk = audio_bytes[start : start + chunk_bytes]
            await ws.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(chunk).decode("utf-8"),
                    }
                )
            )

            if realtime:
                seconds = len(chunk) / (2 * sample_rate)
                await asyncio.sleep(seconds)

        await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))

        parts: list[str] = []
        final_text = ""
        print("Transcription:", end=" ", flush=True)

        while True:
            event = json.loads(await ws.recv())
            event_type = event.get("type")

            if event_type == "transcription.delta":
                delta = event.get("delta", "")
                parts.append(delta)
                print(delta, end="", flush=True)
            elif event_type == "transcription.done":
                final_text = event.get("text", "")
                if final_text and not parts:
                    print(final_text, end="", flush=True)
                print()
                break
            elif event_type == "error":
                message = event.get("error", "unknown error")
                raise RuntimeError(f"Server error: {message}")

        if not final_text:
            final_text = "".join(parts).strip()

        return final_text
