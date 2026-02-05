# Voxtral Realtime Transcription (macOS + UV + vLLM)

This project sets up local transcription with:
- Model: `mistralai/Voxtral-Mini-4B-Realtime-2602`
- Runtime: `vLLM` Realtime WebSocket API (`/v1/realtime`)
- Tooling: `uv` for environment and dependencies

## Project layout

- `transcriber/`: reusable transcription client code (CLI, websocket client, audio adapters)
- `scripts/transcriber/`: runnable transcription entrypoint
- `scripts/models/`: model download utility
- `scripts/setup/`: machine/bootstrap scripts
- `scripts/server/`: vLLM server launcher


## 1) Initialize project environment

```bash
cp .env.example .env
uv venv --python 3.12 --seed
source .venv/bin/activate
uv sync
```

Optional shortcuts with `make`:

```bash
make help
make download
make serve
make transcribe AUDIO=path/to/audio.wav OUT=output/transcript.txt
make transcribe-rt AUDIO=path/to/audio.wav
```

## 2) Configure environment variables

Edit `.env`:
- `HF_TOKEN` for authenticated Hugging Face downloads
- `VOXTRAL_MODEL_ID` (default already set)
- `VOXTRAL_LOCAL_PATH` (local model directory)
- `VLLM_HOST`, `VLLM_PORT`, `VLLM_API_KEY` (optional API key)

Never hardcode tokens or passwords in code.

## 3) Install vLLM on macOS (Apple Silicon)

vLLM docs currently note Apple Silicon support is experimental and built from source.

```bash
./scripts/setup/install_vllm_macos.sh
```

This script:
- checks Xcode Command Line Tools
- creates `.venv` with Python 3.12 (if missing)
- installs project deps via `uv sync`
- clones `vllm` into `.vendor/vllm` if needed
- installs vLLM CPU build into your active environment

## 4) Download Voxtral weights from Hugging Face

```bash
uv run python scripts/models/download_voxtral.py
```

By default this downloads into `models/Voxtral-Mini-4B-Realtime-2602`.

## 5) Start vLLM server

```bash
source .venv/bin/activate
./scripts/server/serve_voxtral.sh
```

Default endpoint: `ws://localhost:8000/v1/realtime`

## 6) Run realtime transcription from an audio file

```bash
uv run python scripts/transcriber/realtime_transcribe.py \
  --audio-path path/to/audio.wav \
  --out output/transcript.txt
```

Optional realtime pacing:

```bash
uv run python scripts/transcriber/realtime_transcribe.py \
  --audio-path path/to/audio.wav \
  --realtime
```

## Notes

- Input audio is converted to mono PCM16 at 16kHz before streaming.
- `--chunk-bytes` controls send chunk size (default `4096`).
- If you set `VLLM_API_KEY` in `.env`, the client sends `Authorization: Bearer <token>`.
