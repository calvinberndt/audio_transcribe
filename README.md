# Qwen3-ASR 1.7B Transcription (UV)

This project is refactored to use **Qwen/Qwen3-ASR-1.7B** following the official Qwen3-ASR usage flow.

Primary source:
- [Qwen3-ASR GitHub](https://github.com/QwenLM/Qwen3-ASR)
- [Qwen3-ASR-1.7B model card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)

## Project layout

- `transcriber/`: core transcription code (config, model download, CLI)
- `scripts/transcriber/transcribe_qwen3_asr.py`: CLI entrypoint
- `scripts/models/download_qwen3_asr.py`: model download entrypoint
- `scripts/setup/install_qwen3_asr.sh`: UV environment setup
- `scripts/server/serve_qwen3_asr_vllm.sh`: optional vLLM serving script

## 1) Setup environment

```bash
cp .env.example .env
uv venv --python 3.12 --seed
source .venv/bin/activate
uv sync
```

Or:

```bash
make install
```

## 2) Configure environment variables

Edit `.env`:
- `HF_TOKEN` (optional, for Hugging Face download auth)
- `QWEN_ASR_MODEL_ID` (default `Qwen/Qwen3-ASR-1.7B`)
- `QWEN_ASR_LOCAL_PATH` (default `models/Qwen3-ASR-1.7B`)
- `QWEN_ASR_BACKEND` (`transformers` or `vllm`)
- `QWEN_ASR_DEVICE`, `QWEN_ASR_DTYPE`
- `QWEN_ASR_MAX_INFERENCE_BATCH_SIZE`, `QWEN_ASR_MAX_NEW_TOKENS`

Never hardcode secrets in code. Keep tokens in `.env` only.

## 3) Download Qwen3-ASR-1.7B weights

```bash
uv run python scripts/models/download_qwen3_asr.py
```

Or:

```bash
make download
```

## 4) Run transcription (transformers backend)

```bash
uv run python scripts/transcriber/transcribe_qwen3_asr.py \
  --audio-path path/to/audio.wav \
  --backend transformers \
  --out output/transcript.json
```

Or:

```bash
make transcribe AUDIO=path/to/audio.wav OUT=output/transcript.json
```

### Optional language hint

```bash
uv run python scripts/transcriber/transcribe_qwen3_asr.py \
  --audio-path path/to/audio.wav \
  --language English
```

### Optional timestamps (forced aligner)

```bash
uv run python scripts/transcriber/transcribe_qwen3_asr.py \
  --audio-path path/to/audio.wav \
  --return-time-stamps \
  --forced-aligner-model Qwen/Qwen3-ForcedAligner-0.6B
```

## 5) Optional vLLM backend

Install optional extras:

```bash
make install-vllm
```

Transcribe through qwen-asr vLLM backend:

```bash
make transcribe-vllm AUDIO=path/to/audio.wav OUT=output/transcript.json
```

Serve model (GPU environments):

```bash
make serve-vllm
```

## Notes

- Qwen3-ASR docs recommend GPU + vLLM for fastest inference and streaming.
- On macOS/CPU, use `transformers` backend as the default local path.
- CLI output can be plain text (`.txt`) or structured JSON (`.json`).
