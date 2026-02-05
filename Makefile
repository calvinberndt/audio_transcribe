SHELL := /bin/bash

.PHONY: help install install-vllm download transcribe transcribe-vllm serve-vllm

help:
	@echo "Targets:"
	@echo "  make install           Install base Qwen3-ASR dependencies (transformers backend)"
	@echo "  make install-vllm      Install optional qwen-asr vLLM backend extras"
	@echo "  make download          Download Qwen3-ASR-1.7B model weights"
	@echo "  make transcribe AUDIO=path/to/audio.wav [OUT=output/transcript.json]"
	@echo "  make transcribe-vllm AUDIO=path/to/audio.wav [OUT=output/transcript.json]"
	@echo "  make serve-vllm        Start qwen-asr-serve/vllm server"

install:
	./scripts/setup/install_qwen3_asr.sh

install-vllm:
	./scripts/setup/install_qwen3_asr.sh --with-vllm

download:
	.venv/bin/python scripts/models/download_qwen3_asr.py

transcribe:
	@test -n "$(AUDIO)" || (echo "Usage: make transcribe AUDIO=path/to/audio.wav [OUT=output/transcript.json]" && exit 1)
	.venv/bin/python scripts/transcriber/transcribe_qwen3_asr.py --audio-path "$(AUDIO)" --backend transformers $(if $(OUT),--out "$(OUT)",)

transcribe-vllm:
	@test -n "$(AUDIO)" || (echo "Usage: make transcribe-vllm AUDIO=path/to/audio.wav [OUT=output/transcript.json]" && exit 1)
	.venv/bin/python scripts/transcriber/transcribe_qwen3_asr.py --audio-path "$(AUDIO)" --backend vllm $(if $(OUT),--out "$(OUT)",)

serve-vllm:
	./scripts/server/serve_qwen3_asr_vllm.sh
