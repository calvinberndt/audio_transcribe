SHELL := /bin/bash

.PHONY: help install-vllm download serve transcribe transcribe-rt

help:
	@echo "Targets:"
	@echo "  make install-vllm      Install vLLM on macOS (Apple Silicon)"
	@echo "  make download          Download Voxtral weights"
	@echo "  make serve             Start vLLM realtime server"
	@echo "  make transcribe AUDIO=path/to/audio.wav [OUT=output/transcript.txt]"
	@echo "  make transcribe-rt AUDIO=path/to/audio.wav [OUT=output/transcript.txt]"

install-vllm:
	./scripts/setup/install_vllm_macos.sh

download:
	.venv/bin/python scripts/models/download_voxtral.py

serve:
	./scripts/server/serve_voxtral.sh

transcribe:
	@test -n "$(AUDIO)" || (echo "Usage: make transcribe AUDIO=path/to/audio.wav [OUT=output/transcript.txt]" && exit 1)
	.venv/bin/python scripts/transcriber/realtime_transcribe.py --audio-path "$(AUDIO)" $(if $(OUT),--out "$(OUT)",)

transcribe-rt:
	@test -n "$(AUDIO)" || (echo "Usage: make transcribe-rt AUDIO=path/to/audio.wav [OUT=output/transcript.txt]" && exit 1)
	.venv/bin/python scripts/transcriber/realtime_transcribe.py --audio-path "$(AUDIO)" --realtime $(if $(OUT),--out "$(OUT)",)
