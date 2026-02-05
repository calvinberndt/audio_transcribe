from __future__ import annotations

import librosa
import numpy as np


def audio_file_to_pcm16(audio_path: str, sample_rate: int) -> bytes:
    audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    audio = np.clip(audio, -1.0, 1.0)
    pcm16 = (audio * 32767.0).astype(np.int16)
    return pcm16.tobytes()
