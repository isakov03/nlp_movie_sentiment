from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from faster_whisper import WhisperModel


@lru_cache(maxsize=1)
def get_asr_model() -> WhisperModel:
    return WhisperModel(
        os.getenv("ASR_MODEL_SIZE", "base"),
        device="cpu",
        compute_type="int8",
        cpu_threads=min(4, os.cpu_count() or 1),
    )


def transcribe_audio(audio_path: str | Path) -> dict:
    segments, info = get_asr_model().transcribe(
        str(audio_path),
        language="ru",
        beam_size=5,
        vad_filter=True,
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return {
        "text": text,
        "language": info.language,
        "language_probability": float(info.language_probability),
        "duration": float(info.duration),
    }
