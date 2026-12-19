import logging
import subprocess
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from sentiment import predict_sentiment


PROJECT_DIR = Path(__file__).resolve().parent
MAX_AUDIO_BYTES = 20 * 1024 * 1024
logger = logging.getLogger(__name__)
app = FastAPI(title="Movie Review Voice Sentiment API")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/analyze-voice")
def analyze_voice(file: UploadFile = File(...)) -> dict:
    with tempfile.TemporaryDirectory(prefix="movie-sentiment-asr-") as directory:
        suffix = Path(file.filename or "").suffix.lower() or ".ogg"
        audio_path = Path(directory) / f"audio{suffix}"
        transcript_path = Path(directory) / "transcript.txt"

        try:
            size = 0
            with audio_path.open("wb") as destination:
                while chunk := file.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_AUDIO_BYTES:
                        raise HTTPException(status_code=413, detail="Аудиофайл больше 20 МБ")
                    destination.write(chunk)

            if size == 0:
                raise HTTPException(status_code=400, detail="Пустой аудиофайл")

            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_DIR / "transcribe.py"),
                        str(audio_path),
                        "--output",
                        str(transcript_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                logger.error("ASR failed: %s", exc.stderr)
                raise HTTPException(status_code=422, detail="Не удалось распознать аудио") from exc

            text = transcript_path.read_text(encoding="utf-8").strip()
            if not text:
                raise HTTPException(status_code=422, detail="Речь не обнаружена")

            return predict_sentiment(text)
        finally:
            file.file.close()
