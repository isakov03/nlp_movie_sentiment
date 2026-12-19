import argparse
from pathlib import Path

from asr import transcribe_audio


def main() -> None:
    parser = argparse.ArgumentParser(description="Распознавание русской речи через faster-whisper")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", type=Path, default=Path("transcript.txt"))
    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"Аудиофайл не найден: {args.audio}")

    result = transcribe_audio(args.audio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result["text"] + "\n", encoding="utf-8")

    print(f"Язык: {result['language']} ({result['language_probability']:.3f})")
    print(f"Длительность: {result['duration']:.2f} с")
    print(f"Расшифровка: {result['text']}")
    print(f"Файл: {args.output}")


if __name__ == "__main__":
    main()
