import asyncio
import os
import tempfile
from pathlib import Path

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message


BOT_TOKEN = os.getenv("BOT_TOKEN")
SERVER_URL = os.getenv("SERVER_URL", "http://127.0.0.1:8000/analyze-voice")
router = Router()


@router.message(CommandStart())
async def start(message: Message) -> None:
    await message.answer(
        "Привет! Отправь голосовое сообщение с отзывом на фильм. "
        "Я распознаю речь и определю тональность отзыва."
    )


@router.message(Command("help"))
async def help_command(message: Message) -> None:
    await message.answer("Запиши голосовой отзыв на русском языке и отправь его сюда.")


@router.message(F.voice)
async def analyze_voice(message: Message) -> None:
    await message.answer("Распознаю речь и анализирую отзыв…")

    with tempfile.TemporaryDirectory(prefix="movie-sentiment-bot-") as directory:
        audio_path = Path(directory) / "voice.ogg"
        telegram_file = await message.bot.get_file(message.voice.file_id)
        await message.bot.download_file(telegram_file.file_path, destination=audio_path)

        try:
            async with httpx.AsyncClient(timeout=None) as client:
                with audio_path.open("rb") as audio_file:
                    response = await client.post(
                        SERVER_URL,
                        files={"file": ("voice.ogg", audio_file, "audio/ogg")},
                    )
                response.raise_for_status()
                result = response.json()
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json()["detail"]
            except (ValueError, KeyError):
                detail = "сервер вернул ошибку"
            await message.answer(f"Не удалось обработать запись: {detail}")
            return
        except (httpx.HTTPError, ValueError):
            await message.answer("Сервер анализа недоступен. Попробуй ещё раз позже.")
            return

    transcript = result["text"]
    if len(transcript) > 3000:
        transcript = transcript[:3000].rstrip() + "…"

    await message.answer(
        f"Расшифровка:\n«{transcript}»\n\n"
        f"Тональность: {result['label_ru']}\n"
        f"Уверенность модели: {result['confidence']:.1%}"
    )


@router.message()
async def unsupported_message(message: Message) -> None:
    await message.answer("Пожалуйста, отправь именно голосовое сообщение.")


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Укажи токен в переменной окружения BOT_TOKEN")

    bot = Bot(token=BOT_TOKEN)
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    await dispatcher.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
