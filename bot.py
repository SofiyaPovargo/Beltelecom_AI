import asyncio
import logging
import os
from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart
from dotenv import load_dotenv

from open_ai import KnowledgeBase, OpenAIAgent  
from aiogram.client.default import DefaultBotProperties

# ===============================
# Настройки
# ===============================
load_dotenv()
logging.basicConfig(level=logging.INFO)

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
if not TELEGRAM_TOKEN:
    raise ValueError("❌ TELEGRAM_TOKEN не найден в .env файле")

bot = Bot(token=TELEGRAM_TOKEN, 
           default=DefaultBotProperties(parse_mode="HTML"))
dp = Dispatcher()

# Загружаем базу и агента
kb = KnowledgeBase("dataset_chunks.csv")
agent = OpenAIAgent(model_name="gpt-4")


# ===============================
# Хэндлеры
# ===============================
@dp.message(CommandStart())
async def cmd_start(message: types.Message):
    await message.answer(
        "👋 Здравствуйте! Я виртуальный ассистент компании <b>Белтелеком</b>.\n"
        "Задайте вопрос о тарифах, подключении интернета или технических проблемах."
    )


@dp.message()
async def handle_message(message: types.Message):
    query = message.text.strip()

    # Поиск контекста в базе знаний
    results = kb.search(query, top_k=3)

    if not results:
        await message.answer("❌ К сожалению, я не нашёл информации в базе знаний. Попробуйте переформулировать вопрос.")
        return

    await message.answer("💭 Думаю...")

    # Анализ с контекстом
    answer = agent.analyze_with_context(query, results)
    await message.answer(answer)


# ===============================
# Запуск бота
# ===============================
async def main():
    print("🤖 Telegram-бот запущен...")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
