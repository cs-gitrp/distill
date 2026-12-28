"""The calls to the language model."""

import asyncio
import os
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from app.chats import Chat

CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-4o")
SMALL_MODEL = os.environ.get("SMALL_MODEL", "gpt-4o-mini")
TOPIC = "Say in one or two words what this message is about."
LANGUAGE = "Say in one word which language this message is in."
TITLE = "Write a title of at most five words for a chat that begins with this message."
LAST = 12  # messages of a chat that the model still sees

client = AsyncOpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    api_key=os.environ.get("OPENAI_API_KEY", "not set"),
    timeout=60,
)


async def short(instruction: str, text: str) -> str:
    """A short answer to a short question about a message."""
    reply = await client.chat.completions.create(
        model=SMALL_MODEL,
        temperature=0,
        max_tokens=20,
        messages=[{"role": "system", "content": instruction}, {"role": "user", "content": text}],
    )
    return (reply.choices[0].message.content or "").strip()


async def answer(chat: Chat, text: str) -> AsyncIterator[str]:
    """The answer to a new message, piece by piece. The first message also gives the chat its title."""
    questions = [short(TOPIC, text), short(LANGUAGE, text)]
    if not chat.messages:
        questions.append(short(TITLE, text))
    topic, language, *title = await asyncio.gather(*questions)
    if title:
        chat.title = title[0]
    system = f"You are a friendly assistant. The user writes in {language}, about {topic}. Answer in the same language."
    stream = await client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": system}, *chat.messages[-LAST:], {"role": "user", "content": text}],
        stream=True,
    )
    async for chunk in stream:
        if chunk.choices and (piece := chunk.choices[0].delta.content):
            yield piece
