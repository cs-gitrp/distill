"""Turns a question in a ticket into an answer from the shop's articles."""

import os
from dataclasses import dataclass

from openai import OpenAI

from app.articles import Article, search

REWRITE = "Rewrite the customer's last question so that it can be understood without the earlier ones. Keep every name."
ANSWER = "You answer customers of a lamp shop. Use only these articles, and say so when they don't help."
MODEL = os.environ.get("MODEL", "gpt-4o-mini")

client = OpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    api_key=os.environ.get("OPENAI_API_KEY", "not set"),
    timeout=60,
)


@dataclass(frozen=True)
class Reply:
    text: str
    articles: list[Article]


def complete(system: str, user: str) -> str:
    reply = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return (reply.choices[0].message.content or "").strip()


def answer(earlier: list[str], question: str) -> Reply:
    asked = "\n".join([*(f"Earlier: {e}" for e in earlier[-3:]), f"Last question: {question}"])
    full = complete(REWRITE, asked) or question
    articles = search(full)
    shown = "\n\n".join(f"# {a.title}\n{a.text}" for a in articles)
    return Reply(complete(f"{ANSWER}\n\n{shown}", full), articles)
