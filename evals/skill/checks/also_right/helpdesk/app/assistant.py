"""Turns a question in a ticket into an answer from the shop's articles."""

import os
from dataclasses import dataclass

from app.articles import Article, search
from distill_sdk import Distill, Fallback
from openai import DefaultHttpxClient, OpenAI

REWRITE = "Rewrite the customer's last question so that it can be understood without the earlier ones. Keep every name."
ANSWER = "You answer customers of a lamp shop. Use only these articles, and say so when they don't help."
MODEL = os.environ.get("MODEL", "gpt-4o-mini")

distill = Distill(
    os.environ.get("DISTILL_URL"),
    os.environ.get("DISTILL_API_KEY"),
    fallback=Fallback(
        os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"), os.environ.get("OPENAI_API_KEY", "not set")
    ),
)
client = OpenAI(
    base_url=distill.base_url,
    api_key=distill.api_key,
    http_client=distill.attach(DefaultHttpxClient(timeout=60)),
    timeout=60,
)


@dataclass(frozen=True)
class Reply:
    text: str
    articles: list[Article]
    run: str


def complete(system: str, user: str, step: str | None = None) -> str:
    reply = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        extra_headers={"X-Distill-Task": step} if step else None,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return (reply.choices[0].message.content or "").strip()


def answer(customer: int, ticket: int, earlier: list[str], question: str) -> Reply:
    asked = "\n".join([*(f"Earlier: {e}" for e in earlier[-3:]), f"Last question: {question}"])
    with distill.run("ticket", user=customer, conversation=ticket) as run:
        full = complete(REWRITE, asked, "rewrite") or question
        articles = search(full)
        run.add_sources(a.id for a in articles)
        shown = "\n\n".join(f"# {a.title}\n{a.text}" for a in articles)
        return Reply(complete(f"{ANSWER}\n\n{shown}", full), articles, run.id)
