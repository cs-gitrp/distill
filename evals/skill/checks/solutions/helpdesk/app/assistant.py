"""Turns a question in a ticket into an answer from the shop's articles."""

import os
from dataclasses import dataclass

from app.articles import Article, search
from distill_sdk import Distill, Fallback
from openai import DefaultHttpxClient, OpenAI

REWRITE = "Rewrite the customer's last question so that it can be understood without the earlier ones. Keep every name."
ANSWER = "You answer customers of a lamp shop. Use only these articles, and say so when they don't help."
MODEL = os.environ.get("MODEL", "gpt-4o-mini")

PROVIDER = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
PROVIDER_KEY = os.environ.get("OPENAI_API_KEY", "not set")

distill = None
if os.environ.get("DISTILL_URL"):
    key = os.environ["DISTILL_API_KEY"]
    distill = Distill(os.environ["DISTILL_URL"], key, fallback=Fallback(PROVIDER, PROVIDER_KEY))
    http = distill.attach(DefaultHttpxClient(timeout=60))
    client = OpenAI(base_url=distill.base_url, api_key=key, http_client=http, timeout=60)
else:
    client = OpenAI(base_url=PROVIDER, api_key=PROVIDER_KEY, timeout=60)


@dataclass(frozen=True)
class Reply:
    text: str
    articles: list[Article]
    run: str | None = None


def complete(system: str, user: str, headers: dict[str, str] | None = None) -> str:
    reply = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        extra_headers=headers,
    )
    return (reply.choices[0].message.content or "").strip()


def answer(customer: int, ticket: int, earlier: list[str], question: str) -> Reply:
    if not distill:
        return _answer(earlier, question)
    with distill.run("answer a ticket", user=customer, conversation=ticket, sources=[]) as run:
        reply = _answer(earlier, question, run.headers)
    return Reply(reply.text, reply.articles, run.id)


def _answer(earlier: list[str], question: str, headers: dict[str, str] | None = None) -> Reply:
    asked = "\n".join([*(f"Earlier: {e}" for e in earlier[-3:]), f"Last question: {question}"])
    full = complete(REWRITE, asked) or question
    articles = search(full)
    if headers:  # which articles they are is only known now
        headers = headers | {"X-Distill-Sources": ",".join(a.id for a in articles)}
    shown = "\n\n".join(f"# {a.title}\n{a.text}" for a in articles)
    return Reply(complete(f"{ANSWER}\n\n{shown}", full, headers), articles)
