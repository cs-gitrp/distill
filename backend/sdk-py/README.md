# Distill for Python

Distill is a server between your app and its model provider. It passes every call on and records it, so that a small model can
later take over the jobs it has proved to do as well. This package groups your app's calls into runs, tells Distill how each
run went, and keeps your app going when Distill is down. Python 3.12 or later. It needs `httpx` and nothing else.

It is not on PyPI yet:

```sh
pip install "distill-sdk @ git+https://github.com/cs-gitrp/distill@main#subdirectory=backend/sdk-py"
```

The code is public to be read. Using it needs its owner's word first ([LICENSE](../../LICENSE)).

## Start

Point your client at Distill and attach its HTTP client. The key is the one Distill gave your app: your provider's own key
stays on the Distill server.

```python
# connection.py
import os

import openai
from distill_sdk import Distill

distill = Distill(os.environ["DISTILL_URL"], os.environ["DISTILL_API_KEY"])
client = openai.OpenAI(
    base_url=distill.base_url,
    api_key=distill.api_key,
    http_client=distill.attach(openai.DefaultHttpxClient()),
)
```

`AsyncOpenAI` takes `distill.attach(openai.DefaultAsyncHttpxClient())`. Any `httpx` client can be attached, also one with a
proxy or time limits of its own.

Put the work for one request in a run. Every model call inside belongs to it, however deep and after any `await`, and
runs at the same time don't mix.

```python
# answer.py
from connection import client, distill


def ask(content: str) -> str:
    reply = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": content}],
    )
    return reply.choices[0].message.content or ""


def answer(user: str, chat: str, question: str) -> tuple[str, str]:
    with distill.run("support", user=user, conversation=chat, sources=["prices.pdf"]) as run:
        text = ask(question)
        run.outcome(success=text != "")
    return text, run.id
```

`user`, `conversation` and `sources` (the ids of the documents that were used, `[]` for none) let a deletion find the text
again. Without one of them Distill keeps counts only, unless your app is set up there to keep more. With `private=True` it
keeps nothing. An id is a text, a whole number, a UUID, or an object with a `__str__` of its own. With anything else, such as
a whole record or a forgotten `await`, there is a warning and no text is kept.

## Documents that are found on the way

Leave `sources` out, and say them as soon as you have them, **before the call that reads them**:

```python
# search.py
from answer import ask
from connection import distill


def answer_from(documents: dict[str, str], user: str, chat: str, question: str) -> str:
    with distill.run("search", user=user, conversation=chat) as run:
        word = ask(f"The one word to search for: {question}")
        found = [name for name, text in documents.items() if word in text]
        run.add_sources(found)
        return ask("\n\n".join([question, *(documents[name] for name in found)]))
```

- The calls before it went out without sources, so Distill keeps counts of those. When you know that they hold nothing of a
  document, not even in earlier answers that are sent along, begin with `sources=[]`, and their text is kept too.
- Say it as often as you like: the documents add up. An empty list means that none was used until now.
- A run inside a run names its own.

## When Distill can't be reached

Your calls go through Distill's server, so when it is down **they fail**. Unless you say where they should go meanwhile: to
your model provider, with your own key there.

```python
# safe.py
import os

from distill_sdk import Distill, Fallback

distill = Distill(
    os.environ.get("DISTILL_URL"),
    os.environ.get("DISTILL_API_KEY"),
    # such as https://api.groq.com/openai/v1
    fallback=Fallback(os.environ["PROVIDER_URL"], os.environ["PROVIDER_API_KEY"]),
)
```

- It is for calls of an attached client that got no answer at all. After one of those, calls go straight to the provider for
  30 seconds, and then one tries Distill again. You get one warning when that begins and one when it is over.
- The provider gets its own key and nothing of Distill's. What it answers meanwhile is not recorded.
- **Without an address it is off:** where `DISTILL_URL` isn't set, such as on your own machine or in a test, the same code
  calls the provider, `run.headers` are empty and nothing is recorded. It says so once.
- A call whose answer takes longer than your client waits is not repeated, nor one whose body is a stream.

## How it went

`run.outcome` takes any of `success` (True or False), `score` (0 to 1), `thumbs` (`"up"` or `"down"`) and `event`, a short code
such as `"ticket_reopened"`: up to 40 English letters, digits and `_`, and no digit first. What doesn't fit is left out with a
warning. The last word on each counts. When you hear it later, the run's id is enough:

```python
# thumbs.py
from connection import distill


def thumbs_up(run: str) -> None:
    distill.outcome(run, thumbs="up")
```

It is sent in the background and never raises. What doesn't get through is tried twice more, up to 10,000 can wait, and what
is lost is a warning. A program that ends waits 2 seconds for them at the most; `distill.close()` waits 5.

## When somebody is deleted

Where your app deletes a user, a chat or a document, let Distill delete what it keeps of it, by the same id that the runs gave:

```python
# account.py
from connection import distill


async def delete_account(user: str) -> int:
    # ... your own records first
    return await distill.aforget(user=user)  # or conversation=, source= or run=: how many records are gone
```

In code that isn't async it is `distill.forget(user=user)`. It is the one thing here that raises: with `NotForgotten` nobody
said that it happened, so keep the id and ask again later. It tries three times, and only once when a call has just found
Distill away. After 30 seconds (`timeout_s`) it gives up.

## Streaming

The work goes on after your function has returned, so a `with` around it is over too early. Give the generator, sync or async,
to `run.wrap`:

```python
# stream.py
from collections.abc import Iterator

from connection import client, distill
from fastapi.responses import StreamingResponse


def stream(user: str, chat: str, question: str) -> StreamingResponse:
    def words() -> Iterator[str]:
        for chunk in client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": question}],
            stream=True,
        ):
            if chunk.choices:
                yield chunk.choices[0].delta.content or ""

    run = distill.run("stream", user=user, conversation=chat, sources=[])
    return StreamingResponse(run.wrap(words()), media_type="text/plain")
```

Don't write `with distill.run(...)` inside a generator, which a FastAPI dependency with `yield` is too: it can miss later steps
and take in calls of others.

## Where a run doesn't reach

- **A thread** of `threading` or a `ThreadPoolExecutor`. Write `with run:` in there. `asyncio.gather`, `create_task` and
  `to_thread` do take the run along.
- **A client that isn't attached,** such as `requests`. Give the call `run.headers`. They are what the run knows at that moment,
  so take them again after `add_sources`. Such a call has no fallback.

**A private run doesn't reach there either:** a call without its headers is recorded like any other. The first model call
of an attached client that belongs to no run is a warning.

```python
# elsewhere.py
from concurrent.futures import ThreadPoolExecutor

import httpx
from answer import ask
from connection import distill


def answer_all(user: str, chat: str, questions: list[str]) -> list[str]:
    run = distill.run("many", user=user, conversation=chat, sources=[])

    def one(question: str) -> str:
        with run:
            return ask(question)

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, questions))


def models() -> int:
    run = distill.run("look around")
    headers = {"Authorization": f"Bearer {distill.api_key}", **run.headers}
    return httpx.get(f"{distill.base_url}/models", headers=headers).status_code
```

## Calls from before

`python -m distill_sdk import calls.jsonl --base-url https://distill.example.com` brings in calls that your app has already
made, one on each line, and `python -m distill_sdk langfuse export.json --out calls.jsonl` makes such a file of a Langfuse
export. `--help` says more.

## What it says

Warnings go to the logger `distill_sdk`. They name what is wrong, not whose it is.

## Working on it

In `backend/`: `uv sync --all-packages`, then `uv run --no-sync pytest sdk-py`. The tests start the real gateway, and run every
example of this page against it.
