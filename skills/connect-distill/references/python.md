# Python

Python 3.12 or later. It isn't on PyPI yet:

```sh
pip install "distill-sdk @ git+https://github.com/cs-gitrp/distill@main#subdirectory=backend/sdk-py"
```

In the app's own list of packages write the full commit in the place of `main`, or it changes by itself one day.

## One Distill, one client

```python
# distill_client.py
import os

import openai
from distill_sdk import Distill, Fallback

distill = Distill(
    os.environ.get("DISTILL_URL"),
    os.environ.get("DISTILL_API_KEY"),
    fallback=Fallback(os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"), os.environ["OPENAI_API_KEY"]),
)
client = openai.OpenAI(
    base_url=distill.base_url,
    api_key=distill.api_key,
    http_client=distill.attach(openai.DefaultHttpxClient()),
)
```

- `AsyncOpenAI` takes `distill.attach(openai.DefaultAsyncHttpxClient())`. A client with a proxy, a time limit or a certificate of
  its own keeps them: attach that same `httpx.Client(...)`.
- Without `DISTILL_URL` it is off: the calls go to the fallback, and nothing is recorded.
- One client for the app. One for each request would be slow.
- Plain `httpx`: attach the client, post to `f"{distill.base_url}/chat/completions"` with `Bearer {distill.api_key}`.
- LangChain, LlamaIndex, LiteLLM and others: give them `base_url`, `api_key` and, where they take one, the attached
  `http_client`. Where they don't, use `run.headers` (below).

## A run

```python
with distill.run("support", user=user.id, conversation=chat.id, sources=[d.id for d in documents]) as run:
    # every call in here belongs to the run, however deep it is and after any await
    question = rewrite(text)
    answer = write(question)
    run.outcome(success=answer.is_complete)
```

- **The sources are only known during the run?** Leave `sources` out, and call `run.add_sources([d.id for d in found])` as soon
  as they are found, **before the call that reads them**. Several calls to it add up; an empty list means that none was
  used until now. Of the calls before it Distill keeps counts, not text. Only when these hold nothing of a document for
  sure, not even in earlier answers that are sent along, begin with `sources=[]`, and they are kept too.
- **A step with a name of its own**, in the same run:
  `client.chat.completions.create(..., extra_headers={"X-Distill-Task": "rewrite"})`. What a call says of itself stands, and the
  run adds the rest. The provider never sees it, also when Distill is off or down.
- **`private=chat.incognito`** keeps nothing of it, not even counts.

## A streamed answer

The work goes on after your function has returned, so a `with` around it is over too early. Give the generator to
`run.wrap`, sync or async:

```python
run = distill.run("chat", user=user.id, conversation=chat.id, sources=[], private=chat.incognito)
return StreamingResponse(run.wrap(pieces(text)), media_type="text/event-stream")
```

Every step of `pieces` is then in the run, and nothing else is. Don't write `with distill.run(...)` inside a generator.
Calls that are made *before* the generator belong into the same run: `with run:` around them, and `run.wrap` for the rest.

## Threads

A `ThreadPoolExecutor` or a `threading.Thread` doesn't take the run along. Begin the run inside the function that the
thread runs, or, when several threads work on one piece, write `with run:` in each of them. `asyncio.gather`,
`asyncio.create_task` and `asyncio.to_thread` do take it along.

## A client that can't be attached

`requests`, `aiohttp` or `urllib`: add `run.headers` to the call, and read them again after `run.add_sources`.

```python
requests.post(
    f"{distill.base_url}/chat/completions",
    headers={"Authorization": f"Bearer {distill.api_key}", **run.headers},
    json=body,
)
```

Such a call has **no fallback**: when Distill is down it fails. If the app can use `httpx` instead, that is better. If not,
catch the connection error and ask the provider's own address, without `run.headers`. When Distill is off, `run.headers` is
empty; a header that you wrote yourself, such as a step's name, you have to leave out yourself then.

## How it went, later

```python
return {"answer": answer, "run": run.id}  # keep the id with the answer
distill.outcome(run_id, thumbs="up")  # when the person presses it
```

`outcome` never raises and never waits. A script calls `distill.close()` before it ends, so that the last ones are sent.
What it takes: `success` (True or False), `score` (0 to 1), `thumbs` (`"up"`, `"down"`), `event` (a short code: English
letters, digits, `_`). No free text.

## Deletions

```python
from distill_sdk import NotForgotten

distill.forget(user=user.id)  # or conversation=..., or source=...: one at a time
```

It waits for the answer and tries three times, for 30 seconds at most. When nobody said that it happened it raises
`NotForgotten`: let the app report or repeat it. In async code it is `await distill.aforget(user=user.id)`: the plain one would
hold up every other request.

## What it says

Trouble goes to the logger `distill_sdk` as warnings and never into the app. Look there

- when a run has no text: a warning names an id that couldn't be read, such as a whole record or a forgotten `await`;
- for `a call belongs to no run`: a model call was made outside every run. It is said once, for the first of them. Find
  them all: a private chat would be recorded there.
