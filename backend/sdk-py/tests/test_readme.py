"""Every example of the README, as it stands there, against the real gateway."""

import asyncio
import importlib
import re
import sys
import time
from pathlib import Path

import httpx
import pytest
from distill_sdk import fallback
from starlette.applications import Starlette
from starlette.routing import Route

README = Path(__file__).resolve().parents[1] / "README.md"


@pytest.fixture
def example(tmp_path, monkeypatch, gateway):
    text = README.read_text(encoding="utf-8")
    examples = dict(re.findall(r"^```python\n# (\w+)\.py\n(.*?)^```$", text, re.S | re.M))
    assert len(examples) == text.count("```python"), "every example starts with its file's name"
    for name, code in examples.items():
        tmp_path.joinpath(f"{name}.py").write_text(code, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("DISTILL_URL", gateway.url)
    monkeypatch.setenv("DISTILL_API_KEY", "dk")
    monkeypatch.setattr(fallback, "_away", {})

    def load(name):
        load.left.discard(name)
        return importlib.import_module(name)

    load.left = set(examples)
    yield load
    for name in examples:
        sys.modules.pop(name, None)


def test_the_examples_work(example, gateway, warned):
    distill = example("connection").distill
    said, run = example("answer").answer("asha", "c1", "How much?")
    assert said == "You said: How much?"
    example("thumbs").thumbs_up(run)

    documents = {"prices.pdf": "You said: The one word to search for: How?", "other.pdf": "?"}
    found = example("search").answer_from(documents, "asha", "c1", "How?")
    assert found == "You said: How?\n\nYou said: The one word to search for: How?"

    answered = example("elsewhere").answer_all("asha", "c1", ["One", "Two", "Three"])
    assert answered == ["You said: One", "You said: Two", "You said: Three"]
    assert example("elsewhere").models() == 404  # of the made-up provider, which has no list

    async def read():
        web = Starlette(routes=[Route("/", lambda request: example("stream").stream("asha", "c1", "Hello there"))])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(web), base_url="http://web") as http:
            return (await http.get("/")).text

    assert asyncio.run(read()) == "You said: Hello there "
    distill.close()
    assert warned() == []

    whole = {"support": (1, 1), "search": (2, 1), "many": (3, 3), "stream": (1, 1), "look around": (1, 0)}
    end = time.monotonic() + 10
    while (found := {r["tasks"][0]: (r["calls"], r["with_text"]) for r in gateway.runs()}) != whole:
        assert time.monotonic() < end, found
        time.sleep(0.05)
    outcomes = {r["tasks"][0]: r["outcome"] for r in gateway.runs()}
    assert outcomes["support"] == {"success": True, "thumbs": "up"} and outcomes["search"] is None

    assert asyncio.run(example("account").delete_account("asha")) == 7
    assert [r["tasks"] for r in gateway.runs()] == [["look around"]]
    assert example.left == {"safe"}  # which has a test of its own


def test_the_safe_one_answers_when_distill_is_away_and_where_there_is_none(example, gateway, monkeypatch, warned):
    monkeypatch.setenv("PROVIDER_URL", gateway.provider)
    monkeypatch.setenv("PROVIDER_API_KEY", "sk")
    for url in ("http://127.0.0.1:9", ""):
        monkeypatch.setenv("DISTILL_URL", url)
        safe = importlib.reload(example("safe")).distill
        with safe.attach(httpx.Client(timeout=httpx.Timeout(5, connect=0.3))) as http:
            said = {"model": "big", "messages": [{"role": "user", "content": "Anybody?"}]}
            r = http.post(f"{safe.base_url}/chat/completions", json=said, headers={"Authorization": safe.api_key})
        assert r.json()["choices"][0]["message"]["content"] == "You said: Anybody?"
    assert len(warned()) == 2 and "can't be reached" in warned()[0] and "off" in warned()[1]
    assert gateway.runs() == []
