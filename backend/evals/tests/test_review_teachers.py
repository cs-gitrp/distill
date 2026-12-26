"""Found by a reviewer on 26 Dec 2026: a training set from answers whose provider nobody was asked about. The test says
what should hold and fails today."""

import json
from pathlib import Path

import httpx
import pytest
from distill_core.events import Keep
from distill_core.store import Scrubbed, TraceStore
from distill_evals.contamination import Guard, Registered
from distill_evals.datasets import build
from distill_evals.teachers import Refused, Teachers, load
from distill_gateway.app import create_app
from distill_gateway.config import UPSTREAMS, App, Settings, key_digest
from fastapi.testclient import TestClient

TERMS = load(Path(__file__).resolve().parents[3] / "config" / "teachers.json")
GUARD = Guard([Registered.of("exam", "made up", ["How many bridges does the frozen exam say were painted?"])])
OWN = "http://our-own-machine/v1"


def as_it_is(_, request, reply):
    return tuple(Scrubbed(x.decode(), x.decode(), ()) for x in (request, reply))


async def provider(request):
    async def body():
        choice = {"message": {"role": "assistant", "content": "Yes."}, "finish_reason": "stop"}
        yield json.dumps({"model": "gpt-oss-20b", "choices": [choice]}).encode()

    return httpx.Response(200, headers={"content-type": "application/json"}, content=body())


@pytest.mark.xfail(strict=True, reason="a record says neither where the model ran nor which app asked it")
def test_answers_of_two_providers_are_not_taken_for_those_of_one():
    """One tenant, two apps: one asks our own machine, the other asks Groq, whose terms need a signature. Whoever
    builds the set says "self-hosted" for all of it, and there is nothing in the rows by which anyone could notice."""
    apps = {
        key_digest(key): App("acme", key, url, "k", Keep.CONTENT, explicit_content=False)
        for key, url in (("own", OWN), ("groq", UPSTREAMS["groq"]))
    }
    store = TraceStore(":memory:", as_it_is)
    http = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    api = create_app(Settings(apps, b"k" * 32), store, http, forget=store.delete)
    with TestClient(api) as client:
        for n, key in enumerate(("own", "groq") * 5):
            asked = {"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": f"Is number {n} free?"}]}
            headers = {"Authorization": f"Bearer {key}", "X-Distill-User": f"u{n}"}
            assert client.post("/v1/chat/completions", json=asked, headers=headers).status_code == 200
    rows = store.training_rows("acme")
    store.close()
    assert len(rows) == 10
    with pytest.raises(Refused):
        build(rows, GUARD, Teachers(TERMS, "acme", "self-hosted"))
