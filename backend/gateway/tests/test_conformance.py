"""Bar C1.conformance: 100 recorded requests must come back through the gateway exactly as the provider sent them."""

import json

import httpx
import openai
import pytest
from conftest import KEY, UPSTREAM_KEY, MemorySink, serve


def test_every_recorded_request_is_identical_through_the_gateway(recorded, upstream, make_gateway):
    sink = MemorySink()
    different = []
    with serve(make_gateway(sink)) as url, httpx.Client(timeout=30) as http:
        for r in recorded:
            upstream.state.playing = r
            content = r["request"].encode()
            direct = http.post(f"{upstream.state.url}/chat/completions", content=content)
            headers = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
            ours = http.post(f"{url}/v1/chat/completions", content=content, headers=headers)
            same = (
                ours.status_code == direct.status_code == r["reply"]["status"]
                and ours.content == direct.content == r["reply"]["body"].encode()
                and all(ours.headers.get(k) == v for k, v in r["reply"]["headers"].items())
                and upstream.state.seen[-1][0] == content
            )
            if not same:
                different.append(r["id"])
    assert len(recorded) == 100
    assert different == []
    # the provider gets the customer's own key, never the Distill key
    auth = {h.get("authorization") for _, h in upstream.state.seen}
    assert f"Bearer {UPSTREAM_KEY}" in auth
    assert f"Bearer {KEY}" not in auth
    assert len(sink.events) == 100


def test_the_openai_client_works_by_changing_the_base_url(recorded, upstream, make_gateway):
    rows = {r["id"]: r for r in recorded}

    def play(name):
        upstream.state.playing = rows[f"openai/gpt-oss-20b:{name}"]
        return json.loads(upstream.state.playing["request"])

    with serve(make_gateway()) as url, openai.OpenAI(api_key=KEY, base_url=f"{url}/v1", max_retries=0) as client:
        reply = client.chat.completions.create(**play("tool"))
        assert reply.choices[0].message.tool_calls[0].function.name == "get_weather"

        chunks = list(client.chat.completions.create(**play("stream")))
        text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        assert text and chunks[-1].choices[0].finish_reason

        with pytest.raises(openai.NotFoundError):
            client.chat.completions.create(**play("bad_model"))
