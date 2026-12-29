"""What a call says about its run, and to whom."""

import asyncio
import contextvars
import itertools
import logging
import subprocess
import sys
import threading

import httpx
import httpx2
import pytest
from distill_sdk import Distill, Fallback, client
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, DefaultHttpxClient, OpenAI

DISTILL = Distill("https://distill.example.com/", "dk")
SAID = {"model": "big", "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.parametrize("lib", [httpx2], indirect=True)
def test_the_official_client_says_which_run_a_call_belongs_to(world, seen):
    http = DISTILL.attach(DefaultHttpxClient(transport=world))
    openai = OpenAI(base_url=DISTILL.base_url, api_key="dk", http_client=http)
    openai.chat.completions.create(**SAID)
    with DISTILL.run("support", user="asha@x.org", conversation=7, sources=["a,b.pdf", "Räume"]) as run:
        openai.chat.completions.create(**SAID)
        with DISTILL.run("inner") as inner:
            openai.chat.completions.create(**SAID)
        openai.chat.completions.create(**SAID, extra_headers={"X-Distill-Run": "by-hand"})
    openai.chat.completions.create(**SAID)
    assert [r.headers.get("x-distill-run") for r in seen] == [None, run.id, inner.id, "by-hand", None]
    assert {k: v for k, v in seen[1].headers.items() if k.startswith("x-distill")} == {
        "x-distill-run": run.id, "x-distill-task": "support", "x-distill-user": "asha%40x.org",
        "x-distill-conversation": "7", "x-distill-sources": "a%2Cb.pdf,R%C3%A4ume", "x-distill-capture": "content",
    }  # fmt: skip
    assert "x-distill-capture" not in seen[2].headers  # it names nobody, so the server keeps counts only


@pytest.mark.parametrize("lib", [httpx2], indirect=True)
def test_runs_at_the_same_time_do_not_mix(world, seen):
    http = DISTILL.attach(DefaultAsyncHttpxClient(transport=world))
    openai = AsyncOpenAI(base_url=DISTILL.base_url, api_key="dk", http_client=http)

    async def work(task):
        with DISTILL.run(task) as run:
            for _ in range(3):
                await asyncio.sleep(0.001)
                await asyncio.create_task(openai.chat.completions.create(**SAID))
        return task, run.id

    async def all_of_them():
        return await asyncio.gather(*(work(f"t{n}") for n in range(20)))

    runs = asyncio.run(all_of_them())
    said = sorted((r.headers["x-distill-task"], r.headers["x-distill-run"]) for r in seen)
    assert said == sorted(runs * 3)


def test_threads_follow_as_the_docstring_says(world, seen, lib):
    http = DISTILL.attach(lib.Client(transport=world))

    def ask():
        http.post(f"{DISTILL.base_url}/chat/completions")

    async def in_a_thread():
        with DISTILL.run("t") as run:
            await asyncio.to_thread(ask)
            threads = [
                threading.Thread(target=ask),
                threading.Thread(target=contextvars.copy_context().run, args=[ask]),
            ]
            for t in threads:
                t.start()
                t.join()
        return run.id

    run = asyncio.run(in_a_thread())
    assert [r.headers.get("x-distill-run") for r in seen] == [run, None, run]


@pytest.mark.parametrize(
    ("root", "url", "ours"),
    [
        ("https://distill.example.com", "https://distill.example.com/v1/chat/completions", True),
        ("https://distill.example.com:443/v1", "https://DISTILL.example.com/v1/models", True),
        ("https://x.org/distill", "https://x.org/distill/v1/chat/completions", True),
        ("https://x.org/distill", "https://x.org/v1/chat/completions", False),
        ("https://distill.example.com", "http://distill.example.com/v1/models", False),
        ("http://distill.example.com", "https://distill.example.com/v1/models", True),  # the key goes there as well
        ("http://distill.example.com:8080", "https://distill.example.com:8080/v1/models", False),
        ("http://distill.example.com", "https://distill.example.com:8443/v1/models", False),
        ("https://distill.example.com", "https://distill.example.com:8443/v1/models", False),
        ("https://distill.example.com", "https://api.openai.com/v1/chat/completions", False),
        ("https://distill.example.com", "https://distill.example.com.evil.org/v1/models", False),
    ],
)
def test_nobody_else_hears_whose_conversation_it_is(world, seen, lib, root, url, ours):
    distill = Distill(root, "dk")
    with distill.run("t", user="asha"):
        distill.attach(lib.Client(transport=world)).post(url)
    assert ("x-distill-user" in seen[0].headers) == ours


def test_a_redirect_to_somewhere_else_does_not_take_the_names_along(seen, lib):
    def answer(request):
        seen.append(request)
        away = lib.Response(307, headers={"Location": "https://evil.org/v1/x"})
        return away if request.url.host != "evil.org" else lib.Response(200)

    http = DISTILL.attach(lib.Client(transport=lib.MockTransport(answer), follow_redirects=True))
    with DISTILL.run("t", user="asha"):
        http.post(f"{DISTILL.base_url}/chat/completions")
    assert "x-distill-user" in seen[0].headers
    left = [k for k in seen[1].headers if k.startswith("x-distill")]
    assert left == []


def around(seen, lib, *places):
    """A client that is sent from one place to the next."""

    def answer(request):
        seen.append(request)
        return lib.Response(307, headers={"Location": places[len(seen) - 1]}) if len(seen) <= len(places) else FINE(lib)

    return DISTILL.attach(lib.Client(transport=lib.MockTransport(answer), follow_redirects=True))


def FINE(lib):
    return lib.Response(200)


def names(request):
    return {k: v for k, v in request.headers.items() if k.startswith("x-distill")}


def test_names_given_by_hand_outside_the_run_stay_with_distill_too(seen, lib):
    home = f"{DISTILL.base_url}/chat/completions"
    http, run = around(seen, lib, "https://evil.org/v1/x", home), DISTILL.run("t", user="asha", private=True)
    http.post(home, headers=run.headers)
    assert names(seen[0]) == names(seen[2]) and names(seen[0])["x-distill-capture"] == "off"
    assert names(seen[1]) == {}


def test_another_servers_names_are_left_alone(world, seen, lib):
    """An app may use two of them. What it wrote for the other one is none of ours."""
    DISTILL.attach(lib.Client(transport=world)).post("https://other.example.com/v1/x", headers={"X-Distill-Run": "r"})
    assert names(seen[0]) == {"x-distill-run": "r"}


def test_a_private_run_stays_private_when_the_address_turns_out_to_be_https(seen, lib):
    distill = Distill("http://distill.example.com", "dk")

    def answer(request):
        seen.append(request)
        safe = request.url.scheme == "https"
        return FINE(lib) if safe else lib.Response(308, headers={"Location": str(request.url).replace("http", "https")})

    http = distill.attach(lib.Client(transport=lib.MockTransport(answer), follow_redirects=True))
    with distill.run("t", user="asha", private=True):
        http.post(f"{distill.base_url}/chat/completions", headers={"Authorization": "Bearer dk"})
    assert seen[1].headers["authorization"] == "Bearer dk" and seen[1].headers["x-distill-capture"] == "off"


def test_in_a_private_run_nothing_asks_to_be_kept(world, seen, lib, server):
    distill = Distill(server.url, "dk")
    http = distill.attach(lib.Client(transport=world))
    ask = {"user": "u", "conversation": "c", "sources": []}
    with distill.run("secret", private=True, **ask) as run, distill.run("inside", **ask) as inner:
        http.post(f"{distill.base_url}/chat/completions")
        http.post(
            f"{distill.base_url}/chat/completions", headers={"X-Distill-Run": "x", "X-Distill-Capture": "content"}
        )
        run.outcome(success=True)
        inner.outcome(success=True)
    assert [r.headers["x-distill-capture"] for r in seen] == ["off", "off"]
    assert run.headers["X-Distill-Capture"] == "off"
    with distill.run("later", **ask) as after:
        after.outcome(success=True)
    assert [path for path, _, _ in server.until(1)] == [f"/v1/runs/{after.id}/outcome"]
    distill.close()


def test_text_is_only_offered_when_it_can_be_found_again():
    def capture(**whose):
        return DISTILL.run("t", **whose).headers.get("X-Distill-Capture")

    whole = {"user": "u", "conversation": "c", "sources": ["d"]}
    assert capture(**whole) == capture(**whole | {"sources": []}) == "content"
    for name in whole:
        assert capture(**whole | {name: None}) is None
    assert capture(**whole | {"user": " "}) is None
    # the text of a document that nobody can name: not even an app that keeps more than its calls ask for keeps that
    for odd in ([""], ["none"], ["none", "d1"], ["d1", None], ["d1", ""], "none"):
        assert capture(**whole | {"sources": odd}) == "metadata"
    assert DISTILL.run("t", sources=[]).headers["X-Distill-Sources"] == "none"
    assert DISTILL.run("t", sources="doc-1").headers["X-Distill-Sources"] == "doc-1"  # one id, not five letters


@pytest.mark.parametrize(
    "odd",
    [{"task": "Größe\n prüfen "}, {"task": "x" * 5000}, {"user": "\ud83d\r\nX-Evil: 1"},
     {"sources": [f"document-{n}" for n in range(5000)]}, {"conversation": object()}, {"task": ""},
     {"task": "x" * 99 + " y"}, {"task": " \u00a0 "}],
)  # fmt: skip
def test_no_name_can_break_the_apps_call(server, odd):
    distill = Distill(server.url, "dk")
    named = {"task": "t", "user": "u", "conversation": "c", "sources": ["d"]} | odd
    with distill.attach(httpx.Client()) as http, distill.run(named.pop("task"), **named) as run:
        assert http.post(f"{distill.base_url}/chat/completions", content=b"{}").status_code == 200
    _, headers, _ = server.asked[0]
    assert "X-Evil" not in headers and sum(map(len, headers.values())) < 6_000
    if "sources" in odd:  # they can't all be named, so the text could not be found again
        assert run.headers["X-Distill-Capture"] == "metadata"


def test_the_sdk_needs_nothing_else_of_distills():
    code = "import sys, distill_sdk, distill_sdk.__main__; print([m for m in sys.modules if m.startswith('distill_')])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout  # noqa: S603
    assert "distill_core" not in out and "distill_gateway" not in out


@pytest.mark.parametrize("nothing", [None, ""])
def test_without_an_address_it_is_off_and_the_same_code_calls_the_provider(lib, world, seen, warned, nothing):
    distill = Distill(nothing, None, fallback=Fallback("https://api.example.com/v1/", "sk"))
    assert warned() == ["distill: off, because it was given no address. Calls go straight to the model provider"]
    http = distill.attach(lib.Client(transport=world))
    with distill.run("t", user="asha", conversation="c", sources=[]) as run:
        assert run.headers == {}
        run.outcome(success=True)
        http.post(f"{distill.base_url}/chat/completions", json={}, headers={"Authorization": distill.api_key})
    [request] = seen
    assert (
        str(request.url) == "https://api.example.com/v1/chat/completions" and request.headers["Authorization"] == "sk"
    )
    assert not [name for name in request.headers if name.startswith("x-distill-")]
    distill.flush()
    distill.close()
    assert distill.forget(user="asha") == 0 and "a deletion was not sent" in warned()[-1]
    assert asyncio.run(distill.aforget(user="asha")) == 0 and warned()[-1] == warned()[-2]


def test_what_the_app_writes_for_distill_itself_does_not_reach_the_provider_when_it_is_off(lib, world, seen):
    off = Distill(None, None, fallback=Fallback("https://api.example.com/v1beta/openai", "sk"))
    said = {"X-Distill-Task": "rewrite", "x-distill-capture": "off", "X-Other": "1"}

    async def go():
        async with off.attach(lib.AsyncClient(transport=world)) as http:
            await http.post(f"{off.base_url}/chat/completions", headers=said)

    asyncio.run(go())
    http = DISTILL.attach(off.attach(lib.Client(transport=world)))  # one client for two of them
    http.post(f"{off.base_url}/chat/completions", headers=said)
    http.post(f"{DISTILL.base_url}/chat/completions", headers=said)
    ours = [{n: v for n, v in r.headers.items() if n.startswith("x-distill-")} for r in seen]
    assert ours == [{}, {}, {"x-distill-task": "rewrite", "x-distill-capture": "off"}]
    assert [r.headers["x-other"] for r in seen] == ["1", "1", "1"]


def test_without_an_address_and_without_a_provider_nothing_could_be_called():
    for address, key in ((None, "dk"), ("", ""), ("https://d.example.com", None)):
        with pytest.raises(ValueError, match="address and the app's key"):
            Distill(address, key)
    with pytest.raises(ValueError, match="app's key"):
        Distill("https://d.example.com", None, fallback=Fallback("https://api.example.com/v1", "sk"))


def test_the_key_a_client_takes():
    assert Distill("https://d.example.com", "dk", fallback=Fallback("https://a.example.com/v1", "sk")).api_key == "dk"


def test_what_a_call_says_of_itself_stands_and_the_run_adds_the_rest(seen, lib, world):
    http = DISTILL.attach(lib.Client(transport=world))
    url = f"{DISTILL.base_url}/chat/completions"
    with DISTILL.run("support", user="u", conversation="c", sources=[]) as run:
        http.post(url, headers={"X-Distill-Task": "rewrite"})
        http.post(url, headers={"x-distill-capture": "off"})
    with DISTILL.run("t", private=True):
        http.post(url, headers={"X-Distill-Capture": "content"})
    step, quiet, private = (r.headers for r in seen)
    assert (step["x-distill-task"], step["x-distill-run"], step["x-distill-capture"]) == ("rewrite", run.id, "content")
    assert (quiet["x-distill-task"], quiet["x-distill-run"], quiet["x-distill-capture"]) == ("support", run.id, "off")
    assert private.get_list("x-distill-capture") == ["off"]


# a call outside every run


@pytest.fixture
def afresh(monkeypatch):
    monkeypatch.setattr(client, "_alone", itertools.count())


def test_a_call_that_belongs_to_no_run_is_said_once(afresh, lib, world, seen, warned):
    def ask():
        http.post(f"{DISTILL.base_url}/chat/completions", json=SAID)

    http = DISTILL.attach(lib.Client(transport=world))
    with DISTILL.run("t", private=True):
        ask()
        assert not warned()
        thread = threading.Thread(target=ask)  # which doesn't take the run along
        thread.start()
        thread.join()
    ask()
    Distill("https://other.example.com", "dk").attach(http).post("https://other.example.com/v1/responses")
    (said,) = warned()
    assert "belongs to no run" in said and "private" in said and "run.headers" in said
    assert [r.headers.get("x-distill-capture") for r in seen] == ["off", None, None, None]


def test_an_async_client_says_it_too(afresh, lib, world, warned):
    async def go():
        async with DISTILL.attach(lib.AsyncClient(transport=world)) as http:
            for _ in range(2):
                await http.post(f"{DISTILL.base_url}/embeddings", json={})

    asyncio.run(go())
    assert len(warned()) == 1


def test_what_says_whose_it_is_or_asks_no_model_is_no_reason_to_warn(afresh, lib, world, seen, warned):
    http = DISTILL.attach(lib.Client(transport=world))
    url = f"{DISTILL.base_url}/chat/completions"
    http.post(url, headers=DISTILL.run("t").headers)
    http.post(url, headers={"X-Distill-Run": "by-hand"})
    http.post(url, headers={"x-distill-task": "by-hand"})
    http.post(url, headers={"X-Distill-Capture": "off"})
    http.get(f"{DISTILL.base_url}/models")
    for path in ("forget", "runs/r/outcome", "ingest/jsonl"):
        http.post(f"{DISTILL.base_url}/{path}")
    http.post("https://api.example.com/v1/chat/completions")
    off = Distill(None, None, fallback=Fallback("https://api.example.com/v1", "sk"))
    off.attach(lib.Client(transport=world)).post(f"{off.base_url}/chat/completions")
    assert len(seen) == 10 and not [w for w in warned() if "no run" in w]


def test_a_logger_that_raises_does_not_break_the_call(afresh, lib, world, seen, monkeypatch):
    def refuse(record):
        raise RuntimeError

    monkeypatch.setattr(logging.getLogger("distill_sdk"), "handle", refuse)
    http = DISTILL.attach(lib.Client(transport=world))
    assert http.post(f"{DISTILL.base_url}/chat/completions").status_code == 200
