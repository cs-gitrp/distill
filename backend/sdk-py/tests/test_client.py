"""Which run a call says it belongs to, and that the SDK never gets in the app's way."""

import asyncio
import contextvars
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import httpx2
import pytest
from distill_sdk import Distill
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, DefaultHttpxClient, OpenAI

ANSWER = {
    "id": "x", "object": "chat.completion", "created": 1, "model": "big",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
}  # fmt: skip


class Server:
    """Stands in for Distill and remembers what it was told."""

    def __init__(self, status=200, takes_s=0.0):
        self.asked, self.status, self.takes_s = [], status, takes_s
        me = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                me.asked.append((self.path, dict(self.headers), body))
                time.sleep(me.takes_s)
                self.send_response(me.status)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *_):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def until(self, n):
        end = time.monotonic() + 5
        while len(self.asked) < n and time.monotonic() < end:
            time.sleep(0.01)
        return self.asked


@pytest.fixture
def server():
    s = Server()
    yield s
    s.http.shutdown()


@pytest.fixture
def seen():
    return []


@pytest.fixture(params=[httpx, httpx2])
def lib(request):
    return request.param


@pytest.fixture
def world(seen, lib):
    """Everything on the network: whatever is asked gets an answer."""

    def answer(request):
        seen.append(request)
        return lib.Response(200, json=ANSWER)

    return lib.MockTransport(answer)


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
    assert capture(**whole | {"user": " "}) is None and capture(**whole | {"sources": [""]}) is None
    for odd in (["none"], ["none", "d1"], ["d1", None], ["d1", ""], "none"):  # the text of a document nobody can name
        assert capture(**whole | {"sources": odd}) is None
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
        assert "X-Distill-Capture" not in run.headers


def test_an_outcome_is_sent_beside_the_app(server):
    server.takes_s = 0.3
    distill = Distill(server.url, "dk")
    with distill.run("t") as run:
        began = time.perf_counter()
        for n in range(3):
            run.outcome(score=n / 10, thumbs="up")
        run.outcome()  # says nothing
        assert time.perf_counter() - began < 0.1
    distill.close()
    assert [body for _, _, body in server.asked] == [f'{{"score":{n / 10},"thumbs":"up"}}'.encode() for n in range(3)]
    path, headers, _ = server.asked[0]
    assert path == f"/v1/runs/{run.id}/outcome" and headers["Authorization"] == "Bearer dk"


@pytest.mark.parametrize("trouble", ["nobody there", "refused", "not a number", "slow"])
def test_an_outcome_that_fails_is_logged_and_never_raised(caplog, trouble):
    server = Server(status=503 if trouble == "refused" else 200, takes_s=1.0 if trouble == "slow" else 0)
    if trouble == "nobody there":
        server.http.shutdown()
        server.http.server_close()
    distill = Distill(server.url, "dk_secret", timeout_s=0.3)
    run = distill.run("t")
    run.outcome(score=float("nan") if trouble == "not a number" else 1)
    distill.close()
    run.outcome(success=True)  # also after closing
    distill.close()
    assert "distill: an outcome" in caplog.text and "dk_secret" not in caplog.text


def test_more_outcomes_than_the_server_can_take_are_dropped(server, caplog, monkeypatch):
    monkeypatch.setattr("distill_sdk.client.HELD", 2)
    server.takes_s = 0.2
    distill = Distill(server.url, "dk")
    began = time.perf_counter()
    for _ in range(50):
        distill.run("t").outcome(success=True)
    assert time.perf_counter() - began < 0.5 and "an outcome was dropped" in caplog.text
    distill.close()


def test_what_a_short_script_says_last_still_arrives(server):
    script = f"from distill_sdk import Distill; Distill({server.url!r}, 'dk').run('t').outcome(success=True)"
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)  # noqa: S603 - our own
    assert len(server.until(1)) == 1


def test_a_generator_closed_elsewhere_raises_nothing():
    def answer():
        with DISTILL.run("t"):
            yield 1
            yield 2

    g = answer()
    contextvars.copy_context().run(next, g)
    g.close()
    assert "X-Distill-Run" in DISTILL.run("t").headers


def test_the_sdk_needs_nothing_else_of_distills():
    code = "import sys, distill_sdk, distill_sdk.__main__; print([m for m in sys.modules if m.startswith('distill_')])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout  # noqa: S603
    assert "distill_core" not in out and "distill_gateway" not in out
