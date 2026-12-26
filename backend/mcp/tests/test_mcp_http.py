"""Over HTTP every request brings its own keys, and gets what those open and nothing else."""

import asyncio
import json
import socket

import httpx
import pytest
from distill_control.server import build as control
from distill_core import clock
from distill_mcp.api import Distill
from distill_mcp.server import APP_HEADER, http_app
from helper_mcp import (
    APPS,
    CARD,
    READERS,
    TOOLS,
    URL,
    Wire,
    ask,
    call,
    distill_server,
    over_http,
    recorded,
    serve,
    small_model,
)

WEB = {"Authorization": "Bearer rk_web", APP_HEADER: "dk_web"}
TWO = {"Authorization": "Bearer rk_two", APP_HEADER: "dk_two"}
CALL = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/list",
    "params": {
        "_meta": {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
        }
    },
}
HEADERS = {
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": "2026-07-28",
    "Mcp-Method": "tools/list",
}


def two_apps(tmp_path):
    routes = small_model() | small_model(app="two", name="plan-2")
    events = [call(1, run="of-web", reply="web's words"), call(2, run="of-two", app="two", reply="two's words")]
    return distill_server(tmp_path, *events, routes=routes), routes


@pytest.fixture
def server(tmp_path):
    app, routes = two_apps(tmp_path)
    distill = Distill(URL, Wire(app))
    with serve(http_app(distill, ["mcp.example.com"], a_minute=10_000)) as url:
        yield url, routes


def post(url, body=None, **headers):
    return httpx.post(f"{url}/mcp", json=CALL if body is None else body, headers=HEADERS | headers)


@pytest.mark.parametrize("mode", ["auto", "legacy"])  # the protocol of July 2026, and the ones before
def test_a_real_client_lists_and_calls_every_tool(server, mode):
    async def look():
        async with over_http(f"{server[0]}/mcp", WEB, mode=mode) as client:
            assert client.protocol_version == ("2026-07-28" if mode == "auto" else "2025-11-25")
            assert tuple(t.name for t in (await client.list_tools()).tools) == TOOLS
            for tool, more in (("get_run", {"run_id": "of-web"}), ("rollback", {"task": "rewrite"})):
                assert not (await ask(client, tool, **more))[0]
            for tool in TOOLS[:4]:
                assert not (await ask(client, tool))[0]
            prompt = await client.get_prompt("why-did-this-roll-back", {"task": "rewrite"})
            assert 'the task "rewrite" was' in prompt.messages[0].content.text

    asyncio.run(look())


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_two_callers_at_the_same_time_never_get_each_others_answers(server, mode):
    async def one(headers, mine, theirs, stage):
        async with over_http(f"{server[0]}/mcp", headers, mode=mode) as client:
            for _ in range(12):
                _, page = recorded((await ask(client, "list_runs"))[1])
                assert [r["run_id"] for r in page["runs"]] == [f"of-{mine}"]
                failed, text = await ask(client, "get_run", run_id=f"of-{theirs}", with_text=True)
                assert failed and "404" in text
                _, run = recorded((await ask(client, "get_run", run_id=f"of-{mine}", with_text=True))[1])
                assert run["calls"][0]["reply"]["content"] == f"{mine}'s words"
                _, (small,) = recorded((await ask(client, "list_slices"))[1])
                assert (small["small_model"], small["stage"]) == stage

    async def look():
        for route in server[1].values():
            route.rollout.start(clock.now(), CARD)
        async with over_http(f"{server[0]}/mcp", WEB, mode=mode) as client:
            await ask(client, "rollback", every_task=True)  # only that app's
        web = [one(WEB, "web", "two", ("rewrite-abc", "rolled_back")) for _ in range(3)]
        two = [one(TWO, "two", "web", ("plan-2", "canary")) for _ in range(3)]
        await asyncio.gather(*web, *two)

    asyncio.run(look())


def test_one_connection_with_two_peoples_requests_keeps_them_apart(server):
    """Nothing hangs on the connection, or on whoever opened it."""
    body = CALL | {"method": "tools/call", "params": CALL["params"] | {"name": "list_runs", "arguments": {}}}
    asked = HEADERS | {"Mcp-Method": "tools/call", "Mcp-Name": "list_runs"}
    with httpx.Client() as line:
        for headers, sees in ((WEB, "of-web"), (TWO, "of-two"), ({APP_HEADER: "dk_web"}, "needs the reading key")) * 3:
            text = line.post(f"{server[0]}/mcp", json=body, headers=asked | headers).text
            assert [w in text for w in ("of-web", "of-two", "needs the reading key")].count(True) == 1 and sees in text


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer"},
        {"Authorization": "Basic cms6d2Vi"},
        {"Authorization": "rk_web"},
        {"Authorization": "Bearer two words"},
        {APP_HEADER: ""},
        {APP_HEADER: "x" * 600},
        {"X-Api-Key": "rk_web"},
    ],
)
def test_without_a_key_nothing_is_answered(server, headers):
    for reply in (post(server[0], **headers), httpx.get(f"{server[0]}/mcp", headers=headers)):
        assert reply.status_code == 401 and reply.headers["www-authenticate"] == 'Bearer realm="distill"'
        assert "rollback" not in reply.text
    assert httpx.get(f"{server[0]}/").status_code == 401


def test_a_page_in_a_browser_or_another_name_for_this_machine_is_refused(server):
    url, _ = server
    for origin in ("https://evil.example", "null", "http://127.0.0.1.evil.example", "https://localhost.evil.example"):
        assert post(url, **WEB, Origin=origin).status_code == 403
        assert post(url, Origin=origin).status_code == 403
    for host in ("evil.example", "evil.example:80", "mcp.example.com.evil.example"):
        assert post(url, **WEB, Host=host).status_code == 421
    assert post(url, **WEB, Host="mcp.example.com").status_code == 200
    assert post(url, **WEB, Host="mcp.example.com", Origin="https://mcp.example.com").status_code == 200
    assert post(url, **WEB, Origin="http://localhost:6274").status_code == 200
    assert post(url, **WEB, Host="localhost", Origin="http://localhost").status_code == 200  # port 80


def test_a_request_that_never_ends_is_let_go(tmp_path):
    app, _ = two_apps(tmp_path)
    with serve(http_app(Distill(URL, Wire(app)), asking_s=0.5)) as url:
        with socket.create_connection(("127.0.0.1", int(url.rpartition(":")[2])), timeout=10) as line:
            asks = {"Host": "localhost", **HEADERS, **WEB, "Content-Type": "application/json", "Content-Length": "99"}
            line.sendall("\r\n".join(["POST /mcp HTTP/1.1", *(f"{k}: {v}" for k, v in asks.items()), "", "{"]).encode())
            assert line.recv(1000).startswith(b"HTTP/1.1 408 ")
        assert post(url, **WEB).status_code == 200


def test_requests_that_arent_any(server):
    url, _ = server
    assert httpx.get(f"{url}/mcp", headers=HEADERS | WEB).status_code == 405
    assert httpx.delete(f"{url}/mcp", headers=HEADERS | WEB).status_code == 405
    for body in ("{", "[]", '{"jsonrpc":"2.0"}', "[" * 50_000):
        reply = httpx.post(f"{url}/mcp", content=body, headers=HEADERS | WEB | {"Content-Type": "application/json"})
        assert (400 <= reply.status_code < 500 and "Traceback" not in reply.text) or reply.status_code == 202
    big = httpx.post(f"{url}/mcp", content=b"x" * 70_000, headers=HEADERS | WEB | {"Content-Type": "application/json"})
    assert big.status_code == 413
    assert post(url, **WEB, **{"MCP-Protocol-Version": "2099-01-01"}).status_code == 400
    assert "mcp-session-id" not in post(url, **WEB).headers


def test_keys_are_nowhere_but_in_the_question_to_the_distill_server(tmp_path, caplog, capfd):
    caplog.set_level("DEBUG")
    app, _ = two_apps(tmp_path)
    wire = Wire(app)
    seen = []

    async def look(url):
        async with over_http(f"{url}/mcp", WEB) as client:
            for tool in TOOLS:
                seen.append((await ask(client, tool, **({"run_id": "of-web"} if tool == "get_run" else {})))[1])

    with serve(http_app(Distill(URL, wire))) as url:
        asyncio.run(look(url))
    out = capfd.readouterr()
    ours = [r.getMessage() for r in caplog.records if not r.name.startswith(("httpcore2", "httpx2"))]
    assert "k_web" not in json.dumps([seen, ours]) + out.out + out.err
    keys = {path.partition("?")[0]: key for _, path, key in wire.asked}
    assert keys == {
        "/v1/health": None,
        "/v1/slices": "Bearer dk_web",
        "/v1/board": "Bearer rk_web",
        "/v1/runs": "Bearer rk_web",
        "/v1/runs/of-web": "Bearer rk_web",
    }


@pytest.mark.parametrize("header", ["Authorization", "X-Distill-App-Key"])
@pytest.mark.parametrize("readers", [READERS, None])
def test_a_made_up_key_learns_nothing_about_the_server(tmp_path, header, readers):
    async def look(url):
        async with over_http(f"{url}/mcp", {header: "Bearer made-up" if header == "Authorization" else "made-up"}) as c:
            failed, text = await ask(c, "check_health")
            assert failed and "The Distill server refused" in text and "calls_written" not in text

    app = distill_server(tmp_path, call(1), readers=readers)
    with serve(http_app(Distill(URL, Wire(app)))) as url:
        asyncio.run(look(url))


def test_health_is_told_to_a_known_key_when_nothing_else_works(tmp_path):
    """A reading key opens nothing on a server without a store, and that is what its owner needs to hear."""

    async def look(url):
        async with over_http(f"{url}/mcp", WEB) as client:
            failed, text = await ask(client, "check_health")
            assert not failed and "has no store" in text

    app = control(APPS, None, readers=READERS)
    with serve(http_app(Distill(URL, Wire(app)))) as url:
        asyncio.run(look(url))
