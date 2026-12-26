"""Started the way a person starts it."""

import asyncio
import os
import subprocess
import sys
import time

import httpx
import pytest
from distill_mcp.__main__ import main
from distill_mcp.api import address
from helper_mcp import TOOLS, ask, call, distill_server, over_http, recorded, serve, small_model

from mcp import Client, StdioServerParameters

KEYS = {"DISTILL_READING_KEY": "rk_web", "DISTILL_APP_KEY": "dk_web"}


def test_a_chat_client_starts_it_and_uses_every_tool(tmp_path):
    async def look(url):
        how = StdioServerParameters(
            command=sys.executable, args=["-m", "distill_mcp"], env=KEYS | {"DISTILL_URL": url}, cwd=tmp_path
        )
        async with Client(how) as client:
            assert tuple(t.name for t in (await client.list_tools()).tools) == TOOLS
            for tool in TOOLS:
                more = {"get_run": {"run_id": "run1"}, "rollback": {"task": "rewrite"}}.get(tool, {})
                failed, text = await ask(client, tool, **more)
                assert not failed
                if tool != "check_health":
                    assert "rewrite" in text
            _, run = recorded((await ask(client, "get_run", run_id="run1", with_text=True))[1])
            assert run["calls"][0]["new_messages"][0]["content"] == "क्या?"

    said = [{"role": "user", "content": "क्या?"}]
    with serve(distill_server(tmp_path, call(1, said=said), routes=small_model())) as url:
        asyncio.run(look(url))


def test_over_http_the_keys_of_its_own_surroundings_are_nobodys(tmp_path):
    """Somebody who set both up on one machine: whoever comes without a key still gets nothing."""
    with serve(distill_server(tmp_path, call(1))) as distill:
        env = os.environ | KEYS | {"DISTILL_URL": distill}
        process = subprocess.Popen([sys.executable, "-m", "distill_mcp", "http", "--port", "8791"], env=env)
        try:
            url = "http://127.0.0.1:8791/mcp"
            for _ in range(200):
                try:
                    reply = httpx.post(url, json={})
                    break
                except httpx.ConnectError:
                    time.sleep(0.1)
            assert reply.status_code == 401

            async def look():
                async with over_http(url, {"X-Distill-App-Key": "dk_web"}) as client:
                    failed, text = await ask(client, "list_runs")
                    assert failed and "needs the reading key" in text
                async with over_http(url, {"Authorization": "Bearer rk_web"}) as client:
                    assert "Runs: 1" in (await ask(client, "list_runs"))[1]

            asyncio.run(look())
        finally:
            process.terminate()
            process.wait(10)


@pytest.mark.parametrize(
    ("env", "says"),
    [
        ({}, "DISTILL_URL has to look like"),
        ({"DISTILL_URL": "distill.example.com"}, "DISTILL_URL has to look like"),
        ({"DISTILL_URL": "file:///etc/passwd"}, "DISTILL_URL has to look like"),
        ({"DISTILL_URL": "https://x.example/?key=secret-1"}, "DISTILL_URL has to look like"),
        ({"DISTILL_URL": "https://me:secret-1@x.example"}, "must not hold a name or password"),
        ({"DISTILL_URL": "http://distill.example.com"}, "has to be https"),
        ({"DISTILL_URL": "http://[2001:4860:4860::8888]"}, "has to be https"),
        ({"DISTILL_URL": "http://134744072"}, "has to be https"),  # 8.8.8.8, and so is the next one
        ({"DISTILL_URL": "http://0x08080808"}, "has to be https"),
        ({"DISTILL_URL": "http://x:port"}, "is not an address"),
        ({"DISTILL_URL": "https://x.example"}, "set DISTILL_READING_KEY, DISTILL_APP_KEY, or both"),
        ({"DISTILL_URL": "https://x.example", "DISTILL_APP_KEY": "secret-1 é"}, "DISTILL_APP_KEY holds characters"),
    ],
)
def test_a_wrong_setting_is_named_and_not_shown(env, says):
    with pytest.raises(SystemExit) as stopped:
        main([], env)
    assert says in str(stopped.value) and "secret-1" not in str(stopped.value)


@pytest.mark.parametrize("hosts", ["https://mcp.example.com", "a.example, b.example/mcp", "*"])
def test_a_name_that_would_never_come_is_refused(hosts):
    with pytest.raises(SystemExit, match="DISTILL_MCP_HOSTS wants names"):
        main(["http"], {"DISTILL_URL": "https://x.example", "DISTILL_MCP_HOSTS": hosts})


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000", "http://[::1]:8000", "http://gateway:8000", "https://a.b/c/"])
def test_addresses_that_are_fine(url):
    assert address(f" {url} ") == url.rstrip("/")
