"""The sets of connections: small, because the HTTP library goes through a whole set for every call."""

import asyncio
import contextlib
import tomllib
from pathlib import Path

from distill_gateway import connections
from distill_gateway.config import App, Settings
from distill_gateway.connections import TOGETHER, Connections

ONE, OTHER = App("t", "one", "", "k"), App("t", "other", "", "k")
SETTINGS = Settings({}, b"k" * 32)


def test_a_crowd_gets_small_sets_and_the_next_crowd_the_same_connections():
    many, came = 5 * TOGETHER, []

    async def crowd(conns, url, waiting, free):
        async def call():
            with conns.lend(ONE) as http:
                async with http.stream("POST", url, content=b"{}") as r:
                    return await r.aread()

        free.clear()
        calls = [asyncio.create_task(call()) for _ in range(many)]
        while len(waiting) < many:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        pools = [f.client._transport._pool.connections for f in conns._sets["app", "t", "one"]]
        waiting.clear()
        free.set()
        assert await asyncio.gather(*calls) == [b"ok"] * many
        return [len(p) for p in pools]

    async def main():
        waiting, free = [], asyncio.Event()

        async def answer(reading, writing):
            came.append(writing)
            with contextlib.suppress(EOFError, OSError):
                while await reading.readuntil(b"\r\n\r\n") and await reading.readexactly(2):
                    waiting.append(1)
                    await free.wait()
                    writing.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            writing.close()

        async with await asyncio.start_server(answer, "127.0.0.1", 0, backlog=many) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            conns = Connections(SETTINGS)
            for _ in range(2):
                assert max(await crowd(conns, url, waiting, free)) <= TOGETHER
            await conns.close()

    asyncio.run(asyncio.wait_for(main(), 60))
    assert len(came) == many


def test_a_set_that_nobody_needs_any_more_is_closed(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(connections.time, "monotonic", lambda: now[0])

    async def main():
        conns = Connections(SETTINGS)
        with conns.lend(OTHER) as others:
            pass
        held = [conns.lend(ONE) for _ in range(TOGETHER + 1)]
        clients = [h.__enter__() for h in held]
        last = clients[-1]
        assert len(set(map(id, clients))) == 2 and others not in clients
        for h in held:
            h.__exit__(None, None, None)
        for later, closed in ((1, False), (connections.UNUSED_S + 1, True)):
            now[0] += later
            with conns.lend(ONE) as http:
                assert http is clients[0]
            await asyncio.sleep(0)
            await asyncio.gather(*conns._closing)
            assert last.is_closed is closed
        await conns.close()
        assert clients[0].is_closed and others.is_closed

    asyncio.run(main())


def test_what_the_http_library_looks_for_in_every_call_comes_with_the_gateway():
    """It can do without, so nobody notices. Here the openai package brings it, and the image was without."""
    ours = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert any(d.startswith("sniffio") for d in ours["project"]["dependencies"])
