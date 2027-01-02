"""The measuring tools have to be right before anything they say is."""

import asyncio
import json

import pytest

import profile_server
import provider
import together
from provider import pieces
from slow_readers import Readers, right, unchunked
from writer import grows


@pytest.mark.parametrize("kb", [1, 2, 20, 33])
def test_a_streamed_answer_has_exactly_the_size_that_was_asked(kb):
    whole = b"".join(pieces(kb, "r7x0"))
    assert len(whole) == kb * 1024 and whole.endswith(b"data: [DONE]\n\n")
    assert pieces(kb, "r7x0") == pieces(kb, "r7x0") != pieces(kb, "r8x0")
    for line in whole.decode().split("\n\n")[:-1]:
        assert line.startswith((":", "data: [DONE]")) or json.loads(line.removeprefix("data: "))["choices"]


def answer(name="r1x0", kb=3, status=b"200 OK", body=None):
    chunks = b"".join(b"%x\r\n%s\r\n" % (len(p), p) for p in pieces(kb, name)) + b"0\r\n\r\n"
    return b"HTTP/1.1 " + status + b"\r\nTransfer-Encoding: chunked\r\n\r\n" + (chunks if body is None else body)


def test_a_reader_knows_its_answer_to_the_byte():
    assert unchunked(b"3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n") == b"abcde"
    assert right(answer(), 3, "r1x0")
    assert not right(answer("r2x0"), 3, "r1x0")  # somebody else's
    assert not right(answer()[:-400], 3, "r1x0")  # cut off
    assert not right(answer(status=b"503 No"), 3, "r1x0")
    assert not right(answer(body=b"zz\r\n"), 3, "r1x0") and not right(b"", 3, "r1x0")


def test_the_provider_counts_who_asks_and_the_readers_get_their_bytes(monkeypatch):
    async def all_of_it():
        server = await asyncio.get_running_loop().create_server(provider.Provider, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        async def say(head, body=b""):
            reading, writing = await asyncio.open_connection("127.0.0.1", port)
            writing.write(head + b"\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
            first = await reading.readuntil(b"\r\n\r\n")
            size = int(provider.LENGTH.search(first)[1])
            said = json.loads(await reading.readexactly(size))
            writing.close()
            return said

        ask = b'{"messages": [{"content": "%stake 0.2 s. Hello"}]}'
        for _ in range(2):
            await say(b"GET /new HTTP/1.1")
            await asyncio.gather(
                *(say(b"POST /v1/chat/completions HTTP/1.1", ask % b"") for _ in range(5)),
                *(say(b"POST /v1/chat/completions HTTP/1.1", ask % b"warm ") for _ in range(2)),
            )
            seen = await say(b"GET /seen HTTP/1.1")
            assert seen["asked"] == {"127.0.0.1": 5} and seen["warm"] == {"127.0.0.1": 2}
            assert seen["most_open"] == {"127.0.0.1": 7} and seen["open"] == {}
        connect = asyncio.get_running_loop().sock_connect
        monkeypatch.setattr(
            asyncio.get_running_loop(), "sock_connect", lambda s, _: connect(s, ("127.0.0.1", port)), raising=False
        )
        readers = Readers("x", "key", 2, 8.0)
        await asyncio.gather(readers.once("r1x0"), readers.once("r2x0"))
        assert readers.done == 2 and not readers.wrong and not readers.reading and min(readers.took) > 0.15
        seen = await say(b"GET /seen HTTP/1.1")
        assert seen["streams"] == {"127.0.0.1": 2} and seen["open"] == {}
        server.close()

    asyncio.run(all_of_it())


def test_a_line_grows_only_when_it_never_gets_shorter():
    assert grows([n * 7 for n in range(60)], 1000)
    assert not grows([0, 90, 3, 0, 50] * 12, 1000)
    assert not grows([*range(50), *[0] * 10], 1000)
    assert grows([2000] * 60, 1000)  # it is longer than a second's work all the time


def test_a_profile_is_counted_for_each_thread():
    stacks = (
        'thread (0x7F01): "MainThread";run (app.py:3);send (pool.py:90) 30\n'
        'thread (0x7F01): "MainThread";run (app.py:8);send (pool.py:91) 10\n'
        'thread (0x7F02): "asyncio_0";write (store.py:5) 20\n'
        'thread (0x7F03): "asyncio_1";write (store.py:5) 20\n'
    )
    found = profile_server.count(stacks, 1)
    assert found["MainThread"]["processors"] == 0.2 and found["asyncio"]["processors"] == 0.2
    assert found["MainThread"]["itself"] == {"send (pool.py)": 0.2}
    assert found["MainThread"]["within"] == {"run (app.py)": 0.2, "send (pool.py)": 0.2}


def found(rate, added, recorded=1.0, kept=1.0, failed=0, takes=0.05):
    return {
        "requests_a_second": rate, "the_model_takes_s": takes, "not_sent": 0, "added_by_front": {"p99": added},
        "front": {"n": 60 * rate, "failed": failed}, "recorded_share": recorded, "kept_share": kept,
    }  # fmt: skip


def test_the_worse_run_decides_and_what_is_left_out_is_named(tmp_path, monkeypatch, capsys):
    def keep(run, job, steps, doubts=(), **bars):
        (tmp_path / run / job).mkdir(parents=True)
        says = [{"id": f"P7.{k}", "measured": v, "nothing_failed": True, "met": met} for k, (v, met) in bars.items()]
        made = {"commit": "c" * 40, "where": "x (a processor), y", "steps": steps, "bars": says, "doubts": list(doubts)}
        (tmp_path / run / job / f"{job}.json").write_text(json.dumps(made))

    keep("1", "still-store", [found(50, 3, kept=1.0), found(200, 9, kept=0.3)], still_store=(9, True))
    keep("2", "still-store", [found(50, 3, kept=1.0), found(200, 40, kept=0.3)], still_store=(40, False))
    keep("1", "slow-models", [found(50, 3, 1.0, takes=3), found(200, 9, 0.2, takes=3)], slow_models=(9, True))
    keep("2", "slow-models", [found(50, 3, 1.0, takes=3), found(200, 9, 0.2, takes=3)], slow_models=(8, True))
    keep("1", "steps-50ms", [found(100, 3), found(150, 16), found(200, 4)])
    keep("2", "steps-50ms", [found(100, 99)], doubts=["the provider was late"])
    out = tmp_path / "result.json"
    args = ["together.py", str(tmp_path), str(out), "--version", "now: 1 2", "--left-out", "2/load: it was cancelled"]
    monkeypatch.setattr("sys.argv", args)
    together.main()
    made = json.loads(out.read_text())
    now = made["versions"]["now"]
    bars = {b["id"]: b for b in now["bars"]}
    assert bars["P7.still_store"]["measured"] == 40 and not bars["P7.still_store"]["met"]
    assert bars["P7.slow_models"]["measured"] == 9 and bars["P7.slow_models"]["met"]
    assert not bars["P7.slow_readers"]["met"] and bars["P7.slow_readers"]["runs"] == 0
    assert now["without_a_bar"]["highest_rate_up_to_which_every_run_met_15_ms"]["steps-50ms"] == 100
    assert made["left_out"]["2/steps-50ms"] == "the provider was late" and "2/load" in made["left_out"]
    first = now["what_comes_first"]
    assert first["lowest"] == {"gateway": 150, "writer": 200} and first["first"] == "gateway"
