"""Sending a file of finished calls: in order, a few at a time, and safely again after any trouble."""

import json

import httpx
import pytest
from distill_sdk import importing
from distill_sdk.importing import Stopped, send_file


def line(n, **changes):
    return {"id": f"c{n}", "at": 1_800_000_000 + n, "request": {"messages": [{}]}, "response": {}} | changes


@pytest.fixture
def calls(tmp_path):
    def write(*lines, name="calls.jsonl", start=b"", end=b"\n"):
        path = tmp_path / name
        path.write_bytes(start + end.join(x if isinstance(x, bytes) else json.dumps(x).encode() for x in lines) + end)
        return path

    return write


class Distill:
    """Takes `at_a_time` new lines from each request, as a server that is slow at it does."""

    def __init__(self, at_a_time=1_000, trouble=()):
        self.here, self.batches, self.at_a_time, self.trouble = {}, [], at_a_time, list(trouble)

    def __call__(self, request):
        assert request.headers["authorization"] == "Bearer dk" and request.url.path == "/v1/ingest/jsonl"
        if self.trouble:
            trouble = self.trouble.pop(0)
            if isinstance(trouble, Exception):
                raise trouble
            return httpx.Response(trouble, json={"error": {"message": "for a reason"}})
        lines = [json.loads(x) for x in request.content.split(b"\n")]
        self.batches.append([x["id"] for x in lines])
        said = {"kept": 0, "without_text": 0, "refused": [], "already_here": sum(x["id"] in self.here for x in lines)}
        new = [(n, x) for n, x in enumerate(lines, 1) if x["id"] not in self.here]
        for n, x in new[: self.at_a_time]:
            if x.get("private"):
                said["refused"].append({"line": n, "why": "private"})
            else:
                self.here[x["id"]] = x
                said["kept"] += 1
        left = len(new) - self.at_a_time
        return httpx.Response(200, json=said) if left <= 0 else httpx.Response(503, json=said | {"not_yet": left})


def send(path, server, said=None, waited=None):
    http = httpx.Client(transport=httpx.MockTransport(server))
    return send_file(
        path, "https://d.example.com/v1/", "dk", (said if said is not None else []).append, http,
        (waited if waited is not None else []).append,
    )  # fmt: skip


def test_the_oldest_goes_first_whatever_the_order_of_the_file(calls):
    server = Distill()
    mixed = [line(3), line(1, at="2020-01-01T00:00:00Z"), line(2), b"", line(4, at="soon")]
    send(calls(*mixed), server)
    assert server.batches == [["c4", "c1", "c2", "c3"]]  # one without a time is sent too: the server says what is wrong
    server = Distill()
    tally = send(calls(*[line(n) for n in reversed(range(120))]), server)
    assert [i for batch in server.batches for i in batch] == [f"c{n}" for n in range(120)]
    assert (tally.lines, tally.kept, len(server.batches)) == (120, 120, 3)


def test_a_slow_server_gets_the_same_lines_until_it_has_them_all(calls):
    server, waited = Distill(at_a_time=20), []
    tally = send(calls(*[line(n) for n in range(60)]), server, waited=waited)
    assert len(server.here) == 60 and (tally.kept, tally.already_here) == (60, 0) and waited == []


def test_running_it_again_adds_nothing(calls):
    server, path = Distill(), calls(*[line(n) for n in range(60)])
    send(path, server)
    tally = send(path, server)
    assert (tally.kept, tally.already_here) == (0, 60) and "60 were there already" in str(tally)


def test_refused_lines_are_named_by_their_place_in_the_file(calls):
    tally = send(calls(*[line(100 - n, private=n % 9 == 4) for n in range(70)]), Distill())
    assert tally.refused == {"private": [68, 59, 50, 41, 32, 23, 14, 5]} and tally.kept == 62
    assert "8 not taken: private (line 5, 14, 23, 32, 41, ...)" in str(tally)


def test_trouble_on_the_way_is_waited_out(calls):
    said, waited = [], []
    server = Distill(trouble=[429, httpx.ReadTimeout("x"), 502])
    tally = send(calls(*[line(n) for n in range(60)]), server, said, waited)
    assert tally.kept == 60 and waited == [1, 2, 4] and "waiting 4 s, it answered 502: for a reason" in said


def test_an_address_where_nobody_ever_answered_is_not_waited_for(calls):
    waited = []
    with pytest.raises(Stopped, match="can't be reached"):
        send(calls(line(1)), Distill(trouble=[httpx.ConnectError("x")]), waited=waited)
    assert waited == []


def test_it_gives_up_when_nothing_moves(calls):
    waited = []
    with pytest.raises(Stopped, match="has not moved for a long time, it answered 503"):
        send(calls(line(1)), lambda r: httpx.Response(503, json={"error": {"message": "x"}}), waited=waited)
    assert importing.PATIENCE_S <= sum(waited) < importing.PATIENCE_S + importing.LONGEST_PAUSE_S


@pytest.mark.parametrize("status", [401, 404, 415])
def test_what_waiting_does_not_cure_stops_at_once(calls, status):
    waited = []
    with pytest.raises(Stopped, match=str(status)):
        send(calls(line(1)), lambda r: httpx.Response(status, text="<html>"), waited=waited)
    assert waited == []


def test_a_line_that_is_too_long_is_not_sent(calls, monkeypatch):
    monkeypatch.setattr(importing, "BYTES", 1_000)
    server = Distill()
    tally = send(calls(*[line(n, note="x" * 300) for n in range(5)], line(9, note="x" * 2_000)), server)
    assert [len(b) for b in server.batches] == [2, 2, 1] and tally.kept == 5
    assert tally.refused == {"longer than 1,000 bytes, so it was not sent": [6]}


def test_a_time_that_is_none_does_not_disturb_the_others(calls):
    """`json.loads` takes NaN and 1e999, and nothing is before or after NaN: sorted with it, no order is left."""
    odd = {4: b"NaN", 11: b"1e999", 17: b"-Infinity"}
    lines = [
        json.dumps(line(100 - n, at="?")).encode().replace(b'"?"', odd.get(n, b"%d" % (1_900_000_000 - n)))
        for n in range(1, 21)
    ]
    server = Distill()
    tally = send(calls(*lines), server)
    assert server.batches == [[f"c{100 - n}" for n in range(20, 0, -1) if n not in odd]] and tally.kept == 17
    assert tally.refused == {"`at` is not a time, so it was not sent": [4, 11, 17]} and tally.lines == 20


@pytest.mark.parametrize("fits", [1, 7, 49])
def test_a_proxy_that_takes_less_at_a_time_gets_less(calls, fits):
    """Two of the lines are too long for it on their own. They are named, and the others arrive in their order."""
    distill = Distill()

    def proxy(request):
        lines = [json.loads(x) for x in request.content.split(b"\n")]
        too_large = len(lines) > fits or any("note" in x for x in lines)
        return httpx.Response(413, text="<html>") if too_large else distill(request)

    long = (20, 41)
    path = calls(*[line(n) | ({"note": "x"} if n in long else {}) for n in range(1, 61)])
    tally = send(path, proxy)
    assert [i for batch in distill.batches for i in batch] == [f"c{n}" for n in range(1, 61) if n not in long]
    assert tally.refused == {"longer than a server on the way takes, so it was not sent": [20, 41]}
    assert (tally.lines, tally.kept) == (60, 58)


def test_an_answer_that_is_broken_on_the_way(calls):
    broken = httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=httpx.ByteStream(b"no gzip"))
    with pytest.raises(Stopped, match="its answer can't be read"):
        send(calls(line(1)), lambda r: broken)


@pytest.mark.parametrize("key", ["dk_\u201csecret\u201d", "dk_secret\nX: y", "dk_secret\x00"])
def test_a_key_that_no_header_can_hold_is_not_shown(calls, key):
    with pytest.raises(Stopped, match="Copy it again") as e:
        send_file(calls(line(1)), "https://d.example.com", key, [].append)
    assert "secret" not in str(e.value)


@pytest.mark.parametrize(
    "url", ["https://[", "https://d.example.com:x", "https://xn--/", "https://" + "a" * 70 + ".com"]
)
def test_an_address_that_no_server_can_have(calls, url):
    with pytest.raises(Stopped, match=r"no address|can't be reached"):
        send_file(calls(line(1)), url, "dk", [].append)


def test_files_as_windows_writes_them(calls, tmp_path):
    server = Distill()
    send(calls(line(1), line(2), start=b"\xef\xbb\xbf", end=b"\r\n"), Bom(server))
    assert server.batches == [["c1", "c2"]]
    utf16 = tmp_path / "u.jsonl"
    utf16.write_text(json.dumps(line(1)), encoding="utf-16")
    with pytest.raises(Stopped, match="PowerShell"):
        send(utf16, server)


class Bom:
    """The server forgives a mark at the beginning of a line; the stand-in's `json.loads` doesn't."""

    def __init__(self, server):
        self.server = server

    def __call__(self, request):
        content = request.content.replace(b"\xef\xbb\xbf", b"")
        return self.server(httpx.Request("POST", request.url, headers=request.headers, content=content))
