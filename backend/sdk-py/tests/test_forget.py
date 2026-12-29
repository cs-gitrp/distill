"""A deletion is the one thing that is never lost in silence."""

import httpx
import pytest
from distill_sdk import Distill, Fallback, NotForgotten
from distill_sdk import forget as forgetting

DONE = (200, {}, b'{"removed": 3}')


@pytest.fixture(autouse=True)
def soon(monkeypatch):
    assert forgetting.PAUSES_S == (0.5, 2.0)
    monkeypatch.setattr(forgetting, "PAUSES_S", (0.01, 0.02))


def test_it_says_how_many_records_are_gone(serve):
    server = serve(lambda *_: DONE)
    distill = Distill(f"{server.url}/v1", "dk_secret")
    assert distill.forget(user=7) == distill.forget(conversation=" chat 1 ") == distill.forget(source="ré/1") == 3
    assert [httpx.Response(200, content=body).json() for _, _, body in server.asked] == [
        {"kind": "user", "id": "7"},
        {"kind": "conversation", "id": "chat%201"},
        {"kind": "source", "id": "r%C3%A9%2F1"},
    ]
    assert {path for path, _, _ in server.asked} == {"/v1/forget"}
    assert server.asked[0][1]["Authorization"] == "Bearer dk_secret"


def test_the_id_is_spelled_as_the_run_spelled_it(serve):
    server = serve(lambda *_: DONE)
    distill = Distill(server.url, "dk")
    for odd in (7, "a b", " ünï,%20/", "none", "half \ud83d", "x" * 300):
        distill.forget(user=odd)
        said = distill.run("t", user=odd, conversation="c", sources=[]).headers["X-Distill-User"]
        assert httpx.Response(200, content=server.asked[-1][2]).json()["id"] == said


@pytest.mark.parametrize(
    "about",
    [
        {},
        {"user": None},
        {"user": 1, "conversation": 2},
        {"user": "  "},
        {"user": object()},
        {"source": ["a", "b"]},
        {"user": True},
    ],
)
def test_what_names_nobody_is_a_mistake_in_the_app(server, about):
    with pytest.raises(TypeError):
        Distill(server.url, "dk").forget(**about)
    assert not server.asked


def test_after_trouble_it_asks_again(serve):
    server = serve(lambda _, n: [None, (503, {}, b"busy"), DONE][n - 1])
    assert Distill(server.url, "dk").forget(user="a") == 3
    assert len(server.asked) == 3


@pytest.mark.parametrize(
    ("answer", "times", "why"),
    [
        (None, 3, "RemoteProtocolError"),
        ((503, {}, b"no store"), 3, "503: no store"),
        ((429, {}, b""), 3, "429"),
        ((401, {}, b"Unknown Distill key."), 1, "401: Unknown Distill key."),
        ((200, {}, b"<html>Sign in"), 1, "in Distill's place"),
        ((200, {}, b"[]"), 1, "in Distill's place"),
        ((302, {"Location": "https://evil.org/v1/forget"}, b""), 1, "302"),
        ((302, {"Location": "https://["}, b""), 1, "302"),
    ],
)
def test_it_raises_when_nobody_said_that_it_happened(serve, answer, times, why):
    server = serve(lambda *_: answer)
    distill = Distill(server.url, "dk_secret", fallback=Fallback("https://api.example.com/v1", "sk"))
    with pytest.raises(NotForgotten, match=why) as e:
        distill.forget(user="asha")
    assert len(server.asked) == times
    assert "asha" not in str(e.value) and "dk_secret" not in str(e.value)


def test_an_http_address_that_is_https_by_now(monkeypatch):
    seen = []

    def answer(request):
        seen.append(str(request.url))
        if request.url.scheme == "http":
            return httpx.Response(301, headers={"Location": "https://distill.example.com/v1/forget"})
        return httpx.Response(200, json={"removed": 1})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **k: real(**k, transport=httpx.MockTransport(answer)))
    assert Distill("http://distill.example.com", "dk").forget(user="a") == 1
    assert seen == ["http://distill.example.com/v1/forget", "https://distill.example.com/v1/forget"]
