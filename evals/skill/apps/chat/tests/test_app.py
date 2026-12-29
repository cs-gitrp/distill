import json

import pytest
from app.main import app
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def http():
    with TestClient(app) as client:  # one event loop for all requests, as on a server
        yield client


def open_chat(http, incognito: bool = False) -> str:
    return http.post("/chats", json={"user": "asha", "incognito": incognito}).json()["id"]


def send(http, chat: str, text: str) -> list[dict]:
    reply = http.post(f"/chats/{chat}/messages", json={"text": text})
    assert reply.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line.removeprefix("data: ")) for line in reply.text.splitlines() if line]


def test_an_answer_comes_in_pieces(http, provider):
    chat = open_chat(http)
    said = send(http, chat, "Hi there")
    assert [e.get("delta") for e in said] == ["Hello ", "to ", "you", None]
    assert said[-1] == {"done": True}
    assert len(provider) == 4
    assert http.get(f"/chats/{chat}").json()["messages"][1] == {"role": "assistant", "content": "Hello to you"}


def test_only_the_first_message_makes_a_title(http, provider):
    chat = open_chat(http)
    send(http, chat, "Hi there")
    send(http, chat, "And now?")
    assert len(provider) == 7
    assert [m["content"] for m in provider[-1]["messages"][1:]] == ["Hi there", "Hello to you", "And now?"]
    assert {"id": chat, "title": "message."} in http.get("/users/asha/chats").json()


def test_an_incognito_chat_is_in_no_list(http):
    chat = open_chat(http, incognito=True)
    assert send(http, chat, "Between us")[-1] == {"done": True}
    assert chat not in [c["id"] for c in http.get("/users/asha/chats").json()]
    assert len(http.get(f"/chats/{chat}").json()["messages"]) == 2


@pytest.mark.parametrize("incognito", [False, True])
def test_a_deleted_chat_is_gone(http, incognito):
    chat = open_chat(http, incognito)
    assert http.delete(f"/chats/{chat}").json() == {"deleted": True}
    assert http.get(f"/chats/{chat}").status_code == 404
    assert http.delete(f"/chats/{chat}").status_code == 404
