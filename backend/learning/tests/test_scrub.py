import itertools
import json
import random
import re

import pytest
from distill_core.events import CaptureEvent, Keep
from distill_core.store import TraceStore
from distill_learning.names import ROLES, NameFinder, is_role, windows
from distill_learning.pii_rules import find
from distill_learning.scrub import Scrubber
from distill_learning.stand_ins import StandIns

PEOPLE = ["Asha Kulkarni", "Rohan", "आशा कुलकर्णी", "priya das"]
KEY = b"k" * 32


def names(text):
    return [m.span() for p in PEOPLE for m in re.finditer(re.escape(p), text)]


def request(*messages, **more):
    return json.dumps({"model": "m", "messages": list(messages), **more}).encode()


def user(content):
    return {"role": "user", "content": content}


def reply(content="ok", **more):
    return json.dumps({"choices": [{"message": {"content": content, **more}, "finish_reason": "stop"}]}).encode()


def stream(*deltas, finish="stop"):
    chunks = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


def run(req, rep=None, run_id="run1", key=KEY):
    out = Scrubber(names, key)(run_id, req, rep or reply())
    assert out is not None
    return out


def everything(out):
    return "".join(s.display + s.train for s in out)


def content(side):
    return json.loads(side.train)["messages"][-1]["content"]


def test_details_become_tags_for_people_and_stand_ins_for_training():
    asked, answered = run(request(user("I'm Asha Kulkarni, call 98765 43210")), reply("Noted, Asha Kulkarni."))
    shown = json.loads(asked.display)["messages"][0]["content"]
    assert re.fullmatch(r"I'm <PERSON_\w{4}>, call <PHONE_\w{4}>", shown)
    assert asked.tags == ("PERSON", "PHONE")
    stand_in = re.fullmatch(r"I'm (\w+ \w+), call 1\d{4} \d{5}", content(asked))[1]
    assert json.loads(answered.train)["choices"][0]["message"]["content"] == f"Noted, {stand_in}."


def test_one_person_keeps_one_stand_in_within_a_run_only():
    body = request(user("Asha Kulkarni called. asha@example.org"))
    assert run(body)[0] == run(body)[0]
    assert run(body)[0].train != run(body, run_id="run2")[0].train
    assert run(body)[0].train != run(body, key=b"other" * 8)[0].train


def test_a_name_found_once_is_hidden_everywhere():
    out = run(request(user("Asha Kulkarni wrote to us.")), reply("Kulkarni asked for a refund; Asha is waiting."))
    assert "Asha" not in everything(out) and "Kulkarni" not in everything(out)


def test_a_detail_split_across_stream_pieces_is_seen_whole():
    out = run(
        request(user("hi")),
        stream({"role": "assistant", "content": "Call 98765"}, {"content": " 432"}, {"content": "10"}),
    )
    assert "PHONE" in out[1].tags and "43210" not in everything(out)


def test_tool_calls_are_read_as_data():
    inner = {"id": "9876543210", "type": "Rohan", "to": {"name": "Zed Q", "pan": "ABCPD1234E"}, "n": 9876543210}
    call = {"id": "c1", "type": "function", "function": {"name": "send_sms", "arguments": json.dumps(inner)}}
    result = {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"note": "आशा कुलकर्णी"})}  # \\u escapes
    first = {"index": 0, "id": "c2", "function": {"name": "send_sms", "arguments": '{"to": "Ro'}}
    second = {"index": 0, "function": {"arguments": 'han"}'}}
    out = run(
        request(user("go"), {"role": "assistant", "tool_calls": [call]}, result),
        stream({"tool_calls": [first]}, {"tool_calls": [second]}, finish="tool_calls"),
    )
    text = everything(out)
    for original in ("9876543210", "Rohan", "Zed", "ABCPD1234E", "आशा", "\\u0906"):
        assert original not in text
    kept = json.loads(out[0].train)["messages"]
    assert kept[1]["tool_calls"][0]["function"]["name"] == "send_sms" and kept[2]["tool_call_id"] == "c1"
    assert isinstance(json.loads(kept[1]["tool_calls"][0]["function"]["arguments"])["n"], int)
    assert json.loads(out[1].train)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "send_sms"


def test_secrets_pictures_and_unknown_fields_are_dropped():
    parts = [
        {"type": "text", "text": "password: hunter2"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    out = run(request(user(parts), user="asha@example.org", metadata={"who": "Asha"}, brand_new="Asha"))
    text = everything(out)
    assert not any(x in text for x in ("hunter2", "AAAA", "example.org", "Asha", "metadata", "brand_new"))
    assert "[removed]" in out[0].train


def broken(text):
    raise RuntimeError(text)


@pytest.mark.parametrize(
    ("req", "rep", "finder"),
    [
        (b"not json", reply(), names),
        (request(), reply(), names),
        (request(user({"odd": 1})), reply(), names),
        (request(user("hi")), b"", names),
        (request(user("hi")), b'{"error": "x"}', names),
        (request(user("hi")), stream({"content": "cut"}, finish=None), names),
        (request(user("hi")), b'data: {"error": {}}\n\n', names),
        (request(user("hi")), b"\xff\xfe", names),
        (request(user("Asha Kulkarni")), reply(), broken),
    ],
)
def test_anything_unclear_is_not_kept(req, rep, finder, caplog):
    assert Scrubber(finder, KEY)("r", req, rep) is None
    assert "Asha" not in caplog.text


def test_stand_ins_are_never_a_usable_detail():
    originals = {
        "PHONE": ["9876543210", "+91 98765 43210", "०९८७६५४३२१०", "098-765-4321"],
        "AADHAAR": ["2363 1234 5678"], "CARD": ["4111-1111-1111-1111"], "PAN": ["ABCPD1234E", "abcpd1234e"],
        "GSTIN": ["27ABCPD1234E1Z5"], "VEHICLE": ["MH 12 AB 1234"],
    }  # fmt: skip
    for n in range(300):
        s = StandIns(KEY, f"run{n}")
        for kind, values in originals.items():
            for v in values:
                new = s.value(kind, v)
                assert len(new) == len(v) and new != v
                assert not [f for f in find(new) if f.kind == kind], (kind, v, new)


@pytest.mark.parametrize("piece", ["", " ", "9", "98-", "AB", "a.", "१२"])
def test_leftover_pieces_of_overlapping_finds_are_replaced_too(piece):
    for kind in ("PHONE", "AADHAAR", "CARD", "PAN", "GSTIN", "IFSC", "VEHICLE", "PASSPORT", "PERSON", "UPI", "EMAIL"):
        assert StandIns(KEY, "r").value(kind, piece) is not None


def test_a_person_never_stands_in_for_themselves():
    r = random.Random(1)
    for n in range(300):
        name = r.choice(["Kabir", "Isha Jain", "आकाश जैन", "KIRAN", "K. Shetty"])
        new = StandIns(KEY, f"r{n}").value("PERSON", name)
        assert not {w for w in name.split() if len(w) > 2} & set(new.split())


def test_long_text_is_read_in_overlapping_pieces():
    text = " ".join(f"word{i}" for i in range(400)) + "x" * 2000
    pieces = windows(text)
    assert all(text[at : at + len(p)] == p and len(p) <= 600 for at, p in pieces)
    covered = {i for at, p in pieces for i in range(at, at + len(p))}
    assert covered == set(range(len(text)))
    for (a, p), (b, _) in itertools.pairwise(pieces):
        assert b > a and a + len(p) - b >= 90


class Model:
    calls = 0

    def predict_entities(self, text, labels, threshold):
        self.calls += 1
        return [{"start": m.start(), "end": m.end()} for m in re.finditer("Rohan", text)]


def test_name_finder_maps_positions_back_and_remembers():
    model = Model()
    finder = NameFinder(model)
    text = "a b " * 300 + "Rohan" + " c d" * 300
    assert finder(text) == [(1200, 1205)] == finder(text)
    assert model.calls == len(windows(text))


def test_no_planted_detail_reaches_the_disk(tmp_path):
    canaries = ["Asha Kulkarni", "9876543210", "asha.k@example.org", "ABCPD1234E", "hunter2secret", "आशा कुलकर्णी"]
    store = TraceStore(tmp_path / "t.duckdb", Scrubber(names, KEY), clock=lambda: 1000.0)
    text = "Asha Kulkarni 9876543210 asha.k@example.org ABCPD1234E password: hunter2secret आशा कुलकर्णी"
    values = {
        "tenant": "t", "app": "a", "at": 1000.0, "endpoint": "chat/completions", "model": "m", "route": "original",
        "status": 200, "streamed": True, "completed": True, "total_ms": 1.0, "upstream_ms": 1.0, "overhead_ms": 0.1,
        "first_byte_ms": 1.0, "keep": Keep.CONTENT, "request_body": request(user(text)),
        "response_body": stream(*({"content": c} for c in text)),
    }  # fmt: skip
    store.write([CaptureEvent(request_id=f"r{i}", **values) for i in range(5)])
    assert len(store.training_rows("t")) == 5
    store.close()
    disk = b"".join(f.read_bytes() for f in tmp_path.iterdir())
    for c in canaries:
        assert c.encode() not in disk and json.dumps(c).strip('"').encode() not in disk


class Eager:
    """A name model that, like the real one, takes every word for a person as a name."""

    def predict_entities(self, text, labels, threshold):
        found = re.finditer(r"\b(?:[Yy]ou|users?|[Aa]ssistant|staff|Asha Kulkarni)\b", text)
        return [{"start": m.start(), "end": m.end()} for m in found]


def test_an_apps_own_words_survive_while_the_name_in_them_does_not():
    said = "You answer the user's questions. Assistant: ask the staff.\nuser: I'm Asha Kulkarni"
    asked, _ = Scrubber(NameFinder(Eager()), KEY)("r", request(user(said)), reply())
    assert content(asked).startswith("You answer the user's questions. Assistant: ask the staff.\nuser: I'm ")
    assert "Asha" not in everything((asked,)) and asked.tags == ("PERSON",)


@pytest.mark.parametrize("text", ["You", "user's", "the users", "Customers and staff", "आप", "you’re"])
def test_words_for_people_in_general(text):
    assert is_role(text)


@pytest.mark.parametrize("text", ["Asha", "user Asha", "Dr. Rao", "manager ravi", "the Khans", "आशा", "", "42"])
def test_anything_with_more_in_it_is_still_a_name(text):
    assert not is_role(text)


def test_no_name_we_know_of_is_on_the_list():
    from distill_evals.pii_set import FIRST, LAST, NAGARI

    names = {w.casefold() for lists in (FIRST, LAST) for half in lists.values() for w in half}
    names |= {w for half in NAGARI.values() for full in half for w in full.split()}
    assert not names & ROLES
