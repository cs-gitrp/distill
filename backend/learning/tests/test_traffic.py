import json
import random
import threading
import time

from distill_learning import traffic
from distill_learning.pii_rules import find
from distill_learning.traffic import Conversation, Source, drive, passages, read_messages, write

SOURCES = [Source(f"d{i}", f"Guide {i}", (f"Prose about topic {i}.",)) for i in range(3)]


def writer(prompt: str) -> str:
    wanted = int(prompt.split("Write their ")[1].split()[0])
    tag = random.Random(hash(prompt) ^ threading.get_ident() ^ time.perf_counter_ns()).random()
    return "Sure:\n" + json.dumps({"messages": [f"What about {tag} and {i}?" for i in range(wanted)]})


def test_every_kind_gets_its_number_of_messages_and_a_mode():
    made = write(writer, SOURCES, 120, 1, {"agent": 3, "auto": 1})
    assert len(made) == 120
    assert all(len(c.messages) == traffic.KINDS[c.kind][1] for c in made)
    assert {c.mode for c in made} == {"agent", "auto"} and {c.source for c in made} == {"d0", "d1", "d2"}
    assert len({c.id for c in made}) == 120


def test_unusable_replies_and_repeats_are_dropped():
    assert write(lambda _: "I can't do that", SOURCES, 10, 1, {"agent": 1}) == []
    same = write(lambda p: '{"messages": ["What is the limit?"]}', SOURCES, 30, 1, {"agent": 1}, planted_share=0)
    assert len(same) == 1

    def broken(_: str) -> str:
        raise RuntimeError("the model is down")

    assert write(broken, SOURCES, 5, 1, {"agent": 1}) == []


def test_messages_must_be_what_was_asked_for():
    assert read_messages('{"messages": ["What is a  deductible?"]}', 1) == ["What is a deductible?"]
    for bad in (
        "",
        "{}",
        '{"messages": "What?"}',
        '{"messages": ["one question?", "two questions?"]}',
        '{"messages": [3]}',
        '{"messages": ["What does the passage say?"]}',
        '{"messages": ["' + "a" * 501 + '"]}',
    ):
        assert read_messages(bad, 1) == []


def test_planted_details_are_in_the_first_message_and_valid():
    made = write(writer, SOURCES, 60, 2, {"agent": 1}, planted_share=1.0)
    for c in made:
        assert len(c.planted) == 3 and c.planted[0][0] == "PERSON"
        assert all(value in c.messages[0] for _, value in c.planted)
        found = {c.messages[0][s.start : s.end] for s in find(c.messages[0])}
        for kind, value in c.planted[1:]:
            if kind in ("PAN", "AADHAAR", "CARD"):  # the check digits are right
                assert any(value in f for f in found), (kind, value, found)


def test_people_talk_at_the_same_time_and_keep_their_session():
    made = [Conversation(f"c{i}", "d0", "p0", "follow", "English", "agent", ("a", "b", "c")) for i in range(6)]
    together, most, lock, sessions = 0, 0, threading.Lock(), []

    def ask(c, message, session):
        nonlocal together, most
        with lock:
            together += 1
            most = max(most, together)
            sessions.append((c.id, message, session))
        time.sleep(0.02)
        with lock:
            together -= 1
        return "fine", f"s-{c.id}"

    done = drive(made, ask, people=3)
    assert len(done) == 18 and not any(d.error for d in done) and most == 3
    assert all(s == (None if m == "a" else f"s-{c}") for c, m, s in sessions)


def test_a_failed_answer_ends_only_its_conversation():
    made = [Conversation(f"c{i}", "d0", "p0", "follow", "English", "agent", ("a", "b")) for i in range(4)]

    def ask(c, message, session):
        if c.id == "c1":
            raise TimeoutError("too slow")
        return "fine", "s"

    done = drive(made, ask, people=2)
    assert len(done) == 7 and [d.error for d in done if d.conversation == "c1"] == ["TimeoutError: too slow"]


def test_nobody_starts_after_the_time_is_up():
    made = [Conversation("c", "d0", "p0", "lookup", "English", "agent", ("a",))]
    assert drive(made, lambda *a: ("fine", "s"), 2, until=time.monotonic() - 1) == []


def test_passages_leave_out_contents_pages_and_tables():
    prose = "A taxpayer may deduct the cost of travel away from home. " * 60
    assert len(passages(prose)) >= 1
    assert passages("1,204 33.5 88 19% 4 " * 400) == () and passages("Contents ..... 4 Scope ..... 9 " * 100) == ()
