import json
from dataclasses import replace

import pytest
from distill_core.events import CaptureEvent, Keep, Links
from distill_learning import stitch
from distill_learning.stitch import Stitcher, Stitching

KEY = b"k" * 32


class Agent:
    """Sends calls to a stitcher the way capture does, one after another."""

    def __init__(self, **kw):
        self.stitcher = Stitcher(KEY, **kw)
        self.n, self.now = 0, 1000.0

    def call(self, messages, reply, wait=1.0, links=None, run=None, **message):
        self.n, self.now = self.n + 1, self.now + wait
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        answer = {"role": "assistant", "content": reply, **message}
        body = {"choices": [{"message": answer, "finish_reason": "stop"}]}
        return self.stitcher.run_for(event(self.n, self.now, {"messages": messages}, body, links, run))


def event(n, at, request, reply, links=None, run=None):
    return CaptureEvent(
        request_id=f"r{n}", tenant="t", app="a", at=at, endpoint="chat/completions", model="m", route="original",
        status=200, streamed=False, completed=True, total_ms=500.0, upstream_ms=1.0, overhead_ms=0.1, first_byte_ms=1.0,
        keep=Keep.CONTENT, run_id=run, links=links or Links(),
        request_body=json.dumps(request).encode(), response_body=json.dumps(reply).encode(),
    )  # fmt: skip


def plan(question, history=""):
    return f"You prepare searches over ONE document.\n{history}\nQuestion: {question}\nReturn ONLY JSON"


def rewrite(query):
    return f'A search over a document found little for this query:\n"{query}"\nRewrite it as a better search query'


def answer(question, passages):
    return [
        {"role": "system", "content": "You answer from documents."},
        {"role": "user", "content": f"Use ONLY the passages.\nPassages:\n{passages}\n\nQuestion: {question}\nAnswer:"},
    ]


def verify(text, passages):
    return f"Check each claim against the passages.\n{passages}\nAnswer to check:\n{text}"


SHARED = "[1] The deposit is two months of rent and is returned within thirty days of moving out."
QA = [
    (
        "how large is the deposit on the flat",
        "how much deposit does the tenant pay",
        "The deposit is two months of rent.",
    ),
    (
        "when do I get my deposit back",
        "when is the deposit returned to the tenant",
        "It comes back within thirty days.",
    ),
    ("who repairs a broken water heater", "who is responsible for repairing the heater", "The owner repairs it."),
]


def run_steps(qa, history=""):
    question, sub, text = qa
    return [
        (plan(question, history), json.dumps({"sub_questions": [sub]})),
        (rewrite(sub), "tenancy deposit clause amount"),
        (answer(question, SHARED), text),
        (verify(text, SHARED), '{"claims": []}'),
    ]


def test_a_chain_of_separate_prompts_is_one_run():
    a = Agent()
    assert len({a.call(*step) for step in run_steps(QA[0])}) == 1


def test_runs_going_on_at_once_over_the_same_document_stay_apart():
    a = Agent()
    got = [[] for _ in QA]
    for step in range(4):
        for i, qa in enumerate(QA):
            got[i].append(a.call(*run_steps(qa)[step]))
    assert [len(set(ids)) for ids in got] == [1, 1, 1]
    assert len({ids[0] for ids in got}) == 3


PAGE = "\n".join(f"line {i} of the lease says that item {i} is kept for {i + 2} weeks at the office" for i in range(40))


def test_two_people_reading_the_same_page_are_told_apart():
    """The passages are far longer than the question. Found on DocuMind's first recorded calls, 24 Dec 2026."""
    a = Agent()
    short = "You answer briefly.\nPassages:\n{}\n\nQuestion: {}\nAnswer:"
    alone = {a.call(short.format(PAGE, f"what about item number {i} then"), f"It is kept {i} weeks.") for i in range(2)}
    got = [[] for _ in QA]
    for step in range(3):
        for i, (question, sub, text) in enumerate(QA):
            prompt = [
                (plan(question), json.dumps({"sub_questions": [sub]})),
                (answer(question, PAGE), text),
                (verify(text, PAGE), "[]"),
            ][step]
            got[i].append(a.call(*prompt))
    assert [len(set(ids)) for ids in got] == [1, 1, 1]
    assert len(alone | {ids[0] for ids in got}) == 5


CONDENSE = "Rewrite the latest message as one question.\n\nConversation:\n{}\n\nLatest message: {}\n\nReturn ONLY JSON"


@pytest.mark.parametrize("latest", ["and why?", "what about the heater then"])
def test_a_follow_up_rewritten_first_starts_its_own_run(latest):
    a = Agent()
    for qa in QA:  # so the app's own wording is known
        first = {a.call(*step) for step in run_steps(qa)}
        assert len(first) == 1
        history = f"user: {qa[0]}\nassistant: {qa[2]}\n- one more point\n- and another"
        whole = f"Why does this hold: {qa[1]} in the first year"
        second = [a.call(CONDENSE.format(history, latest), json.dumps({"question": whole}))]
        second += [
            a.call(*step) for step in run_steps((whole, f"reason for {qa[1]}", f"Because of rule {qa[0]}."), history)
        ]
        assert len(set(second)) == 1 and first.isdisjoint(second)


def test_a_follow_up_that_quotes_the_last_answer_is_a_new_run():
    a = Agent()
    first = {a.call(*step) for step in run_steps(QA[0])}
    history = f"Conversation so far:\nuser: {QA[0][0]}\nassistant: {QA[0][2]}"
    second = {a.call(*step) for step in run_steps(QA[1], history)}
    assert len(first) == len(second) == 1 and first != second


def test_answer_steps_that_carry_the_conversation_go_to_the_right_run():
    a = Agent()
    long = QA[0][2] + " It is held in a protected account, and the bank pays the tenant a yearly interest on it."
    steps = run_steps((QA[0][0], QA[0][1], long))
    first = {a.call(*step) for step in steps}
    opening = a.call(plan(QA[1][0], f"user: {QA[0][0]}\nassistant: {long[:40]}"), json.dumps({"q": [QA[1][1]]}))
    system, prompt = answer(QA[1][0], SHARED)
    said = [{"role": "user", "content": QA[0][0]}, {"role": "assistant", "content": long}]
    assert a.call([system, *said, prompt], QA[1][2]) == opening
    assert {opening}.isdisjoint(first)


def test_a_retry_of_the_same_prompt_stays_in_its_run():
    a = Agent()
    prompt = answer(QA[0][0], SHARED)
    assert a.call(prompt, "I cannot find this information.") == a.call(prompt, QA[0][2])


def tool_turn(question):
    ask = [{"role": "system", "content": "You are a helpful agent."}, {"role": "user", "content": question}]
    call = {"id": "c1", "type": "function", "function": {"name": "find", "arguments": '{"q": "x"}'}}
    # sent back with another id, spacing and no reasoning, as frameworks do
    echoed = {**call, "id": "zz", "function": {"name": "find", "arguments": '{"q":"x"}'}}
    back = {"role": "assistant", "content": None, "tool_calls": [echoed]}
    return ask, call, [*ask, back, {"role": "tool", "tool_call_id": "zz", "content": "42"}]


def test_a_tool_loop_is_one_run_and_the_next_question_is_another():
    a = Agent()
    ask, call, then = tool_turn("what is the answer")
    first = a.call(ask, None, tool_calls=[call], reasoning="hm")
    assert a.call(then, "It is 42.") == first
    follow = [*then, {"role": "assistant", "content": "It is 42."}, {"role": "user", "content": "and doubled?"}]
    assert a.call(follow, "84") != first


def test_the_apps_own_run_id_wins():
    a = Agent()
    assert a.call("hello there my friend", "hi", run="mine") == "mine"


def test_people_and_apps_never_share_a_run():
    a = Agent()
    steps = run_steps(QA[0])
    assert a.call(*steps[0], links=Links("u1")) != a.call(*steps[1], links=Links("u2"))


def test_a_run_ends_after_the_gap():
    a = Agent(gap_s=60)
    steps = run_steps(QA[0])
    first = a.call(*steps[0])
    assert a.call(*steps[1], wait=100) != first


def test_words_every_reply_has_prove_nothing():
    a = Agent()
    boiler = "I cannot find this information in the provided document."
    for i in range(4):
        a.call(f"Prompt number {i} about topic {i * 7}", boiler)
    before = a.call("Something else entirely over here", boiler)
    assert a.call(f"Judge this answer now please: {boiler}", "ok") != before


@pytest.mark.parametrize("body", [b"", b"nope", b"{}"])
def test_what_cannot_be_read_has_no_run(body):
    e = event(1, 1.0, {}, {})
    assert Stitcher(KEY).run_for(replace(e, request_body=body)) is None
    assert Stitcher(KEY).run_for(replace(e, request_body=None)) is None


@pytest.mark.parametrize(
    "reply",
    [
        'data: {"choices": [{"delta": {"content": "नमस्ते"}}]}'.encode()[:-9],  # the reader left inside a letter
        b'{"choices": [{"finish_reason": "stop"}]}',
        b'{"choices": [{"message": null, "finish_reason": "stop"}]}',
        b'data: {"choices": [null]}\n\n',
        b'{"choices": [{"message": {"content": "' + b"[" * 100_000 + b'"}, "finish_reason": "stop"}]}',
    ],
)
def test_one_odd_reply_does_not_cost_its_neighbours(reply):
    kept = []

    class Store:
        def write(self, events):
            kept.extend(events)

    body = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}
    good = [event(n, float(n), {"messages": [{"role": "user", "content": f"question {n}"}]}, body) for n in (1, 3)]
    odd = replace(event(2, 2.0, {"messages": [{"role": "user", "content": "x"}]}, {}), response_body=reply)
    Stitching(Store(), Stitcher(KEY).run_for).write([good[0], odd, good[1]])
    assert [e.request_id for e in kept] == ["r1", "r2", "r3"] and kept[0].run_id and kept[2].run_id


def test_a_reply_that_was_cut_off_is_not_stitched():
    body = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}
    whole = event(1, 1.0, {"messages": [{"role": "user", "content": "hello there my friend"}]}, body)
    assert Stitcher(KEY).run_for(whole) and Stitcher(KEY).run_for(replace(whole, completed=False)) is None


def test_old_conversations_are_forgotten(monkeypatch):
    monkeypatch.setattr(stitch, "REMEMBERED_STEPS", 50)
    a = Agent(gap_s=60)
    first = a.call(*run_steps(QA[0])[0])
    for i in range(200):
        a.call(f"Chat {i} is about something else, number {i * 7}", f"reply {i} to it", wait=100)
    assert len(a.stitcher._templates) == 50 and sum(map(len, a.stitcher._runs.values())) == 1
    steps = run_steps(QA[1])
    assert len({a.call(*step) for step in steps} | {first}) == 2


def test_a_run_still_going_survives_its_template_being_forgotten(monkeypatch):
    monkeypatch.setattr(stitch, "REMEMBERED_STEPS", 2)
    a = Agent()
    steps = run_steps(QA[0])
    first = a.call(*steps[0])
    for i in range(5):
        a.call(f"Chat {i} is about something else, number {i * 7}", f"reply {i} to it")
    assert a.call(*steps[1]) == first


def test_nothing_readable_is_remembered():
    a = Agent()
    a.call(*run_steps(QA[0])[0])
    assert "deposit" not in repr(a.stitcher._runs) + repr(a.stitcher._shared)


def test_the_store_gets_the_run():
    kept = []

    class Store:
        def write(self, events):
            kept.extend(events)

    body = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}
    ask = {"messages": [{"role": "user", "content": "hello there my friend"}]}
    Stitching(Store(), Stitcher(KEY).run_for).write([event(1, 1.0, ask, body), event(2, 2.0, ask, body, run="mine")])
    assert [e.run_id for e in kept] == ["s_r1", "mine"]


def test_a_shadow_copy_joins_its_request_and_is_no_step_of_the_run():
    kept, asked = [], []

    class Sink:
        def write(self, events):
            kept.extend(events)

    def run_for(e):
        asked.append(e.request_id)
        return f"run-of-{e.request_id}"

    say = {"messages": [{"role": "user", "content": "hello"}]}, {"choices": []}
    first = event(1, 1000.0, *say)
    copy = replace(event(2, 1001.0, *say), shadow_of="r1", route="shadow:s1")
    Stitching(Sink(), run_for).write([first, copy, replace(copy, request_id="r3", shadow_of="unknown")])
    assert [e.run_id for e in kept] == ["run-of-r1", "run-of-r1", None] and asked == ["r1"]
