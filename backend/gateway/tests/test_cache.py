"""What the cache takes for the same request, whose answers it gives to whom, and what it forgets."""

import json

import pytest
from distill_core.codes import Coder
from distill_core.events import Keep, Links
from distill_gateway import config
from distill_gateway.cache import GONE, Cache
from distill_gateway.config import App, Reuse, from_env

SAID = {"x-distill-user": "asha", "x-distill-conversation": "c1", "x-distill-sources": "d1"}
LINKS = Links("asha", "c1", ("d1", "d2"))
TOOL = {"type": "function", "function": {"name": "cancel", "parameters": {"type": "object", "properties": {}}}}
BODY = {
    "model": "big",
    "temperature": 0,
    "messages": [{"role": "system", "content": "Be short."}, {"role": "user", "content": "How do I pay?"}],
}


def app(tenant="t", name="web", url="http://up/v1", explicit=True, task="faq", **terms):
    return App(tenant, name, url, "k", Keep.CONTENT, explicit, {task: Reuse(**terms)})


def said_by_model(text="By card.", finish="stop", **more):
    message = {"role": "assistant", "content": text} | more
    choice = {"index": 0, "message": message, "finish_reason": finish}
    return json.dumps({"id": "x", "choices": [choice], "usage": {"total_tokens": 9}}).encode()


class Desk:
    """A cache with a clock the test can turn."""

    def __init__(self, **limits):
        self.time = 1_000.0
        self.cache = Cache(Coder(b"k" * 32), now=lambda: self.time, **limits)

    def ask(self, body=None, of=None, task="faq", said=None, keep=Keep.CONTENT, links=LINKS, at=None, **changes):
        raw = body if isinstance(body, bytes) else json.dumps((body or BODY) | changes).encode()
        when = self.time if at is None else at
        return self.cache.ask(of or app(), task, SAID | (said or {}), keep, links, raw, when)

    def learn(self, reply=None, **asked):
        question = self.ask(**asked)
        self.cache.keep(question, said_by_model() if reply is None else reply, False, bool)
        return question

    def finds(self, **asked):
        question = self.ask(**asked)
        found = question and self.cache.find(question)
        return json.loads(found)["choices"][0]["message"]["content"] if found else None


@pytest.fixture
def desk():
    return Desk()


def test_the_same_request_gets_the_same_answer(desk):
    assert desk.finds() is None
    desk.learn()
    assert desk.finds() == "By card."
    assert desk.cache.stats() | {"bytes": 0} == {"answers": 1, "bytes": 0, "hits": 1, "misses": 1}


@pytest.mark.parametrize(
    "changes",
    [
        {"stream": True},
        {"stream": False},
        {"stream": True, "stream_options": {"include_usage": True}},
        {"user": "somebody"},
        {"safety_identifier": "x"},
        {"prompt_cache_key": "x"},
    ],
)
def test_how_it_is_sent_is_not_part_of_the_question(desk, changes):
    desk.learn()
    assert desk.finds(**changes) == "By card."


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "bigger"},
        {"temperature": 0.0},  # the same number, but nobody promises that a provider reads it the same way
        {"temperature": 1},
        {"seed": 1},
        {"max_tokens": 10},
        {"response_format": {"type": "json_object"}},
        {"tools": [TOOL]},
        {"reasoning_effort": "low"},
        {"something_new": None},
        {"messages": BODY["messages"][1:]},
        {"messages": [{"role": "system", "content": "Be long."}, BODY["messages"][1]]},
        {"messages": [BODY["messages"][0], {"role": "user", "content": "How do I pay? "}]},
        {"messages": [BODY["messages"][0], {"role": "user", "content": "how do I pay?"}]},
        {"messages": [BODY["messages"][0], {"role": "user", "content": "How do I pay?", "name": "ravi"}]},
        {"messages": [BODY["messages"][0], {"role": "user", "content": [{"type": "text", "text": "How do I pay?"}]}]},
        {"messages": BODY["messages"][::-1]},
    ],
)
def test_everything_else_is(desk, changes):
    desk.learn()
    assert desk.ask(**changes) is not None and desk.finds(**changes) is None


def test_the_order_of_the_fields_does_not_matter_but_the_order_inside_them_does(desk):
    """A model fills in a schema in the order it was written, and a reason after the verdict is another answer."""

    def schema(*names):
        return {"type": "json_schema", "json_schema": {"properties": {n: {"type": "string"} for n in names}}}

    desk.learn(reply=said_by_model("{}"), response_format=schema("why", "verdict"))
    turned = dict(reversed((BODY | {"response_format": schema("why", "verdict")}).items()))
    assert desk.finds(body=turned) == "{}"
    assert desk.finds(response_format=schema("verdict", "why")) is None


@pytest.mark.parametrize(
    "asked",
    [
        {"of": app(tenant="other")},
        {"of": app(name="mobile")},
        {"of": app(url="http://elsewhere/v1")},
        {"of": app(task="help"), "task": "help"},
        {"links": Links("ravi", "c1", ("d1",))},
    ],
)
def test_an_answer_stays_with_its_tenant_app_task_provider_and_person(desk, asked):
    desk.learn()
    assert desk.ask(**asked) is not None and desk.finds(**asked) is None


def test_shared_answers_are_for_everybody_in_the_app_but_no_further(desk):
    everybody = app(shared=True)
    desk.learn(of=everybody)
    assert desk.finds(of=everybody, links=Links("ravi", "c9")) == "By card."
    assert desk.finds(of=everybody, links=Links(), said=dict.fromkeys(SAID, "")) is None  # it can't be found again
    assert desk.finds(of=app(shared=True, tenant="other")) is None
    assert desk.finds(of=app()) is None  # nor for an app that has stopped sharing


@pytest.mark.parametrize(
    "asked",
    [
        {"task": None},  # nobody switched it on
        {"task": "help"},
        {"of": App("t", "web", "http://up/v1", "k")},
        {"keep": Keep.OFF},  # private mode, or contradictory headers
        {"links": Links(None, "c1", ("d1",))},  # whose is it?
        {"said": {"x-distill-conversation": ""}},  # a deletion could not find it
        {"said": {"x-distill-sources": ""}},
        {"said": {"x-distill-route": "original"}},
        {"n": 2},
        {"stream": "yes"},  # a provider refuses these, and must get the chance to
        {"stream_options": "yes"},
        {"stream_options": {"include_usage": True}},
        {"response_format": "json"},
        {"tools": [{"type": "web_search"}]},
        {"web_search_options": {"search_context_size": "low"}},
        {"plugins": [{"id": "web"}]},
        {"store": True},
        {"messages": []},
        {"messages": "How do I pay?"},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x/a.png"}}]}]},
        {
            "messages": [
                {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}]}
            ]
        },
        {"messages": ["hi"]},
        {"messages": [{"role": "user", "content": 5}]},
        {"seed": float("inf")},
        {"body": b""},
        {"body": b"[]"},
        {"body": b"null"},
        {"body": b'{"model": "m"'},
        {"body": b'\xff\xfe{"model"'},
        {"body": b'{"messages": [{"role": "user", "content": "a"}], "messages": [{"role": "user", "content": "b"}]}'},
        {"body": b'{"messages": [{"role": "user", "content": "a", "content": "b"}]}'},
        {"body": b'{"messages": ' + b"[" * 40_000 + b"]" * 40_000 + b"}"},
        {"body": b'{"messages": [{"role": "user", "content": "a"}], "seed": ' + b"9" * 5_000 + b"}"},
        {"body": b'{"messages": [{"role": "user", "content": "a"}], "top_p": 1e400}'},
        {"messages": [{"role": "user", "content": "x" * 100_001}]},
    ],
    ids=lambda asked: str(asked)[:60],
)
def test_what_the_cache_stays_out_of(desk, asked):
    assert desk.ask(**asked) is None


def test_who_asks_past_the_cache_gets_rid_of_their_own_answer_but_not_of_everybodys(desk):
    everybody, past = app(shared=True), {"x-distill-route": "original"}
    desk.learn()
    desk.learn(of=everybody)
    assert desk.ask(said=past) is None and desk.ask(of=everybody, said=past) is None
    assert desk.finds() is None and desk.finds(of=everybody) == "By card."


def test_an_answer_that_can_not_be_used_again_is_not_kept(desk):
    for reply in (said_by_model(finish="length"), said_by_model(""), b"<html>", b""):
        desk.learn(reply=reply)
    desk.cache.keep(desk.ask(), said_by_model("Sure! It is 5."), False, lambda text: text.startswith("{"))
    assert desk.cache.stats()["answers"] == 0


def test_whoever_was_promised_token_counts_gets_them(desk):
    """Some providers leave them out of a stream. That stream is good enough for the next one, and nobody else."""
    chunk = {"id": "x", "choices": [{"index": 0, "delta": {"content": "By card."}, "finish_reason": "stop"}]}
    desk.cache.keep(desk.ask(stream=True), f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(), True, bool)
    assert desk.finds(stream=True) == "By card."
    assert desk.finds(stream=True, stream_options={"include_usage": True}) is None and desk.finds() is None


def test_an_answer_is_given_for_its_time_and_not_longer(desk):
    desk.learn(of=app(seconds=60.0))
    desk.time += 59.9
    assert desk.finds(of=app(seconds=60.0)) == "By card."
    desk.time += 0.2  # being asked for did not make it younger
    assert desk.finds(of=app(seconds=60.0)) is None
    assert desk.cache.stats() | {"hits": 0, "misses": 0} == {"answers": 0, "bytes": 0, "hits": 0, "misses": 0}


@pytest.mark.parametrize("jump", [-10.0, 86_400.0 * 365])
def test_after_a_jump_of_the_clock_a_model_is_asked_again(desk, jump):
    desk.learn()
    desk.time += jump
    assert desk.finds() is None
    desk.learn()
    assert desk.finds() == "By card."


def test_what_nobody_asks_for_again_goes_in_time_as_well(desk):
    desk.learn(of=app(seconds=60.0))
    desk.learn(model="other")
    desk.time += 61
    desk.cache.sweep()
    assert desk.cache.stats()["answers"] == 1 and desk.finds(model="other") == "By card."


def test_a_full_cache_forgets_what_was_not_used_for_longest():
    desk = Desk(most=3)
    for n in range(3):
        desk.learn(seed=n)
    assert desk.finds(seed=0)
    desk.learn(seed=3)
    assert [bool(desk.finds(seed=n)) for n in range(4)] == [True, False, True, True]


def test_the_size_has_a_limit_too_and_is_counted_right():
    desk = Desk(most_bytes=20_000)
    for n in range(50):
        desk.learn(reply=said_by_model("x" * (n % 7) * 900), seed=n % 20)
        stats = desk.cache.stats()
        assert stats["bytes"] <= 20_000 and stats["bytes"] == sum(e.size for e in desk.cache._entries.values())
    desk.learn(reply=said_by_model("x" * 30_000))
    assert desk.finds() is None  # too large by itself
    desk.time += 3_600
    desk.cache.sweep()
    assert desk.cache.stats()["bytes"] == 0


@pytest.mark.parametrize(
    ("kind", "code"), [("user", "asha"), ("conversation", "c1"), ("source", "d1"), ("source", "d2")]
)
def test_a_deletion_reaches_what_is_kept_and_what_is_on_its_way(desk, kind, code):
    desk.learn()
    desk.learn(links=Links("ravi", "c7", ("d7",)))
    on_its_way = desk.ask(seed=1)
    desk.cache.forget("other", kind, code)
    assert desk.finds() == "By card."
    desk.cache.forget("t", kind, code)
    desk.cache.keep(on_its_way, said_by_model(), False, bool)
    assert desk.cache.stats()["answers"] == 1  # Ravi's
    desk.time += 1
    assert desk.finds() is None and desk.finds(seed=1) is None


def test_the_two_kinds_of_code_are_not_mixed_up(desk):
    desk.learn()
    desk.cache.forget("t", "conversation", "asha")
    desk.cache.forget("t", "user", "c1")
    assert desk.finds() == "By card."


def test_a_deletion_of_one_asker_leaves_a_newer_answer_of_another(desk):
    """Shared: Asha and Ravi asked the same at once, and Ravi's answer came last."""
    everybody = app(shared=True)
    hers = desk.ask(of=everybody)
    his = desk.ask(of=everybody, links=Links("ravi", "c7"))
    desk.cache.keep(hers, said_by_model("hers"), False, bool)
    desk.cache.keep(his, said_by_model("his"), False, bool)
    desk.cache.forget("t", "user", "asha")
    assert desk.finds(of=everybody, links=Links("ravi", "c7")) == "his"


def test_a_deleted_conversation_stays_out_and_a_person_may_carry_on(desk):
    desk.cache.forget("t", "conversation", "c1")
    assert desk.ask() is None
    desk.cache.forget("t", "user", "ravi")
    assert desk.ask(links=Links("ravi", "c2")) is None  # its first byte came before the deletion
    desk.time += 1
    assert desk.ask(links=Links("ravi", "c2")) is not None


def test_only_so_many_deletions_are_remembered(desk):
    for n in range(GONE + 5):
        desk.cache.forget("t", "conversation", f"old{n}")
    assert len(desk.cache._gone) == GONE
    assert desk.ask(links=Links("asha", f"old{GONE}")) is None


def test_nothing_is_held_on_to_for_a_call_that_is_over(desk):
    for n in range(5):
        desk.ask(seed=n)
    kept = desk.learn()
    assert list(desk.cache._known) == [kept]


def words(text, **more):
    return {"messages": [BODY["messages"][0], {"role": "user", "content": text} | more]}


def test_the_last_message_may_be_worded_differently_where_the_app_says_so(desk):
    loose = app(reworded=True)
    desk.learn(of=loose, **words("How do I cancel my order?"))
    assert desk.finds(of=loose, **words("how can i cancel my order please")) == "By card."
    assert desk.finds(of=loose, **words("How do I cancel my order 7?")) is None
    assert desk.finds(**words("How do I cancel my order?")) is None  # a strict task never sees a loose answer


@pytest.mark.parametrize(
    "changes",
    [
        {"messages": [{"role": "system", "content": "be short"}, BODY["messages"][1]]},
        {"messages": [BODY["messages"][0], BODY["messages"][1], {"role": "assistant", "content": "How do I pay?"}]},
        words("How do I pay", name="ravi"),
        words([{"type": "text", "text": "How do I pay"}]),
        words("How do I pay") | {"tools": [TOOL]},
        words("How do I pay") | {"functions": [{"name": "pay"}]},
    ],
)
def test_only_the_last_message_of_the_user_and_never_near_a_tool(desk, changes):
    loose = app(reworded=True)
    desk.learn(of=loose, **({k: v for k, v in changes.items() if k != "messages"} | words("How do I pay?")))
    assert desk.finds(of=loose, **changes) is None


def test_a_message_that_looks_like_our_own_form_is_not_taken_for_it(desk):
    """Whoever shapes a request must not be able to file an answer under somebody else's question."""
    loose = app(reworded=True, shared=True)
    question = desk.ask(of=loose, **words("How do I cancel my order?"))
    for made_up in ({"plain": "en ? how cancel my order"}, '{"plain": "en ? how cancel my order"}'):
        other = desk.ask(of=loose, **words(made_up))
        assert other is None or other.key != question.key


ROW = {"tenant": "t", "name": "web", "key_env": "K", "upstream": "groq", "upstream_key_env": "G"}


def settings(**row):
    return from_env({"DISTILL_APPS": json.dumps([ROW | row]), "DISTILL_CODE_KEY": "x" * 32, "K": "dk", "G": "g"})


def test_it_is_off_until_a_task_is_named(monkeypatch):
    (strict,) = settings().apps.values()
    assert strict.reuse == {}
    help_with_it = {"minutes": 5, "shared": True, "reworded": True}
    with pytest.raises(ValueError, match="closed until its rules pass"):
        settings(cache={"help": help_with_it})
    monkeypatch.setattr(config, "REWORDED_MAY_BE_USED", True)
    (some,) = settings(cache={"faq": {}, "help": help_with_it}).apps.values()
    assert some.reuse == {"faq": Reuse(3_600.0, False, False), "help": Reuse(300.0, True, True)}


@pytest.mark.parametrize(
    "row",
    [
        {"cache": {"faq": {"minute": 5}}},
        {"cache": {"faq": {"shared": "false"}}},
        {"cache": {"faq": {"reworded": 1}}},
        {"cache": {"faq": {"minutes": 0}}},
        {"cache": {"faq": {"minutes": 1_441}}},
        {"cache": {"faq": {"minutes": True}}},
        {"cache": {"faq": {"minutes": "5"}}},
        {"cache": {"faq": True}},
        {"cache": {"": {}}},
        {"cache": {"faq": {}}, "keep": "off"},
    ],
)
def test_a_setup_that_is_unclear_does_not_start(row):
    with pytest.raises(ValueError, match=r"cache for|nothing may be kept"):
        settings(**row)
