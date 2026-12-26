import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from distill_envs import made_up
from distill_envs.live import Live
from distill_envs.play import play, teacher
from distill_envs.replay import Kind, Near, Pool
from distill_envs.session import MOST_CALLS, UNAVAILABLE, Level, Session, Tools
from distill_envs.simulate import Simulator

EPISODES = made_up.unscrubbed(made_up.runs(140)).episodes
BY_RUN = {e.run_id: e for e in EPISODES}
WHERE, REFUND, SEARCH, RATE = (BY_RUN[f"run{n}"] for n in range(4))  # what each kind of run is about, see `made_up`
OPEN = frozenset(Level)


def tools(**kw):
    return Tools(made_up.KINDS, Pool(EPISODES, made_up.KINDS), **kw)


def world(e):
    return Live("distill_envs.made_up:shop", made_up.start_of(int(e.run_id[3:])), keeps_state=True)


def ask(session, name, **arguments):
    session.call(name, json.dumps(arguments))
    return session.made[-1]


def order(e):
    return json.loads(e.calls[0].arguments)["order_id"]


@pytest.mark.parametrize("how", ["recordings", "worlds"])
def test_the_teacher_is_told_what_it_was_told(how):
    t = Tools(made_up.KINDS) if how == "recordings" else Tools(made_up.KINDS, world=world)
    for e in EPISODES[:7]:
        a = play(e, t, teacher(e))
        assert [x.result for x in a.made] == [r for s in e.steps for r in s.results]
        assert a.answer == e.answer
        assert a.standing.end == a.standing.goal
        assert (a.standing.goal != a.standing.start) == (e is REFUND)
        assert a.level == ((Level.EXACT if how == "recordings" else Level.LIVE) if e.calls else None)


def test_the_same_call_written_in_another_way_is_the_same_call():
    s = Session(RATE, Tools(made_up.KINDS))
    given = json.loads(RATE.calls[0].arguments)
    s.call("convert", json.dumps({"to": given["to"], "amount": int(given["amount"])}, indent=2))
    assert s.made[-1].level is Level.EXACT


def test_what_a_run_can_change_is_only_replayed_after_the_same_changes():
    s = Session(REFUND, tools())
    before = ask(s, "get_order", order_id=order(REFUND))
    assert '"refunded": 0.0' in before.result
    s.call("refund_order", REFUND.calls[1].arguments)
    early = ask(s, "get_order", order_id=order(REFUND))  # nobody looked between the refund and the email
    assert (early.result, early.level) == (UNAVAILABLE, Level.REFUSED)
    s.call("email_customer", REFUND.calls[2].arguments)
    after = ask(s, "get_order", order_id=order(REFUND))
    assert after.level is Level.EXACT
    assert '"status": "refunded"' in after.result


def test_a_change_nobody_recorded_is_refused_and_did_not_happen():
    s = Session(REFUND, tools(allowed=dict.fromkeys(made_up.KINDS, OPEN), simulator=Simulator(lambda _: "sent")))
    x = ask(s, "refund_order", order_id=order(REFUND), amount=1)
    assert (x.result, x.level) == (UNAVAILABLE, Level.REFUSED)
    a = s.attempt("done")
    assert a.off_the_map
    assert a.standing.end == a.standing.start


def test_a_tool_nobody_declared_counts_as_one_that_changes_things():
    s = Session(RATE, Tools({}, Pool(EPISODES, {}), allowed={"convert": OPEN}))
    assert ask(s, "convert", amount=1, to="USD").level is Level.REFUSED


def test_the_order_of_two_changes_made_together_does_not_matter_for_how_things_stand():
    ends = []
    for calls in (REFUND.calls[1:3], REFUND.calls[1:3][::-1]):
        s = Session(REFUND, Tools(made_up.KINDS, world=world))
        for c in calls:
            s.call(c.name, c.arguments)
        ends.append(s.attempt("").standing.end)
        s.close()
    assert ends[0] == ends[1] == Tools(made_up.KINDS, world=world).ends(REFUND)[1]


def test_in_a_world_of_its_own_a_second_refund_does_what_the_shop_would_do():
    s = Session(REFUND, Tools(made_up.KINDS, world=world))
    s.call("refund_order", REFUND.calls[1].arguments)
    s.call("refund_order", REFUND.calls[1].arguments)
    assert "can't be refunded" in s.made[-1].result
    s.close()


def test_another_run_answers_only_where_that_was_found_to_hold():
    query = next(e for e in EPISODES if e.calls and e.calls[0].name == "search_help" and e is not SEARCH)
    asked = query.calls[0]
    assert asked.arguments != SEARCH.calls[0].arguments
    closed, opened = Session(SEARCH, tools()), Session(SEARCH, tools(allowed={"search_help": {Level.EXACT}}))
    assert closed.call("search_help", asked.arguments) == UNAVAILABLE
    assert opened.call("search_help", asked.arguments) == query.steps[0].results[0]
    assert opened.made[-1].why == "another run"


def test_a_state_or_a_change_never_comes_from_another_run():
    s = Session(WHERE, tools(allowed=dict.fromkeys(made_up.KINDS, OPEN)))
    for c in REFUND.calls[:2]:
        s.call(c.name, c.arguments)
    assert [x.level for x in s.made] == [Level.REFUSED, Level.REFUSED]


def test_nearly_the_same_question_is_answered_as_that_one_and_says_so():
    near = tools(allowed={"search_help": {Level.NEAR}, "convert": {Level.NEAR}})
    s = Session(SEARCH, near)
    query = json.loads(SEARCH.calls[0].arguments)["query"]
    x = ask(s, "search_help", query=f"Please, {query.strip().lower()} ??")
    assert (x.level, x.result) == (Level.NEAR, SEARCH.steps[0].results[0])
    assert ask(s, "search_help", query="do you sell bicycles").level is Level.REFUSED
    assert ask(s, "convert", amount=101, to="USD").level is Level.REFUSED  # a number is never nearly another


def test_an_injected_meaning_is_asked_when_the_words_differ():
    def meaning(a, b):
        return 0.95 if "bicycles" in a and "invoice" in b else 0.1

    pool = Pool(EPISODES, made_up.KINDS, Near(meaning=meaning))
    s = Session(SEARCH, Tools(made_up.KINDS, pool, {"search_help": {Level.NEAR}}))
    x = ask(s, "search_help", query="do you sell bicycles")
    assert (x.level, "tax number" in x.result) == (Level.NEAR, True)


def test_a_simulated_answer_says_so_and_has_to_look_like_a_real_one():
    said = iter(['{"amount": 12.0, "currency": "USD"}', "Sure! Here it is:", '{"ok": true}'])
    s = Session(RATE, tools(allowed={"convert": {Level.SIMULATED}}, simulator=Simulator(lambda _: next(said))))
    assert ask(s, "convert", amount=1008, to="USD").level is Level.SIMULATED
    assert ask(s, "convert", amount=1009, to="USD").level is Level.REFUSED


def test_half_an_emoji_in_an_answer_is_marked_and_not_passed_on():
    broken = Simulator(lambda _: "Orders above 499 ship free \ud83d")
    s = Session(SEARCH, tools(allowed={"search_help": {Level.SIMULATED}}, simulator=broken))
    assert ask(s, "search_help", query="do you ship").result == "Orders above 499 ship free ?"


def test_a_line_to_the_model_that_is_down_is_not_the_students_doing_and_not_remembered():
    up = []

    def complete(_):
        if not up:
            raise ConnectionError("down")
        return '{"amount": 1.0, "currency": "USD"}'

    t = tools(allowed={"convert": {Level.SIMULATED}}, simulator=Simulator(complete))
    first = ask(Session(RATE, t), "convert", amount=1008, to="USD")
    assert (first.level, "ConnectionError" in first.why) == (Level.REFUSED, True)
    up.append(True)
    assert ask(Session(RATE, t), "convert", amount=1008, to="USD").level is Level.SIMULATED


@pytest.mark.parametrize(
    ("name", "arguments", "said"),
    [
        ("teleport", "{}", "no tool called"),
        ("convert", '{"amount": 5, "to": ', "not a JSON object"),
        ("convert", "[5]", "not a JSON object"),
        ("convert", '{"amount": NaN, "to": "USD"}', "not a JSON object"),
        ("email_customer", '{"order_id": "C-1", "text": "\\ud83d"}', "not a JSON object"),  # half an emoji
        ("convert", '{"amount": "5", "to": "USD"}', "is not of type 'number'"),
        ("convert", '{"amount": 5, "to": "USD", "now": true}', "Additional properties"),
        ("refund_order", '{"order_id": 5, "amount": 5}', "is not of type 'string'"),
    ],
)
def test_a_call_no_tool_could_take_is_told_so_and_is_not_off_the_map(name, arguments, said):
    s = Session(RATE, tools(allowed=dict.fromkeys(made_up.KINDS, OPEN)))
    assert said in json.loads(s.call(name, arguments))["error"]
    a = s.attempt("")
    assert (a.made[0].level, a.level, a.off_the_map) == (Level.WRONG, None, False)


def test_a_student_that_never_stops_is_stopped():
    s = Session(RATE, Tools(made_up.KINDS))
    for _ in range(MOST_CALLS + 3):
        last = s.call(*[RATE.calls[0].name, RATE.calls[0].arguments])
    assert "too many calls" in last
    a = play(RATE, Tools(made_up.KINDS), lambda *_: asks("convert", RATE.calls[0].arguments), turns=5)
    assert (len(a.made), a.answer) == (5, "")


def asks(name, arguments):
    call = {"id": "c", "type": "function", "function": {"name": name, "arguments": arguments}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


def test_the_same_calls_and_seed_give_the_same_answers_always():
    drift = iter(range(1000))  # a model that never says the same twice

    def complete(_):
        return json.dumps({"amount": float(next(drift)), "currency": "USD"})

    t = tools(
        allowed={"search_help": {Level.LIVE}, "convert": {Level.SIMULATED}},
        simulator=Simulator(complete),
        live=Live("distill_envs.made_up:shop", made_up.start_of(0)),
    )

    def go(seed):
        s = Session(RATE, t, seed)
        for amount in (7, 8, 7):
            ask(s, "convert", amount=amount, to="USD")
        ask(s, "search_help", query="how do I return a lamp")
        return s.attempt("x")

    try:
        assert go(0) == go(0)
        assert go(0) != go(1)
        assert go(0).made[-1].level is Level.LIVE
    finally:
        t.live.close()


def test_tries_at_the_same_time_know_nothing_of_each_other():
    live = Live("distill_envs.made_up:shop", made_up.start_of(0))
    t = Tools(made_up.KINDS, Pool(EPISODES, made_up.KINDS), {"search_help": OPEN}, live, world)
    some = [REFUND, WHERE, *EPISODES[7:13]] * 2

    def one(e):
        return play(e, t, teacher(e))

    with ThreadPoolExecutor(4) as pool:
        together = list(pool.map(one, some))
    live.close()
    assert together == [one(e) for e in some]
    assert all(a.standing.end == a.standing.goal for a in together)


def test_a_world_that_was_lost_says_so_and_is_not_marked_as_wrong():
    s = Session(REFUND, Tools(made_up.KINDS, world=world))
    s.call("refund_order", REFUND.calls[1].arguments)
    s._world._process.kill()
    s._world._process.wait()
    s.call("get_order", REFUND.calls[0].arguments)
    a = s.attempt("done")
    assert (a.standing, a.made[-1].level) == (None, Level.REFUSED)
    s.close()


def test_kinds_are_what_the_owner_says():
    assert Tools({"a": Kind.READ}).kind("a") is Kind.READ
    assert Tools({"a": Kind.READ}).kind("b") is Kind.WRITE
