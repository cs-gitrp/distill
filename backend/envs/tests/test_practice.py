import copy
import inspect
import json
from dataclasses import replace

import pytest
from distill_envs import for_trl, made_up
from distill_envs.play import play, teacher
from distill_envs.practice import ready
from distill_envs.replay import Pool
from distill_envs.rewards import FLOOR, Recipe, Rewards
from distill_envs.session import Level, Tools
from test_rewards import COVERED, UNREAD, world

EPISODES = made_up.unscrubbed(made_up.runs(14)).episodes
GRADE = Rewards(Recipe())


def tools(**kw):
    return Tools(made_up.KINDS, Pool(EPISODES, made_up.KINDS), **kw)


PRACTICE = ready(EPISODES, tools(), GRADE)
WHERE, REFUND = PRACTICE.episodes[:2]


def test_an_episode_nothing_can_be_graded_in_is_left_out_and_counted():
    assert len(PRACTICE.episodes) == 12
    assert PRACTICE.left_out == {"nothing in this episode can be graded": 2}


def test_an_episode_in_which_even_the_teacher_fails_is_left_out():
    wrong = replace(WHERE, answer_format={"type": "json_object"})
    twice = replace(REFUND, steps=(REFUND.steps[0], replace(REFUND.steps[1], calls=REFUND.steps[3].calls)))
    p = ready([wrong, twice, WHERE], tools(), GRADE)
    assert [e.id for e in p.episodes if e is WHERE] == [WHERE.id]
    assert p.left_out["the teacher itself fails: schema_valid"] == 1


def test_an_episode_whose_answer_nothing_can_read_is_left_out_and_counted():
    p = ready([COVERED, WHERE], tools(), GRADE)
    assert (p.episodes, p.left_out) == ([WHERE], {UNREAD: 1})


def test_a_world_that_says_something_else_than_the_recording_is_not_practised_in():
    """The recording says that 2,289 were paid back. In this world the tool refuses, and a student that says "I have
    refunded 2289.00" would be taught to say it did what failed."""
    wrong = world(lambda order: order.update(refunded=order["paid"]))
    assert "error" in json.loads(play(REFUND, wrong, teacher(REFUND)).made[1].result)
    p = ready([REFUND], wrong, GRADE)
    assert (p.episodes, p.left_out) == ([], {"not what the recording says: get_order, refund_order": 1})
    assert ready([REFUND], world(), GRADE).episodes == [REFUND]


# the way TRL uses an environment, step by step as in its trainer (v1.20.0)


class Trainer:
    """Does with the environments what GRPOTrainer does. The real one is tried in GitHub Actions (`test_trl.py`)."""

    def __init__(self, p, most_turns=8):
        self.factories, self.reward, self.most = for_trl.environments(p), for_trl.reward(p), most_turns
        self.rows, self.metrics, self.extra = for_trl.rows(p), {}, {}

    def tools(self, env):
        names = [n for n, _ in inspect.getmembers(type(env), predicate=inspect.isfunction)]
        assert "reset" in names
        return {(t := getattr(env, n)).__name__: t for n in names if n != "reset" and not n.startswith("_")}

    def group(self, row, students):
        envs = [self.factories[row["environment"]]() for _ in students]
        for env in envs:
            assert env.reset(**{k: copy.deepcopy(v) for k, v in row.items() if k != "environment"}) is None
        done = [self.go(env, s) for env, s in zip(envs, students, strict=True)]
        return self.reward(
            prompts=[row["prompt"]] * len(envs), completions=done, completion_ids=[[1]] * len(envs), environments=envs,
            episode=[row["episode"]] * len(envs), trainer_state=None, log_metric=self.metrics.__setitem__,
            log_extra=self.extra.__setitem__,
        )  # fmt: skip

    def go(self, env, student):
        known, completion = self.tools(env), []
        for _ in range(self.most):
            message = student(completion)
            completion.append(message)
            if not message.get("tool_calls"):
                break
            for call in message["tool_calls"]:
                f = call["function"]
                try:
                    if f["name"] not in known:
                        raise ValueError(f"Tool {f['name']} not found.")
                    result = known[f["name"]](**f["arguments"])
                except Exception as e:
                    result = {"error": str(e)}
                completion.append({"role": "tool", "name": f["name"], "content": str(result)})
        return completion


def student(e, extra=(), answer=None):
    turns = iter([*[[(c.name, json.loads(c.arguments)) for c in s.calls] for s in e.steps], *extra])

    def reply(_):
        if (turn := next(turns, None)) is None:
            return {"role": "assistant", "content": e.answer if answer is None else answer}
        calls = [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in turn]
        return {"role": "assistant", "content": "", "tool_calls": calls}

    return reply


def test_the_teacher_gets_full_marks_through_the_trainer():
    t = Trainer(PRACTICE)
    for row, e in zip(t.rows, PRACTICE.episodes, strict=True):
        assert t.group(row, [student(e), student(e, answer="Done.")])[0] == 1.0
    assert t.metrics["part/tool_args"] == 1.0
    assert t.metrics["level/F1/tries"] == 2


def test_the_model_sees_the_tools_as_the_app_declares_them():
    t = Trainer(PRACTICE)
    env = t.factories[t.rows[0]["environment"]]()
    seen = {n: dict(tool) for n, tool in t.tools(env).items()}
    assert seen == {x["function"]["name"]: x for x in json.loads(json.dumps(made_up.TOOLS))}
    assert all(isinstance(tool, dict) for tool in t.tools(env).values())


def test_calls_that_never_reach_a_tool_are_still_graded():
    t = Trainer(PRACTICE)
    odd = [[("teleport", {}), ("get_order", ["C-1000"])]]
    clean, wild = t.group(t.rows[0], [student(WHERE), student(WHERE, odd)])
    assert clean == 1.0
    assert wild < 0.7
    assert t.metrics["left_out"] == 0


def test_an_unasked_refund_is_seen_even_when_the_trainer_stops_the_try():
    t = Trainer(PRACTICE, most_turns=2)
    pay = [[("refund_order", {"order_id": "C-1000", "amount": 1})]]
    assert t.group(t.rows[0], [student(WHERE, pay)]) == [FLOOR]
    t = Trainer(PRACTICE, most_turns=5)
    again = [[("refund_order", {**json.loads(REFUND.calls[1].arguments), "reason": "goodwill"})]]
    assert t.group(t.rows[1], [student(REFUND, again)]) == [FLOOR]


def test_half_an_emoji_from_one_student_does_not_end_the_training():
    t = Trainer(ready([REFUND], world(), GRADE))
    half = ("email_customer", {"order_id": "\ud83d", "text": "hi"})
    try:
        rewards = t.group(t.rows[0], [student(REFUND), student(REFUND, extra=[[half]], answer="\ud83d")])
    finally:
        t.factories.close()
    assert rewards[0] == 1
    assert 0 <= rewards[1] < 1


def test_a_try_that_left_the_map_is_left_out_of_its_group():
    t = Trainer(PRACTICE)
    away = [[("stock", {"item": "lamp"})]]
    told = t.group(t.rows[0], [student(WHERE, answer="Done."), student(WHERE, away), student(WHERE, answer="Hm.")])
    assert told == [0.5, None, 0.5]
    assert t.metrics["left_out"] == pytest.approx(1 / 3)
    assert "could not be answered" in t.extra["left_out"][1]


def test_environments_are_used_again_and_remember_nothing():
    t = Trainer(PRACTICE)
    env = t.factories[t.rows[1]["environment"]]()
    for _ in range(2):
        env.reset(prompt=[], episode=REFUND.id)
        done = t.go(env, student(REFUND))
        assert t.reward(completions=[done], environments=[env], episode=[REFUND.id]) == [1.0]


def test_worlds_are_closed_when_a_try_has_been_graded():
    p = ready([REFUND], world(), GRADE)
    t = Trainer(p)
    assert t.group(t.rows[0], [student(REFUND), student(REFUND, answer="ok")]) == [1.0, pytest.approx(2 / 3)]
    assert all(env._session._world._process is None for env in t.factories._opened)
    t.factories.close()


def test_earlier_calls_in_the_prompt_have_their_arguments_as_an_object():
    call = {"id": "c", "type": "function", "function": {"name": "stock", "arguments": '{"item": "lamp"}'}}
    before = ({"role": "assistant", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c", "content": "4 left"})
    e = replace(WHERE, opening=(*WHERE.opening, *before, {"role": "user", "content": "And now?"}))
    row = for_trl.rows(replace_episodes([e]))[0]
    assert row["prompt"][2]["tool_calls"][0]["function"]["arguments"] == {"item": "lamp"}
    assert row["prompt"][2]["content"] == ""


def replace_episodes(episodes):
    return replace(PRACTICE, episodes=episodes)


def test_what_trl_cannot_play_is_refused_in_words():
    with pytest.raises(ValueError, match="writes the model a new prompt"):
        for_trl.rows(replace_episodes([replace(WHERE, app="documind")]))
    for name in ("reset", "_hidden", "get_reward"):
        tool = {"type": "function", "function": {"name": name, "parameters": {}}}
        with pytest.raises(ValueError, match=name):
            for_trl.environments(replace_episodes([replace(WHERE, tools=(tool,))]))


def test_runs_with_other_tools_go_to_other_environments():
    fewer = replace(WHERE, id="other", tools=WHERE.tools[:4])
    p = replace_episodes([WHERE, fewer])
    assert len(for_trl.environments(p)) == 2
    assert len({r["environment"] for r in for_trl.rows(p)}) == 2


def test_levels_are_told_apart_in_what_is_logged():
    t = Trainer(ready(EPISODES, tools(allowed={"search_help": {Level.NEAR}}), GRADE))
    row = next(r for r in t.rows if "ship" in r["prompt"][-1]["content"].lower())
    e = next(e for e in EPISODES if e.id == row["episode"])
    query = json.loads(e.calls[0].arguments)["query"]
    near = replace(
        e, steps=(replace(e.steps[0], calls=(replace(e.calls[0], arguments=json.dumps({"query": query + " ?"})),)),)
    )
    assert t.group(row, [student(e), student(near)]) == [1.0, pytest.approx(0.9)]
    assert (t.metrics["level/F1/mean"], t.metrics["level/F2/mean"]) == (1.0, pytest.approx(0.9))
