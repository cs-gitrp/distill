import random

from distill_learning.mine import Call, mine, purity, shape

R = random.Random(5)
WORDS = [f"{a}{b}" for a in "bakelomirutasova" for b in "nderfingolstrapique"]
ASKS = {
    "rewrite": "Rewrite the follow-up question so that it stands on its own.\nConversation: {a}\nQuestion: {b}",
    "answer": "Answer the question using only the numbered pages below.\nCite the page after each sentence.\n{a}\n{b}",
    "verify": "Check every claim of the answer against the pages.\nSay supported or unsupported for each.\n{a}\n{b}",
}


def some(n):
    return " ".join(R.choice(WORDS) for _ in range(n))


def call(n, task, form=None):
    text = ASKS[task].format(a=some(60), b=some(12))
    request = {"model": "m", "messages": [{"role": "user", "content": text}]}
    return Call(f"{task}-{n}", f"run{n}", request | ({"response_format": form} if form else {}))


def test_each_task_becomes_one_slice():
    calls = [call(n, task) for n in range(12) for task in ASKS]
    R.shuffle(calls)
    found = mine(calls)
    assert len(found.slices) == 3 and found.left == ()
    assert purity(found.slice_of(), {c.id: c.id.split("-")[0] for c in calls}) == 1.0
    assert any("rewrite the follow up" in s.wording for s in found.slices)


def test_long_rules_in_front_of_every_task_do_not_make_them_one():
    rules = {"role": "system", "content": "\n".join(some(12) for _ in range(12))}
    calls = []
    for n in range(12):
        for task in ASKS:
            c = call(n, task)
            messages = c.request["messages"] if task == "rewrite" else [rules, *c.request["messages"]]
            calls.append(Call(c.id, c.run, c.request | {"messages": messages}))
    found = mine(calls)
    assert len(found.slices) == 3
    assert purity(found.slice_of(), {c.id: c.id.split("-")[0] for c in calls}) == 1.0


def test_an_agent_that_only_has_a_system_prompt_stays_one_slice():
    rules = {"role": "system", "content": "\n".join(some(12) for _ in range(6))}
    calls = []
    for n in range(20):  # people often start the same way: that isn't an instruction
        start = "can you please help me with" if n % 2 else "hello there"
        messages = [rules, {"role": "user", "content": f"{start} {some(14)}"}]
        calls.append(Call(f"agent-{n}", f"r{n}", {"messages": messages}))
    assert [len(s.calls) for s in mine(calls).slices] == [20]


def test_the_same_words_with_another_answer_shape_are_another_task():
    calls = [call(n, "answer") for n in range(5)] + [call(n + 50, "answer", {"type": "json_object"}) for n in range(5)]
    assert sorted(s.shape for s in mine(calls).slices) == ["json_object|", "text|"]


def test_a_bare_chat_and_a_rare_task_are_left_over():
    calls = [call(n, "verify") for n in range(6)]
    calls += [Call(f"chat-{n}", f"c{n}", {"messages": [{"role": "user", "content": some(15)}]}) for n in range(4)]
    calls += [call(90, "rewrite")]
    found = mine(calls)
    assert len(found.slices) == 1 and len(found.left) == 5


def test_a_long_run_repeating_itself_does_not_make_wording():
    same = {"messages": [{"role": "user", "content": some(40)}]}
    assert mine([Call(f"x{n}", "run1", same) for n in range(10)]).slices == ()


def test_one_persons_document_is_not_the_apps_wording():
    papers = {"asha": some(60), "ben": some(60)}
    calls = [call(n, "answer") for n in range(3)]
    for person, paper in papers.items():
        for n in range(4):
            text = ASKS["answer"].format(a=paper, b=some(12))
            asked = {"messages": [{"role": "user", "content": text}]}
            calls.append(Call(f"{person}-{n}", f"{person}{n}", asked, person))
    (found,) = mine(calls).slices  # one task, not one for each document
    assert len(found.calls) == 11
    assert not any(w in paper for w in found.wording for paper in papers.values())


def test_purity_counts_missing_calls_as_wrong():
    truth = {"a": "x", "b": "x", "c": "y", "d": "y"}
    assert purity({"a": 0, "b": 0, "c": 0}, truth) == 0.5
    assert purity({"a": 0, "b": 0, "c": 1, "d": 1}, truth) == 1.0


def test_a_request_that_makes_no_sense_has_a_shape_too():
    for odd in (
        {"tools": [{"type": "function", "function": {}}, None]},
        {"tools": 7},
        {"response_format": "json"},
        {"response_format": {"type": "json_schema", "json_schema": 1}},
        {"messages": [None, {"content": [1]}]},
    ):
        assert isinstance(shape(odd), str)
        assert mine([Call(f"r{n}", f"run{n}", odd) for n in range(4)]).slices == ()


def test_shape_names_tools_and_schemas():
    tools = [{"type": "function", "function": {"name": n}} for n in ("search", "book")]
    assert shape({"tools": tools}) == "text||book|search"
    assert (
        shape({"response_format": {"type": "json_schema", "json_schema": {"name": "claims"}}}) == "json_schema|claims"
    )
