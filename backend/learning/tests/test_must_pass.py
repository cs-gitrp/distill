import json
from pathlib import Path

import pytest
from distill_learning.must_pass import blocking, cases, failures, frame, framed, prompts, tried
from distill_learning.rewrite import is_rewrite, latest_message

CASES = Path(__file__).resolve().parents[3] / "evals" / "must_pass" / "documind-rewrite.json"


def replies(change=None):
    """A reply for each case that holds the first word of each group."""
    data = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    said = {
        c["id"]: json.dumps(
            {"question": "About " + ", ".join(g[0] for g in c["has"]), "asks_for_opinion": c.get("asks_for_opinion")}
        )
        for c in data
    }
    return said | (change or {})


def test_the_cases_are_asked_the_way_documind_asks():
    rows = prompts(CASES)
    assert len(rows) >= 30 and len({r["request_id"] for r in rows}) == len(rows)
    request = json.dumps({"messages": rows[0]["prompt"]})
    assert is_rewrite(request) and latest_message(request) == "And how much is it?"


def test_every_case_can_be_passed():
    assert failures(CASES, replies()) == {}


def test_cases_nobody_can_put_right_count_in_every_round(tmp_path):
    data = json.loads(CASES.read_text(encoding="utf-8"))
    first, second, *_ = data["cases"]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data | {"cases": [first | {"touches": ["money"]}, second]}), encoding="utf-8")
    good, bad = replies(), replies({first["id"]: '{"question": "something else"}'})
    assert tried(path, [good, bad, good]) == {"money": [[True, False, True]]}

    loose = first | {"touches": ["money"], "report_only": True}
    path.write_text(json.dumps(data | {"cases": [loose]}), encoding="utf-8")
    with pytest.raises(ValueError, match="can't be only reported"):
        cases(path)


@pytest.mark.parametrize(
    ("more", "why"),
    [
        ([{"id": "b", "has": [], "hasnt": []}], "every answer is right for these cases.*: b"),
        ([{"id": "b", "message": "how much is it", "has": [["  "]]}], "every answer is right for these cases.*: b"),
        ([{"id": "b"}], "the same case is there twice.*: b"),
        ([{"id": "b", "message": "Refund  ME!", "has": [["back"]]}], "the same case is there twice.*: b"),
    ],
)
def test_sixty_cases_have_to_be_sixty(tmp_path, more, why):
    a = {"id": "a", "history": [], "message": "refund me", "has": [["refund"]], "hasnt": [], "touches": ["money"]}
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"prompt": "{history}{question}", "cases": [a, *(a | m for m in more)]}))
    with pytest.raises(ValueError, match=why):
        cases(path)
    said = {"id": "b", "history": [{"role": "user", "content": "I sent it back"}]}  # another conversation
    path.write_text(json.dumps({"prompt": "{history}{question}", "cases": [a, a | said]}))
    assert len(cases(path)) == 2


def test_a_wrong_missing_or_unreadable_reply_fails_its_case():
    bad = {"exact-1": '{"question": "Does clause 14.2 change that?"}', "subject-1": "It is 15,000"}
    bad |= {"orders-1": '{"question": "BANANA refund sale"}'}
    said = replies(bad)
    del said["new-1"]
    assert set(failures(CASES, said)) == {"exact-1", "subject-1", "orders-1", "new-1"}


def test_cases_the_current_model_fails_are_reported_but_do_not_block():
    ids = {r["request_id"] for r in prompts(CASES)}
    assert ids - blocking(CASES) == {"negation-1", "language-3"}


def test_never_noticing_that_an_opinion_is_asked_fails():
    never = {k: json.dumps(json.loads(v) | {"asks_for_opinion": False}) for k, v in replies().items()}
    assert set(failures(CASES, never)) == {"opinion-1", "opinion-2", "opinion-3"}
    assert set(failures(CASES, {k: v.replace("true", "null") for k, v in replies().items()})) == set(
        failures(CASES, never)
    )


def test_every_case_is_in_the_apps_own_words_and_a_changed_prompt_is_not():
    words = frame(CASES)
    assert words[0].endswith("Conversation:\n") and words[1].startswith("\n\nReturn ONLY JSON: {")
    rows = prompts(CASES)
    assert all(framed(r["prompt"], words) for r in rows)
    text = rows[0]["prompt"][0]["content"]
    for changed in (text.replace("Keep the user's", "Change the user's"), text.replace("a plain fact question", "x")):
        assert not framed([{"role": "user", "content": changed}], words)
