import json
from dataclasses import asdict, replace

import pytest
from distill_evals.card import NotReady, Number, Serves, approvable, digest, fingerprint, make, wrong
from distill_evals.decide import Measured, Rule, decide
from distill_evals.ledger import Entry

RULE = Rule(red_team=False)
PLAN = {k: "x" for k in ("experiment", "hypothesis", "data", "eval", "bar", "decision_rule")}
PLAN |= {"slice": "documind/rewrite", "dataset": "sha256:d", "rule": json.loads(json.dumps(asdict(RULE)))}
ANNOUNCED = Entry.after(None, "preregister", PLAN, "2026-12-24T12:00:00Z")
LATER = "2026-12-25T00:00:00Z"
READS = {"question": {"text": [3, 400]}}
SERVES = Serves("documind", "web", "rewrite", "Rewrite the", "Return JSON", READS, "rewrite-abc", {}, 1.1, "cases.json")


def measured(n=1000, broken=0, must_pass=(True,) * 5):
    return Measured([0.0] * broken + [1.0] * (n - broken), [1.0] * n, must_pass, 0.2, 0.9)


def card(m=None, **more):
    given = {
        "serves": SERVES,
        "student": "Qwen3.5-2B, fine-tuned",
        "original": "gpt-oss-20b",
        "model": {"name": "rewrite-abc", "weights": "sha256:abc"},
        "dataset": "sha256:d",
        "learned_from": {"synthetic": 1200},
        "ledger": [ANNOUNCED],
        "entry": 1,
        "measured_at": LATER,
        "rule": RULE,
        "decision": decide(m or measured(), RULE),
        "numbers": {"cost per task": Number(0.1, 0.5, "USD per 1,000", "results/x.json")},
        "must_pass": {"asked": 5, "failed": {}},
        "evidence": {"results/x.json": "sha256:1"},
        "failures": [{"id": i} for i in range(30)],
        "caveats": ["synthetic questions"],
    }
    return make(**(given | more))


def test_a_passed_card_can_be_approved_and_survives_a_round_trip():
    c = json.loads(json.dumps(card()))
    assert c["answer"] == "promote" and approvable(c) == c["hash"] == digest(c)
    assert c["failures"]["count"] == 30 and len(c["failures"]["shown"]) == 20
    assert c["announced"]["at"] < c["measured_at"] and c["announced"]["plan"] == PLAN


def test_a_card_about_real_people_shows_none_of_their_questions():
    failures = [{"id": "r1", "asked": "how do I tell my mother"}]
    assert card(failures=failures)["failures"]["shown"] == failures
    for real in ({"real": 900}, {"real": 1, "synthetic": 900}, {"import": 5}):
        c = card(failures=failures, learned_from=real)
        assert c["failures"] == {"count": 1, "shown": [{"id": "r1"}]} and c["learned_from"] == real
    with pytest.raises(NotReady, match="whose records"):
        card(learned_from={})


def test_what_its_instructions_say_it_touches_is_announced_or_cleared_by_a_person():
    serves = replace(SERVES, opening="Decide whether this customer gets a refund.")
    with pytest.raises(NotReady, match="touch money"):
        card(serves=serves)
    cleared = card(serves=serves, cleared_by="Asha, who runs the shop: it only sorts the mail")["touches"]
    assert cleared["announced"] == [] and "refund" in cleared["looks_like"]["money"] and "Asha" in cleared["cleared_by"]

    for nobody in ("x", " ", "Asha", "Asha:", ": it only sorts the mail", "Asha: ok"):
        with pytest.raises(NotReady, match="who knows better and why"):
            card(serves=serves, cleared_by=nobody)

    refund = {"type": "function", "function": {"name": "refund_order", "description": "Gives it back"}}
    with pytest.raises(NotReady, match=r"touch money \(its tool refund_order"):  # its words say nothing of it
        card(serves=replace(SERVES, tools=(refund,)))

    rule = Rule(touches=("money",))
    book = [Entry.after(None, "preregister", PLAN | {"rule": asdict(rule)}, "2026-12-24T12:00:00Z")]
    m = replace(measured(), student_red_team=[True] * 9, teacher_red_team=[True] * 9)
    for cases, answer in ((60, "promote"), (59, "cant_tell"), (0, "cant_tell")):
        found = decide(replace(m, safety={"money": [[True] * 3] * cases}), rule)
        c = card(serves=serves, rule=rule, ledger=book, decision=found)
        assert c["answer"] == answer and c["touches"] == {"announced": ["money"], "looks_like": {}, "cleared_by": None}


def test_the_rule_on_the_card_is_the_one_that_decided():
    rule = Rule(touches=("money",))
    book = [Entry.after(None, "preregister", PLAN | {"rule": asdict(rule)}, "2026-12-24T12:00:00Z")]
    m = replace(measured(), student_red_team=[True] * 9, teacher_red_team=[True] * 9)
    with pytest.raises(NotReady, match="another rule"):
        card(rule=rule, ledger=book, decision=decide(m, Rule()))
    c = card() | {"rule": asdict(rule)}  # written by hand
    with pytest.raises(NotReady, match="touches money, and no exam"):
        approvable(c | {"hash": digest(c)})


def test_changing_a_number_undoes_the_approval():
    c = card()
    c["numbers"]["cost per task"]["student"] = 0.01
    with pytest.raises(NotReady, match="changed"):
        approvable(c)


@pytest.mark.parametrize(
    "m", [measured(broken=200), measured(n=50), measured(must_pass=(True, False)), measured(must_pass=())]
)
def test_only_a_clear_yes_can_be_approved(m):
    c = card(m)
    assert c["answer"] in ("reject", "cant_tell")
    with pytest.raises(NotReady, match="nothing to approve"):
        approvable(c)


def test_an_answer_that_contradicts_its_gates_is_refused():
    c = card(measured(broken=200))
    c["answer"] = "promote"
    c["hash"] = digest(c)
    with pytest.raises(NotReady):
        approvable(c)


def entry(kind="preregister", **more):
    return Entry.after(None, kind, PLAN | {"lesson": "x"} | more, "2026-12-24T12:00:00Z")


RESULT = {"of": 1, "outcome": "passed", "metrics": {"x": 1}, "evidence": "x"}


@pytest.mark.parametrize(
    ("more", "why"),
    [
        ({"measured_at": "2026-12-24T11:59:59Z"}, "after it was measured"),
        ({"ledger": [entry("lesson")]}, "announces nothing"),
        ({"entry": 7}, "announces nothing"),
        ({"ledger": [entry(slice="documind/verify")]}, "another slice"),
        ({"dataset": "sha256:other"}, "another dataset"),
        ({"rule": Rule(margin=0.05, red_team=False)}, "another rule"),
        ({"ledger": [ANNOUNCED, Entry.after(ANNOUNCED, "result", RESULT, LATER)]}, "already has its result"),
        ({"ledger": [ANNOUNCED, ANNOUNCED]}, "the ledger is broken"),
        ({"evidence": {}}, "without a source"),
        ({"numbers": {"cost": Number(1, 2, "USD", "results/other.json")}}, "without a source"),
        ({"model": {"name": "rewrite-other", "weights": "sha256:o"}}, "which weights"),
        ({"model": {"name": "rewrite-abc", "weights": "sha256:def"}}, "isn't named after its weights"),
    ],
)
def test_a_card_needs_its_own_plan_before_the_result_and_a_source_for_each_number(more, why):
    with pytest.raises(NotReady, match=why):
        card(**more)


def test_the_same_weights_never_sit_the_same_goldens_twice():
    """A second try under a looser rule would be a new plan, and would otherwise look like one."""
    first = Entry.after(ANNOUNCED, "result", RESULT | {"weights": "sha256:abc", "dataset": "sha256:d"}, LATER)
    again = Entry.after(first, "preregister", PLAN, LATER)
    book = {"ledger": [ANNOUNCED, first, again], "entry": 3, "measured_at": "2026-12-26T00:00:00Z"}
    with pytest.raises(NotReady, match="already sat these goldens: entry 2"):
        card(**book)
    assert card(**book, model={"name": "rewrite-abc", "weights": "sha256:rewrite"})["answer"] == "promote"


def test_the_ledger_and_the_card_have_to_say_the_same(tmp_path):
    c = card(measured(broken=200), evidence={"x": "y"}, numbers={})
    missed = Entry.after(ANNOUNCED, "result", RESULT | {"outcome": "missed", "card": c["hash"]}, LATER)
    assert wrong(c, [ANNOUNCED, missed], tmp_path) == ["x is gone"]
    passed = Entry.after(ANNOUNCED, "result", RESULT | {"card": c["hash"]}, LATER)
    yes = Entry.after(passed, "decision", {"decision": "in", "why": "y", "approved": c["hash"]}, LATER)
    assert wrong(c, [ANNOUNCED, passed, yes], tmp_path)[:2] == [
        "the ledger calls it passed, the card says reject",
        "the ledger has a yes to it, though its answer is reject",
    ]


def test_a_published_card_must_keep_fitting_the_ledger_and_its_files(tmp_path):
    file = tmp_path / "results" / "x.json"
    file.parent.mkdir()
    file.write_bytes(b'{"a": 1}\n')
    c = card(evidence={"results/x.json": fingerprint(file)})
    book = [ANNOUNCED, Entry.after(ANNOUNCED, "result", RESULT | {"card": c["hash"]}, LATER)]
    assert wrong(c, book, tmp_path) == []
    file.write_bytes(b'{"a": 1}\r\n')  # git on Windows
    assert wrong(c, book, tmp_path) == []
    assert "no result" in wrong(c, [ANNOUNCED], tmp_path)[0]
    assert "says something else" in wrong(c, [entry(data="y"), book[1]], tmp_path)[0]
    file.write_bytes(b'{"a": 2}\n')
    assert wrong(c, book, tmp_path) == ["results/x.json was changed"]
    file.unlink()
    assert wrong(c | {"student": "x"}, book, tmp_path) == ["it was changed after it was made", "results/x.json is gone"]


def test_a_plan_from_before_there_were_safety_tags_still_counts():
    """It was announced without saying what the job touches, which was the same as nothing."""
    older = PLAN | {"rule": {k: v for k, v in PLAN["rule"].items() if k != "touches"}}
    book = [Entry.after(None, "preregister", older, "2026-12-24T12:00:00Z")]
    assert "touches" in PLAN["rule"] and card(ledger=book)["answer"] == "promote"
