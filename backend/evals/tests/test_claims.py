import pytest
from distill_evals.claims import (
    Call,
    Statement,
    by_group,
    calls_saved,
    compare,
    cut,
    decide,
    first_then,
    from_pairs,
    from_wice,
    overlap,
    shares,
    sure,
    then,
)


def statement(n, truth="yes", group=None):
    return Statement(str(n), f"claim {n}", (1,), truth, "verbatim", group or str(n))


def pair(claim, passage, label, kind="verbatim", doc="a.pdf"):
    return {"claim": claim, "passage": passage, "label": label, "kind": kind, "doc": doc}


def test_statements_of_one_document_make_calls_and_cite_their_own_passage():
    rows = [pair(f"Fact {n}.", f"Passage {n}. Fact {n}.", "yes") for n in range(7)]
    calls = from_pairs(rows, "certain", "label", "kind")
    assert [len(c.passages) for c in calls] == [5, 2]
    for c in calls:
        for s in c.statements:
            assert s.text in c.passages[s.cites[0] - 1] and s.truth == "yes"
    assert calls == from_pairs(rows, "certain", "label", "kind")  # the same every time
    assert len({s.id for c in calls for s in c.statements}) == 7


def test_a_false_statement_never_stands_beside_a_passage_that_makes_it_true():
    rows = [
        pair("The rent is 900.", "It is about pets.", "no", "other passage"),
        pair("x", "Yes: the rent is  900. x", "yes"),
    ]
    calls = from_pairs(rows, "certain", "label", "kind")
    assert len(calls) == 2


def test_documents_are_not_mixed():
    rows = [pair("a", "a b", "yes", doc="one"), pair("c", "c d", "yes", doc="two")]
    assert len(from_pairs(rows, "certain", "label", "kind")) == 2


def wice(n, claim, sentences, label, evidence):
    return {"claim": claim, "evidence": sentences, "label": label, "supporting_sentences": evidence, "meta": {"id": n}}


def test_a_long_page_is_cut_to_what_matters_and_keeps_the_evidence():
    page = [f"filler {n} " + "word " * 178 for n in range(30)]
    page[27] = "She was born in Oslo."
    page[3] = "The mayor of Bergen " + "talks " * 170
    rows = [wice("test1-0", "She comes from Norway.", page, "supported", [[27], [5]]),
            wice("test1-1", "The mayor of Bergen talks.", page, "not_supported", [])]  # fmt: skip
    (call,) = from_wice(rows, "part of a claim")
    text = " ".join(call.passages)
    assert len(call.passages) == 8 and "born in Oslo" in text and "mayor of Bergen" in text
    assert [s.truth for s in call.statements] == ["yes", "no"] and {s.group for s in call.statements} == {"test1"}
    assert call.statements[0].cites == tuple(range(1, 9))
    assert text.index("Bergen") < text.index("Oslo")  # in the order of the page


def test_words_alone_do_not_hear_a_not():
    passage = ["The tenant is not liable for the roof."]
    assert overlap("The tenant is liable for the roof.", passage) == 1.0
    assert overlap("Nobody said anything", passage) == 0.0 == overlap("", passage)


def test_the_cut_is_where_true_and_false_part():
    s = [statement(n, "yes" if n >= 6 else "no") for n in range(10)]
    scores = {str(n): n / 10 for n in range(10)}
    assert cut(scores, s) == 0.6
    # nine false ones for every true one don't make "always no" the best answer
    many = [statement(n, "yes" if n == 99 else "partial") for n in range(100)]
    assert cut({str(n): n / 100 for n in range(100)}, many) == 0.99


def test_sure_is_the_lowest_score_that_is_nearly_always_right():
    s = [statement(n, "yes" if n >= 40 else "no") for n in range(100)]
    scores = {str(n): n / 100 for n in range(100)}
    assert sure(scores, s) == pytest.approx(0.39)  # 60 of 61 are right, and 60 of 62 are not enough
    assert sure(scores, [statement(n, "no") for n in range(100)]) is None
    assert sure({"1": 1.0}, [statement(1)]) is None  # one is no evidence


def test_the_two_ways_to_be_wrong_are_counted_apart():
    s = [statement(1), statement(2), statement(3, "partial"), statement(4, "no")]
    always = dict.fromkeys("1234", "yes")
    got = shares(always, s)
    assert (got["right"]["value"], got["lets_false_through"]["value"], got["accepts_true"]["value"]) == (0.5, 1.0, 1.0)
    careful = shares({"1": "yes", "2": "no", "3": "partial", "4": "no"}, s, always)
    assert careful["right"]["value"] == 0.25 and careful["lets_false_through"]["value"] == -1.0
    assert careful["accepts_true"]["value"] == -0.5


def test_silence_is_never_right():
    s = [statement(1), statement(2, "no")]
    assert shares({}, s)["right"]["value"] == 0.0 and shares({}, s)["lets_false_through"]["value"] == 0.0


def test_claims_about_one_page_are_not_independent():
    values = [1.0] * 50 + [0.0] * 50
    apart = by_group(values, [str(n) for n in range(100)])
    pages = by_group(values, [str(n // 10) for n in range(100)])
    assert apart.value == pages.value == 0.5 and pages.high - pages.low > 2.5 * (apart.high - apart.low)
    assert by_group([1.0], ["a"]).low == 1.0
    with pytest.raises(ValueError, match="nothing"):
        by_group([], [])


def test_the_small_one_is_believed_only_when_it_is_sure():
    first, then = {"1": 0.99, "2": 0.5}, {"1": "no", "2": "no"}
    assert first_then(first, 0.9, then) == {"1": "yes", "2": "no"} and first_then(first, None, then) == then
    calls = [Call("a", "certain", ("p",), (statement(1),)), Call("b", "certain", ("p",), (statement(1), statement(2)))]
    assert calls_saved(first, 0.9, calls) == 0.5 and calls_saved(first, None, calls) == 0.0


def sat(small, original=0.9, counter=0.6, let=0.0, n=100):
    """An exam of 2n statements: `small`, `original` and `counter` are how often each is right on the true ones, and
    `let` how often the small one lets a false one through."""

    def said(share, false=0.0):
        rows = [s for c in calls for s in c.statements]
        yes = {s.id for c in calls for k, s in enumerate(c.statements) if k < share * n or n <= k < n + false * n}
        return {s.id: "yes" if s.id in yes else "no" for s in rows}

    calls = [
        Call(part, part, ("p",), tuple(
            Statement(f"{part}{k}", "t", (1,), "yes" if k < n else "no", "kind", f"{part}{k}") for k in range(2 * n)))
        for part in ("certain", "people")
    ]  # fmt: skip
    mine = said(small, let)
    who = {"original": said(original), "counts words": said(counter), "small": mine, then("small"): mine}
    return compare(who, calls)


def test_a_small_one_that_is_nearly_as_good_passes_and_does_it_alone():
    said = decide(sat(small=0.88), ["small"], missing=0.0)
    assert (said["outcome"], said["chosen"]) == ("passed", "small")


@pytest.mark.parametrize(
    ("exam", "broken"),
    [
        ({"small": 0.82}, "right as often, less 3 points at most"),
        ({"small": 0.95, "let": 0.04}, "lets 3 points more through at most"),
        ({"small": 0.61, "original": 0.66}, "surely better than counting words"),
    ],
)
def test_one_condition_missed_is_a_no(exam, broken):
    said = decide(sat(**exam), ["small"], missing=0.0)
    assert (said["outcome"], said["chosen"]) == ("missed", None)
    assert {c["is"] for c in said["checks"]["small"] if not c["ok"]} == {broken}


def test_an_exam_in_which_the_original_does_no_better_than_counting_words_tells_nothing():
    said = decide(sat(small=0.9, original=0.61, counter=0.6), ["small"], missing=0.0)
    assert said["outcome"] == "undecided" and len(said["why"]) == 2


def test_too_few_answers_of_the_original_tell_nothing():
    assert decide(sat(small=0.9), ["small"], missing=0.06)["outcome"] == "undecided"
    assert decide(sat(small=0.9), ["small"], missing=0.05)["outcome"] == "passed"


def test_of_several_the_one_that_works_alone_goes_first_then_the_strictest():
    who = sat(small=0.9)
    looser = sat(small=0.9, let=0.02)["small"]
    who |= {
        "loose": looser,
        then("loose"): who[then("small")],
        "bad": sat(small=0.5)["small"],
        then("bad"): who["small"],
    }
    assert decide(who, ["loose", "small", "bad"], 0.0)["chosen"] == "small"
    assert decide(who, ["loose", "bad"], 0.0)["chosen"] == "loose"
    assert decide(who, ["bad"], 0.0)["chosen"] == then("bad")


def test_a_pair_whose_small_one_is_never_sure_is_the_original_again_and_no_candidate():
    who = sat(small=0.5)
    who[then("small")] = who["original"]
    assert decide(who, ["small"], 0.0)["chosen"] == then("small")  # the rule as registered on 28 December
    stricter = decide(who, ["small"], 0.0, never_sure=["small"])
    assert (stricter["outcome"], stricter["chosen"], list(stricter["checks"])) == ("missed", None, ["small"])
