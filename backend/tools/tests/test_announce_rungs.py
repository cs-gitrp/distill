"""Every score, price and conversation here is made up."""

import hashlib
import json
from dataclasses import asdict, replace

import announce_rungs
import make_card
import pytest
from distill_core.frames import Frame, Swap
from distill_evals.card import NotReady
from distill_evals.exam import Closed, plan_for
from distill_evals.ledger import NEEDED, Entry
from distill_evals.rungs import plan_of, rates, standing
from distill_learning.dialogues import Dialogue
from distill_learning.must_pass import cases as must_pass_cases
from distill_learning.must_pass import frame
from distill_learning.prompt_search import put_back

DATASET = {
    "id": "sha256:d", "teacher": "gpt-oss-20b-Q8_0.gguf", "rows": {"train": 1800, "dev": 100, "golden": 1100},
    "teachers": [{"model": "gpt-oss-20b", "provider": "self-hosted", "policy": "yes"}],
    "by_source": {"train": {"synthetic": 1800}, "dev": {"synthetic": 100}},
}  # fmt: skip
WHO = {"raw": 0.2, "wrong": 0.4, "meant": 0.95, "teacher": 0.6}
SHARP = {"part": "dev", "dataset": "sha256:d"}
SHARP |= {"all": {"questions": 100, "scored": 100, "answerable": 60, "about_the_subject": WHO}}
SHARP["all"] |= {f"in_first_{k}": WHO for k in (1, 3, 5)}
ORIGINAL = {"dataset": "sha256:d", "model": make_card.ORIGINAL, "measured": "2026-12-26T11:00:00Z", "questions": 100}
ORIGINAL |= {"provider": "Groq, free tier", "timer": "its own", "waited_in_the_queue_p50_s": 0.2}
ORIGINAL |= {"p50_s": 0.3, "p95_s": 0.5, "tokens": {"in": 500, "out": 150, "thinking": 100}}
APP = Frame(*frame(make_card.ROOT / make_card.CASES))
PRICES = {"models": [make_card.prices_now()["original"]], "offers": []}
CHEAP = {"model": "tiny", "provider": "Groq", "in": 0.01, "out": 0.02, "seen": "x", "source": "x"}
COMPANIES = {"apps": {"documind": {"sends_questions_to": ["Groq"], "allows": []}}, "terms": []}


def good_replies():
    """A reply that satisfies each case: one word of every group it needs."""
    return {
        c["id"]: json.dumps(
            {"question": " ".join(g[0] for g in c["has"]) + " ?", "asks_for_opinion": c.get("asks_for_opinion")}
        )
        for c in must_pass_cases(make_card.ROOT / make_card.CASES)
    }


def after(book, kind, body):
    return [*book, Entry.after(book[-1] if book else None, kind, body, "2026-12-26T12:00:00Z")]


@pytest.fixture
def lists(monkeypatch):
    """The two lists with one cheap model in them, whose terms are as given."""

    def made(use="yes"):
        terms = [{"company": "Groq", "models": ["tiny"], "use": use}] if use else []
        files = {
            announce_rungs.PRICES: PRICES | {"offers": [CHEAP]},
            announce_rungs.COMPANIES: COMPANIES | {"terms": terms},
        }
        monkeypatch.setattr(announce_rungs, "_of", files.__getitem__)

    return made


def skipped(lists):
    lists(None)
    return after([], *announce_rungs.rung_1(DATASET, SHARP, ORIGINAL, []))


def test_when_nobody_may_be_asked_the_rung_is_skipped_with_the_reason_for_each(lists):
    lists(None)
    kind, body = announce_rungs.rung_1(DATASET, SHARP, ORIGINAL, [])
    assert kind == "decision" and body["outcome"] == "skipped" and all(body[k] for k in NEEDED[kind])
    (one,) = body["looked_at"]
    assert one["cost"] < 1 / 3 and one["in_the_way"] == ["nobody has read what Groq's terms say about this model"]
    assert "Of 1 offers on the price list, 1 could cost at most 33%" in body["why"] and "tiny at Groq" in body["why"]
    assert set(body["lists"]) == {"config/prices.json", "config/companies.json"}
    assert body["original"]["tokens"]["thinking"] == 100 and body["original"]["questions"] == 100
    assert standing(after([], kind, body), "documind/rewrite", "sha256:d") == {1: "skipped"}


def test_one_that_qualifies_is_announced_before_it_is_asked(lists):
    lists()
    kind, body = announce_rungs.rung_1(DATASET, SHARP, ORIGINAL, [])
    assert kind == "preregister" and all(body[k] for k in NEEDED[kind]) and body["candidates"] == [CHEAP]
    book = after([], kind, body)
    assert plan_of(book, "documind/rewrite", "sha256:d", 1).body["places"] == 1
    with pytest.raises(NotReady, match="another try needs new questions"):
        announce_rungs.rung_1(DATASET, SHARP, ORIGINAL, book)
    with pytest.raises(NotReady, match="rung 1 comes first"):
        announce_rungs.rung_2(DATASET, SHARP, book)


def test_a_skipped_rung_opens_again_when_the_owner_says_yes(lists):
    book = skipped(lists)
    lists()
    assert announce_rungs.rung_1(DATASET, SHARP, ORIGINAL, book)[0] == "preregister"


def test_the_real_lists_give_an_answer_for_every_model():
    _, body = announce_rungs.rung_1(DATASET, SHARP, ORIGINAL, [])
    assert len(body["looked_at"]) >= 10 and body["lists"]["config/prices.json"].startswith("sha256:")


def test_an_original_whose_thinking_was_not_counted_is_measured_again(lists):
    lists()
    with pytest.raises(NotReady, match="measure it again"):
        announce_rungs.rung_1(DATASET, SHARP, ORIGINAL | {"tokens": {"in": 1, "out": 1, "thinking": None}}, [])


def test_an_original_that_was_timed_on_other_questions_does_not_count(lists):
    lists()
    with pytest.raises(NotReady, match="other questions"):
        announce_rungs.rung_1(DATASET, SHARP, ORIGINAL | {"dataset": "sha256:rehearsal"}, [])


def test_the_search_is_announced_after_rung_1_and_opens_no_goldens(lists):
    with pytest.raises(NotReady, match="rung 1 comes first, and the ledger has it as: nothing"):
        announce_rungs.rung_2(DATASET, SHARP, [])
    book = skipped(lists)
    body = announce_rungs.rung_2(DATASET, SHARP, book)
    assert all(body[k] for k in NEEDED["preregister"]) and body["search"]["questions_asked_at_most"] == 600
    assert (body["places"], body["on"]["questions"]) == (1, 100)
    with pytest.raises(Closed, match="0 open plans"):  # the exam looks for a plan by its data
        plan_for(after(book, "preregister", body), "sha256:d", {"dataset": "sha256:d"})


def test_what_the_original_needs_is_fixed_before_the_search(lists):
    """Timed again afterwards, on a slow day, it would be easier to beat."""
    body = announce_rungs.rung_2(DATASET, SHARP, skipped(lists))
    assert body["original"]["p95_s"] == 0.5 and body["original"]["timer"] == "its own"
    assert "in the first result." in body["eval"]
    price = PRICES["models"][0]
    assert body["limits"]["p95_s"] == 0.55 and body["limits"]["usd_for_a_million_questions"] == pytest.approx(
        (500 * price["in"] + 150 * price["out"]) / 3, abs=0.01
    )
    # 3 of 100 are 3 points, and less than 3 are asked for
    assert "at most 2 of 100" in body["bar"] and "at most 2 of 60" in body["bar"] and "at most 4 of 100" in body["bar"]


@pytest.mark.parametrize(
    ("dataset", "scores", "why"),
    [
        ({"teacher": "scripted"}, {}, "rehearsal"),
        ({"by_source": {"train": {"real": 1}}}, {}, "real people"),
        ({}, {"part": "golden"}, "not the development questions"),
    ],
)
def test_neither_rung_is_announced_for_what_can_not_count(lists, dataset, scores, why):
    book = skipped(lists)
    with pytest.raises(NotReady, match=why):
        announce_rungs.rung_1(DATASET | dataset, SHARP | scores, ORIGINAL, [])
    with pytest.raises(NotReady, match=why):
        announce_rungs.rung_2(DATASET | dataset, SHARP | scores, book)


def test_the_plan_says_what_the_bar_file_says():
    text = (make_card.ROOT / announce_rungs.BARS).read_text(encoding="utf-8")
    bars = {b["id"].partition(".")[2]: b["value"] for b in json.loads(text)["bars"]}
    assert (bars["about"], bars["exact"], bars["opinion"]) == (-0.03, -0.05, -0.05)
    assert (make_card.RULE.margin, make_card.EXTRA_MARGIN, make_card.RULE.latency) == (0.03, 0.05, bars["time"])
    assert make_card.RULE.cost == pytest.approx(bars["cost"], abs=1e-4)
    search = announce_rungs.SEARCH
    said = (
        search["library"],
        f"{search['questions_asked_at_most']} questions",
        f"{search['choosing_questions']} of them",
    )
    assert all(s in text for s in said) and "three best" in text and search["finalists"] == 3


def sha(text):
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


TALK = Dialogue(
    "d1-0",
    "lease",
    "p",
    "p1",
    "English",
    ("pronoun",),
    (("user", "Is Pelikan House let?"), ("assistant", "Yes."), ("user", "since when?")),
    "Since when?",
    "a b",
)
WORDS = Swap(APP, put_back({"opening": "Say the last message in full.", "ending": "Reply with JSON."}, APP))


TALK = replace(TALK, meant="Since when is Quellenhof let?")
TRY = {
    "words": "sha256:y", "questions": ["r"], "scores": [1.0], "faults": {}, "shown": True, "searched": ["since when"],
    "new": {"opening": "Say it.", "ending": "JSON"}, "replies": ['{"question": "Since when is Zanzibar let?"}'],
}  # fmt: skip


def swapped(opening):
    return Swap(APP, put_back({"opening": opening, "ending": "JSON"}, APP))


def scored(i, finds):
    """`finds`: name -> one question in how many goes wrong."""
    right = {w: not every or i % every != 0 for w, every in finds.items()}
    return {
        "id": str(i), "scored": True, "answerable": True, "lean": "pronoun", "hit": right,
        "rank": {w: 1 if r else None for w, r in right.items()}, "opinion": dict.fromkeys(finds, False),
    }  # fmt: skip


@pytest.fixture
def tried(tmp_path, lists):
    """What the jobs of rung 2 leave behind, and the ledger with its plan."""
    book = skipped(lists)
    book = after(book, "preregister", announce_rungs.rung_2(DATASET, SHARP, book))

    def made(finds=None, words=WORDS, cases=None, loads=((1, 0.2, 5.0), (8, 0.4, 8.0)), notes=(), tries=(), **more):
        finds = {"teacher": 0} | (finds or {"as_it_is": 5, "words-1": 50})
        lines = {
            f"must-pass-{n}.jsonl": [{"request_id": k, "text": v} for k, v in (cases or good_replies()).items()]
            for n in finds
            if n != "teacher"
        }
        lines["dev-scores.jsonl"] = [scored(i, finds) for i in range(100)]
        turn = {
            "request_id": "r",
            "run_id": "d1-0-1",
            "prompt": [{"role": "user", "content": f"{APP.opening}Pelikan{APP.ending}"}],
        }
        lines |= {"train.jsonl": [turn], "dialogues.jsonl": [asdict(replace(TALK, meant="", answer=""))]}
        lines |= {"notes.jsonl": notes or [asdict(TALK)], "tries.jsonl": tries}
        text = {n: "".join(json.dumps(x) + "\n" for x in rows) for n, rows in lines.items()}
        steps = [{"in_flight": n, "p95_s": p, "questions_per_s": q} for n, p, q in loads]
        candidates = {
            n: {
                "model": {"name": n, "trained": False}, "answers": f"sha256:{n}", "loads": steps,
                "must_pass": sha(text[f"must-pass-{n}.jsonl"]), "words": None if n == "as_it_is" else words.body(),
            }
            for n in finds if n != "teacher"
        }  # fmt: skip
        rung = {"rung": 2, "plan": book[-1].hash, "rehearsal": False, "dataset": "sha256:d", "candidates": candidates}
        rung |= {"loads_asked": [n for n, _, _ in loads], "minutes": 90.0, "search": {"thrown_away_for_copied_text": 2}}
        rung |= {n: sha(text[f"{n}.jsonl"]) for n in ("notes", "tries")}
        about = {"part": "dev", "dataset": "sha256:d", "scores": sha(text["dev-scores.jsonl"])}
        about |= {"answers": {n: f"sha256:{n}" for n in candidates}}
        whole = {
            "dataset.json": DATASET, "original.json": ORIGINAL, "rung.json": rung, "dev-summary.json": about,
        }  # fmt: skip
        for name, change in more.items():
            whole[name] = whole[name] | change
        for name, body in (text | {n: json.dumps(b) for n, b in whole.items()}).items():
            (tmp_path / name).write_text(body, encoding="utf-8", newline="\n")
        return announce_rungs.Found([tmp_path]), book[-1]

    made.book = book
    return made


def test_better_instructions_that_hold_every_condition_pass(tried):
    files, plan = tried()
    made = announce_rungs.judged(files, plan)
    assert (made["chosen"], made["outcome"]) == ("words-1", "passed")
    assert (
        made["candidates"]["as_it_is"]["outcome"] == "missed" and made["candidates"]["words-1"]["words"] == WORDS.body()
    )
    body = announce_rungs.result(made, plan, "results/x.json")
    book = after(tried.book, "result", body)
    assert standing(book, "documind/rewrite", "sha256:d") == {1: "skipped", 2: "passed"}
    assert "since when" not in json.dumps(made).lower()


@pytest.mark.parametrize(
    ("more", "chosen", "said"),
    [
        ({"finds": {"as_it_is": 0, "words-1": 50}}, "as_it_is", "passed"),  # it needs no other words
        ({"finds": {"as_it_is": 5, "words-1": 10}}, "words-1", "missed"),
        ({"finds": {"as_it_is": 5}}, "as_it_is", "missed"),  # the search brought nothing
        ({"cases": good_replies() | {"subject-1": "not json"}}, "words-1", "missed"),
        ({"cases": good_replies() | {"negation-1": "not json"}}, "words-1", "passed"),  # only reported
        ({"loads": ((1, 0.7, 5.0),)}, "words-1", "missed"),
        ({"loads": ((1, 0.2, 0.5),)}, "words-1", "missed"),  # quick, and dearer than the original
        ({"rung.json": {"loads_asked": [1, 8, 32]}}, "words-1", "undecided"),  # no time was left for the last load
        ({"rung.json": {"loads_asked": [1, 8, 32]}, "finds": {"as_it_is": 5}}, "as_it_is", "missed"),
    ],
)
def test_what_the_rung_comes_to(tried, more, chosen, said):
    made = announce_rungs.judged(*tried(**more))
    assert (made["chosen"], made["outcome"]) == (chosen, said)


@pytest.mark.parametrize(
    ("more", "why"),
    [
        ({"rung.json": {"rehearsal": True}}, "not tried under entry 2"),
        ({"rung.json": {"plan": "another"}}, "not tried under entry 2"),
        ({"dev-summary.json": {"dataset": "sha256:x"}}, "about other questions"),
        ({"dev-summary.json": {"scores": "sha256:x"}}, "belongs to another summary"),
        ({"dev-summary.json": {"answers": {"as_it_is": "sha256:as_it_is", "words-1": "sha256:x"}}}, "other answers"),
        ({"dataset.json": {"teacher": "scripted"}}, "rehearsal"),
        ({"dataset.json": {"by_source": {"dev": {"real": 1}}}}, "real people"),
        (
            {"words": Swap(APP, put_back({"opening": "As in: is Pelikan House let?", "ending": "JSON"}, APP))},
            "breaks a rule",
        ),
        ({"words": Swap(Frame("Else", ""), WORDS.new)}, "other words than DocuMind's"),
        ({"rung.json": {"notes": "sha256:x"}}, "notes.jsonl is that of another search"),
        ({"rung.json": {"tries": "sha256:x"}}, "tries.jsonl is that of another search"),
        ({"words": swapped("As in Quellenhof.")}, "breaks a rule"),  # in a note, and in no recorded conversation
        ({"words": swapped("As in Zanzibar."), "tries": [TRY]}, "breaks a rule"),  # in a reply it was shown
        ({"original.json": {"dataset": "sha256:x"}}, "original was timed on other questions"),
        ({"original.json": {"p95_s": 0.9}}, "not the measurement of the original that the plan names"),
    ],
)
def test_what_does_not_belong_together_or_copies_somebody_is_refused(tried, more, why):
    with pytest.raises(NotReady, match=why):
        announce_rungs.judged(*tried(**more))


def test_what_was_to_be_reported_without_a_bar_is(tried):
    """The bar file names it: how often an asked-for opinion is seen, what was thrown away, what the cards cost."""
    files, plan = tried()
    made = announce_rungs.judged(files, plan)
    assert made["card_hours"] == 1.5 and made["search"]["thrown_away_for_copied_text"] == 2
    assert made["candidates"]["words-1"]["sees_opinions"] is None  # nobody in this made-up set asks for one
    (files.path("dev-scores.jsonl")).write_text(
        "".join(json.dumps(r | {"lean": "opinion"}) + "\n" for r in files.many("dev-scores.jsonl")), encoding="utf-8"
    )
    summary = files.one("dev-summary.json") | {"scores": sha(files.path("dev-scores.jsonl").read_text("utf-8"))}
    files.path("dev-summary.json").write_text(json.dumps(summary), encoding="utf-8")
    made = announce_rungs.judged(files, plan)
    assert made["candidates"]["words-1"]["sees_opinions"] == (0.0, 100) == made["original"]["sees_opinions"]
    said = announce_rungs.result(made, plan, "results/x.json")["metrics"]
    assert said["sees_opinions"] == {"original": (0.0, 100), "words-1": (0.0, 100), "as_it_is": (0.0, 100)}
    assert said["card_hours"] == 1.5


def test_scores_for_some_of_the_questions_are_refused(tried, monkeypatch):
    files, plan = tried()
    monkeypatch.setitem(plan.body["on"], "questions", 101)
    with pytest.raises(NotReady, match="100 questions were scored, and the plan is for 101"):
        announce_rungs.judged(files, plan)


def test_a_hosted_model_pays_for_its_own_hidden_words(lists):
    lists()
    kind, body = announce_rungs.rung_1(DATASET, SHARP, ORIGINAL, [])
    (plan,) = after([], kind, body)
    c = {"model": {"model": "tiny", "provider": "Groq", "via": None}}
    c["hosted"] = {"p95_s": 1.0, "tokens": {"in": 500, "out": 4000, "thinking": 3900}}
    got = announce_rungs._cost_and_time(c, plan, ORIGINAL)
    price = PRICES["models"][0]
    assert got["cost"] == pytest.approx((500 * 0.01 + 4000 * 0.02) / (500 * price["in"] + 150 * price["out"]))
    assert got["time"] == 2.0


def test_the_rungs_and_the_exam_count_alike():
    finds = dict.fromkeys(make_card.NAMES, 0) | {"teacher": 3, "student": 7}
    rows = [scored(i, finds) | {"lean": "opinion" if i % 4 == 0 else "short"} for i in range(60)]
    exam = make_card.scores({"places": 1, "goldens": rows})
    for who in ("teacher", "student"):
        mine = rates(rows, who, 1)
        assert all(
            mine[k][0] == pytest.approx(sum(exam[k][who]) / len(exam[k][who])) for k in ("about", "exact", "opinion")
        )


def test_nothing_is_written_unless_it_is_asked_for(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    for name, body in {"dataset.json": DATASET, "dev-summary.json": SHARP, "original.json": ORIGINAL}.items():
        (folder / name).write_text(json.dumps(body))
    wrote = []
    monkeypatch.setattr(announce_rungs, "record", lambda *a: wrote.append(a) or Entry.after(None, *a, "2026-12-26"))
    args = ["existing", *(str(folder / n) for n in ("dataset.json", "dev-summary.json", "original.json"))]
    announce_rungs.main(args)
    assert wrote == [] and "Only shown" in capsys.readouterr().out
    announce_rungs.main([*args, "--write"])
    assert [kind for kind, _ in wrote] == ["decision"]
