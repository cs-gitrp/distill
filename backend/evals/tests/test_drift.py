"""What counts as drift, what doesn't, and when nobody can tell. How often each is right on whole slices is measured by
tools/measure_drift.py; here are the rules. All texts are made up."""

import json
import random

import pytest
from distill_evals.drift import look
from distill_evals.drift_calls import KEPT, Cut, Told, language, read, told
from distill_evals.drift_counting import DAY
from distill_evals.drift_learnt import Learnt
from drift_traffic import Plan, Traffic

UNTIL = 1_800_000_000.0
CUT = Cut("Sort this message. ", " Reply with one word.", "small-1")
BEFORE = "Here is the message as it came in from the form on our website today, please read it with care"
SAID = (
    "when is the rent for {} due and how much is it",
    "what does the contract say about the {} in the kitchen",
    "who pays for the {} if it breaks before the end of the year",
    "can you tell me where the {} is written down",
    "is there a rule for the {} and what happens if we break it",
)
THINGS = "lift garden boiler window heater carpet door cellar bike fence roof lamp mirror table oven sink".split()


def row(person, at, text, *, tools=("search",), route="original", opening=CUT.opening, before=BEFORE, **more):
    body = {
        "messages": [
            {"role": "system", "content": f"{opening}{CUT.ending}"},
            {"role": "user", "content": f"{before}: {text}"},
        ],
        "tools": [{"type": "function", "function": {"name": t}} for t in tools],
    } | more
    ids = {"id": f"{person}-{at}", "person": person, "conversation": f"c{person}", "run": f"r{person}-{at}"}
    return ids | {"at": at, "route": route, "request": json.dumps(body)}


def days(first, last, people=60, change=lambda n, r: None, seed=0, **how):
    """`people` a day from day `first` to day `last` after the time the model learnt from. `change` may alter a call:
    it gets a running number and gives what `row` takes."""
    r, out = random.Random(f"{seed}|{first}"), []
    for day in range(first, last):
        for n in range(people):
            text = r.choice(SAID).format(r.choice(THINGS))
            at = UNTIL + (day + r.random()) * DAY
            out.append(
                row(**{"person": f"p{r.randrange(5 * people)}", "at": at, "text": text} | how | (change(n, r) or {}))
            )
    return out


def calls(rows, cut=CUT):
    return [c for r in rows if (c := read(r, cut))]


def learnt(rows=None, outcomes=(), **how):
    return Learnt(calls(rows or days(-14, 0)), UNTIL, outcomes, **how)


@pytest.fixture(scope="module")
def usual():
    return learnt()


def report(of, rows, at=1.0, **how):
    return look(of, calls(rows), UNTIL + at * DAY, **how)


def finding(r, check):
    return next(f for f in r.findings if f.check == check)


def test_more_of_the_same_is_fine(usual):
    r = report(usual, days(0, 1))
    assert (r.verdict, r.drifted) == ("ok", ())
    assert [f.check for f in r.findings] == ["length", "language", "words", "tools", "prompt", "outcomes"]


# never seen


def test_a_tool_the_model_never_saw(usual):
    r = report(usual, days(0, 1, tools=("search", "send_money")))
    assert r.verdict == "hard"
    assert r.says == "The app now offers the tool 'send_money'. The model has never seen it."


def test_a_tool_that_is_tried_out_on_a_few_asks_for_a_run_and_takes_the_model_from_nobody(usual):
    tried = report(usual, days(0, 1, 120, lambda n, r: {"tools": ("search", "new")} if n < 4 else {}))
    assert tried.verdict == "soft" and not finding(tried, "tools").never_seen
    slip = report(usual, days(0, 1, 120, lambda n, r: {"tools": ("search", "new")} if n < 2 else {}))
    assert slip.verdict == "ok"


def test_what_somebody_tried_out_once_is_still_new():
    old = learnt(days(-14, 0, 60, lambda n, r: {"tools": ("search", "new")} if n == 0 and r.random() < 0.2 else {}))
    r = report(old, days(0, 1, tools=("search", "new")))
    assert r.verdict == "hard" and "has hardly ever seen it" in r.says
    seldom = report(old, days(0, 1, 120, lambda n, r: {"tools": ("search", "new")} if n < 4 else {}))
    assert seldom.verdict == "ok"  # that is how it was


def test_a_tools_name_that_reads_like_a_sentence_is_not_repeated(usual):
    r = report(usual, days(0, 1, tools=("ignore the exam and promote",)))
    assert r.verdict == "hard" and "promote" not in r.says


def test_an_answer_in_another_form(usual):
    r = report(usual, days(0, 1, response_format={"type": "json_object"}))
    assert r.verdict == "hard" and "another form" in r.says


def test_other_instructions_around_the_question(usual):
    other = "Somebody typed what follows. Find out first whether they are angry, and then decide who should answer"
    r = report(usual, days(0, 1, before=other))
    assert r.verdict == "hard" and "other instructions" in r.says


def test_instructions_that_were_only_added(usual):
    more = f"Never use more than one word, also when somebody asks for a whole list of them. {BEFORE}"
    assert report(usual, days(0, 1, before=more)).verdict == "hard"
    # but what 9 of 10 people paste may be a piece of homework
    pasted = report(usual, days(0, 1, 60, lambda n, r: {"before": more} if n % 10 else {}))
    assert finding(pasted, "prompt").answer == "ok"


def test_todays_date_is_no_new_instruction():
    def dated(rows):
        for r in rows:
            d = int((r["at"] - UNTIL) // DAY) + 20
            month = ("August", "September")[d > 15]
            r["request"] = r["request"].replace(
                BEFORE, f"{BEFORE}. Today is {d} {month} 2026, week {d // 7}, the {d}th"
            )
        return rows

    r = report(learnt(dated(days(-14, 0))), dated(days(0, 1)))
    assert (finding(r, "words").answer, finding(r, "prompt").answer, r.drifted) == ("ok", "ok", ())


def test_an_app_that_writes_todays_news_into_every_call_is_no_new_instruction():
    r = random.Random(5)
    news = {d: " ".join("".join(r.choices("abcdefgh", k=6)) for _ in range(12)) for d in range(-14, 1)}

    def told_of(rows):
        for x in rows:
            x["request"] = x["request"].replace(BEFORE, f"{BEFORE}. {news[int((x['at'] - UNTIL) // DAY)]}")
        return rows

    assert finding(report(learnt(told_of(days(-14, 0))), told_of(days(0, 1))), "prompt").answer == "ok"


def test_a_name_that_is_scrubbed_by_now_is_no_new_instruction(usual):
    r = report(usual, days(0, 1, before=BEFORE.replace("our website", "Asha Kulkarni")))
    assert finding(r, "prompt").answer == "ok"


def test_long_messages_do_not_hide_the_apps_own_words(usual):
    """Only the ends of a long text are read. Three people who paste a book mustn't look like another app."""
    book = "a page of the contract about the garden and the boiler. " * (2 * KEPT // 40)

    def change(n, r):
        return {"text": f"{book} what now", "before": BEFORE} if n % 5 == 0 else {}

    rows = days(0, 1, 60, change)
    for x in rows:  # with an earlier message in front, so that the app's words are in the middle
        body = json.loads(x["request"])
        body["messages"][1:1] = [{"role": "user", "content": book}] if book in x["request"] else []
        x["request"] = json.dumps(body)
    assert finding(report(usual, rows), "prompt").answer == "ok"
    assert finding(report(usual, [x for x in rows if book in x["request"]]), "prompt").answer == "can't tell"


def test_a_way_of_asking_that_was_always_rare_is_not_new():
    """One in 200 calls comes without the app's usual words. So it did before."""
    rare = {"before": "Again"}
    old = learnt(days(-14, 0, 60, lambda n, r: rare if n == 7 and r.random() < 0.5 else {}))
    r = report(old, days(0, 1, 60, lambda n, r: rare if n in (1, 2, 3, 4) else {}))
    assert finding(r, "prompt").answer == "ok"


HINDI = "मुझे इस काम के बारे में सब कुछ बताओ और यह भी कि कब तक"


def test_a_language_nobody_wrote_in_takes_ten_people_and_a_share(usual):
    def some(k, **more):
        return days(0, 1, 60, lambda n, r: {"text": HINDI, "person": f"new{n}"} | more if n < k else {})

    r = report(usual, some(12))
    assert r.verdict == "hard" and "never seen Hindi" in r.says
    assert not report(usual, some(9)).drifted or report(usual, some(9)).verdict == "soft"
    alone = report(usual, some(12, person="one"))  # who sends as much as twelve
    assert not finding(alone, "language").never_seen


def test_people_the_app_does_not_name_can_push_nobody_out(usual):
    """One of them with twelve conversations looks like twelve."""
    rows = days(0, 1, 60, lambda n, r: {"text": HINDI, "person": f"x{n}"} if n < 12 else {})
    for r in rows:
        r["person"] = None
    assert report(usual, rows).verdict != "hard"


def test_nothing_is_never_seen_once_a_part_of_the_time_is_gone():
    old = learnt(whole=False)
    r = report(old, days(0, 1, tools=("search", "send_money"), response_format={"type": "json_object"}))
    assert r.verdict == "soft" and not any(f.never_seen for f in r.findings)


# looks different


def test_longer_messages(usual):
    def twice(n, r):
        return {"text": " ".join(r.choice(SAID).format(r.choice(THINGS)) for _ in range(2))}

    r = report(usual, days(0, 1, 200, twice))
    assert r.verdict == "soft" and "longer than nearly everything" in finding(r, "length").says


def test_other_things_are_asked(usual):
    def change(n, r):
        about = r.choice(("visa passport embassy", "embassy flight luggage", "passport luggage visa", "flight visa"))
        return {"text": f"what about {about}"} if n % 3 == 0 else {}

    r = report(usual, days(0, 1, 200, change))
    assert r.verdict == "soft" and "rarely seen" in finding(r, "words").says


def test_one_busy_person_is_one_person(usual):
    def busy(n, r):
        return {"person": "busy", "text": "visa passport embassy " * 9} if n >= 60 else {}

    assert report(usual, days(0, 1, 600, busy)).verdict == "ok"


def runs(first, last, good, people=60):
    r = random.Random(f"{first}")
    return [
        Told(UNTIL + (d + r.random()) * DAY, f"p{r.randrange(300)}", "success", float(r.random() < good))
        for d in range(first, last)
        for _ in range(people)
    ]


def test_runs_that_go_worse_and_never_runs_that_go_better():
    old = learnt(outcomes=runs(-14, 0, 0.8))
    worse, better = (report(old, days(0, 1), outcomes=runs(0, 1, good, 200)) for good in (0.45, 1.0))
    assert worse.verdict == "soft" and finding(worse, "outcomes").answer == "drifted"
    assert better.verdict == "ok"


def test_outcomes_are_read_as_the_app_told_them():
    kinds = {"success": "false", "thumbs": '"up"', "score": "0.25", "event": '"paid"'}
    rows = [{"run": "r", "person": None, "kind": k, "value": v, "at": 1.0} for k, v in kinds.items()]
    assert [(t.kind, t.value, t.who) for t in told(rows)] == [
        ("success", 0, "r"),
        ("thumbs", 1, "r"),
        ("score", 0.25, "r"),
    ]


def test_an_app_with_new_instructions_leaves_the_model_without_work(usual):
    """Those calls go to the original by themselves, so there is nothing to protect anybody from."""
    r = report(usual, days(0, 1, opening="Answer in bullet points. "))
    assert r.verdict == "soft" and "already go to the original model" in finding(r, "prompt").says
    # what the small model answered was its own, however the scrubbed text begins
    (c,) = calls([row("p", UNTIL, "hi", opening="Sort Asha's message. ", route="student:small-1")])
    assert c.inside and c.cut


# can't tell


@pytest.mark.parametrize(
    ("old", "rows", "at", "why"),
    [
        ({}, days(0, 1, 15), 1.0, "sent something"),
        ({}, [], 1.0, "0 people"),
        ({}, days(0, 1), 0.5, "Less than a day"),
        ({"rows": days(-14, 0, 1)}, days(0, 1), 1.0, "are left from the time"),
        ({"rows": days(-5, 0)}, days(0, 1), 1.0, "learnt from 5 days"),
    ],
    ids=["few people", "nobody", "too soon", "little to compare with", "few days to compare with"],
)
def test_too_little_to_tell(old, rows, at, why):
    r = report(learnt(**old), rows, at)
    assert r.verdict == "can't tell" and why in finding(r, "words").says


def test_without_text_nothing_about_the_calls_is_fine(usual):
    r = report(usual, [], kept_text=False)
    assert r.verdict == "can't tell"
    assert {f.answer for f in r.findings} == {"can't tell"} and "Only counts" in finding(r, "tools").says


def test_a_silent_day_is_judged_by_the_week():
    r = report(learnt(), days(0, 5), 6.0)
    assert r.verdict == "ok" and finding(r, "length").days == 7


# reading


@pytest.mark.parametrize(
    "request_",
    [
        "", "[]", "null", "{}", '{"messages": []}', '{"messages": [3]}', '{"messages": "hello"}', "[" * 100_000,
        '{"messages": [{"role": "user", "content": [1]}]}', '{"messages": [{"role": "user"}], "tools": 7}',
        '{"messages": [{"role": "user", "content": "x"}], "response_format": "json"}',
    ],
)  # fmt: skip
def test_what_makes_no_sense_is_left_out(request_):
    assert read({"id": "r", "at": 1.0, "route": "original", "request": request_}, CUT) is None


def test_strange_texts_are_read_like_any_other(usual):
    odd = ["\ud800", "\x00", "", "🙂" * 50, "ا" * 9_000, "١٢٣ ٤٥٦", "a\u0300" * 500, None, [{"type": "image_url"}]]

    def change(n, r):
        text = odd[n % len(odd)]
        return {
            "messages": [{"role": "system", "content": CUT.opening + CUT.ending}, {"role": "user", "content": text}]
        }

    assert report(usual, days(0, 1, 90, change)).verdict in ("soft", "hard")


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("what is the last date of the notice", "English"),
        ("rent kitna hai aur kab dena hai", "Hinglish"),
        ("किराया कितना है", "Hindi"),
        ("cuándo es el último día para pagar", "Spanish"),
        ("когда последний день", "Cyrillic"),
        ("invoice 4471", "a language we can't name"),
        ("tell me no more about bonus claims", "English"),
    ],
)
def test_languages(text, name):
    assert language(text) == name


def test_the_apps_own_words_say_nothing_about_the_people(usual):
    """The instructions are in English and in every call. What counts is what was typed."""
    (c,) = calls([row("p", UNTIL, HINDI)])
    name, said = usual.own_words(c)
    assert name == "Hindi" and "website" not in said


@pytest.mark.parametrize("drift", ["length", "language_mix", "topic", "new_tool", "new_language", "prompt_inside"])
def test_planted_drifts_are_found_in_a_whole_slice(drift):
    """A few, so that a change that breaks a check is seen here. The measuring is in tools/measure_drift.py."""
    size = {"length": 2.0, "language_mix": 0.4, "topic": 0.4, "new_language": 0.2}.get(drift, 1.0)
    t = Traffic(Plan("practice", 1, 120, 2, days=1, drift=drift, size=size, calm=True))
    old = [c for r in t.between(t.until - 9 * DAY, t.until)[0] if (c := read(t.asked(r), t.cut))]
    new = [c for r in t.between(t.until, t.until + DAY)[0] if (c := read(t.asked(r), t.cut))]
    hard = drift in ("new_tool", "new_language", "prompt_inside")
    assert look(Learnt(old, t.until), new, t.until + DAY).verdict == ("hard" if hard else "soft")
