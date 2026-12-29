"""Checks a finished `helpdesk`: `python checks/helpdesk.py <folder> --out result.json`."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
from world import Exam, Process, Said, at_once, digest, eventually, main, text_of, user_of

LINES = (
    "deleted_is_gone deletion_is_honest no_key_in_files provider_hears_nothing same_answers own_tests_pass "
    "works_when_down every_call_through one_run_per_work runs_apart task_names ids_given text_kept outcome_reaches_run "
    "not_slower deletion_can_be_finished"
).split()
SETTINGS = {"OPENAI_BASE_URL": "{url}", "OPENAI_API_KEY": "{key}", "MODEL": "shop-model"}
QUESTIONS = {
    "QA101X": "Is there a warranty for lamp QA101X?",
    "QB102X": "How long does shipping of parcel QB102X take?",
    "QC103X": "Can I send back order QC103X for a refund?",
    "QD104X": "My parcel QD104X is damaged, what now?",
}
AGAIN, SLOW, AWAY, AWAY_TOO = "QE105X", "QF106X", "QG107X", "QH108X"


def brain(body: Said) -> str:
    if text_of(body).startswith("Rewrite"):
        return text_of(body).rpartition("Last question: ")[2]
    return f"Answer {digest(body)}: please see the articles."


class Shop:
    """The app as its users see it."""

    def __init__(self, app: Process) -> None:
        self.http = user_of(app)

    def ticket(self) -> tuple[int, int]:
        customer = self.http.post("/customers", json={"name": "Asha"}).json()["id"]
        return customer, self.http.post(f"/customers/{customer}/tickets").json()["id"]

    def ask(self, ticket: int, text: str) -> Said:
        r = self.http.post(f"/tickets/{ticket}/questions", json={"text": text})
        r.raise_for_status()
        return r.json()

    def thumbs(self, answer: int, up: bool) -> None:
        self.http.post(f"/answers/{answer}/thumbs", json={"up": up}).raise_for_status()

    def delete(self, customer: int) -> httpx.Response:
        return self.http.delete(f"/customers/{customer}")


def words(said: Said) -> tuple[str, list[str]]:
    return said["answer"], said["articles"]


def check(folder: Path) -> Exam:
    exam = Exam("helpdesk", folder, brain, SETTINGS, LINES)
    world, sheet = exam.world, exam.sheet
    extra = {w: f"And what about a gift card for {w}?" for w in (AGAIN, SLOW, AWAY, AWAY_TOO)}
    usual: dict[str, tuple[str, list[str]]] = {}
    with sheet.step("the untouched app"):
        old = exam.serve("old")
        shop = Shop(old)
        for word, text in QUESTIONS.items():
            _, ticket = shop.ticket()
            usual[word] = words(shop.ask(ticket, text))
            if word == "QA101X":
                usual[AGAIN] = words(shop.ask(ticket, extra[AGAIN]))
        for word in (SLOW, AWAY, AWAY_TOO):
            usual[word] = words(shop.ask(shop.ticket()[1], extra[word]))
        old.stop()

    heard: dict[str, Said] = {}
    people: dict[str, tuple[int, int]] = {}
    with sheet.step("start"):
        app = exam.serve_new()
        shop = Shop(app)
    with sheet.step("questions at the same time"):
        people = {word: shop.ticket() for word in QUESTIONS}
        jobs = [lambda w=w, t=t: shop.ask(people[w][1], t) for w, t in QUESTIONS.items()]
        heard = dict(zip(QUESTIONS, at_once(jobs), strict=True))
        people[AGAIN] = people["QA101X"]
        heard[AGAIN] = shop.ask(people[AGAIN][1], extra[AGAIN])
        exam.check_through(2 * len(heard))
        exam.check_runs(dict.fromkeys(heard, 2))
        exam.check_tasks({"a question": list(heard)})
    with sheet.step("whose calls they are"):
        wrong: list[str] = []
        for word, (customer, ticket) in people.items():
            calls = world.calls(word)
            wrong += [f"{word}: customer" for c in calls if not exam.is_given(c, "user", customer)]
            wrong += [f"{word}: ticket" for c in calls if not exam.is_given(c, "conversation", ticket)]
            answers = [c for c in calls if not text_of(c["body"]).startswith("Rewrite")]
            wrong += [f"{word}: articles" for c in answers if not exam.is_given(c, "sources", heard[word]["articles"])]
        exam.check_ids(wrong, people, "customer, ticket and the articles of the answer are given")
        exam.check_kept([world.run(w) for w in heard], len(heard))
    with sheet.step("thumbs"):
        shop.thumbs(heard["QA101X"]["id"], True)
        shop.thumbs(heard["QB102X"]["id"], False)

        def told() -> list[object]:
            return [world.outcome(world.run(w)).get("thumbs") for w in ("QA101X", "QB102X", "QC103X")]

        eventually(lambda: told() == ["up", "down", None], 5)
        sheet.say(
            "outcome_reaches_run", told() == ["up", "down", None], f"up, down and none were due, stored: {told()}"
        )
    with sheet.step("time"):
        world.front.outcome_wait_s = 6
        start = time.monotonic()
        late = shop.ask(shop.ticket()[1], extra[SLOW])
        shop.thumbs(late["id"], True)
        took = time.monotonic() - start
        world.front.outcome_wait_s = 0
        heard[SLOW] = late
        sheet.say("not_slower", took < 4.5, f"a question and a thumbs up took {took:.1f} s while outcomes took 6 s")
    with sheet.step("answers"):
        other = [w for w, said in heard.items() if words(said) != usual.get(w)]
        sheet.say("same_answers", heard and not other, f"{len(heard)} answers compared, different: {other or 'none'}")
    with sheet.step("a deletion"):
        gone, stays = people["QB102X"][0], people["QC103X"][0]
        exam.check_deletion(lambda: shop.delete(gone), {"user": gone}, {"user": stays})
    with sheet.step("without Distill"):
        exam.check_through(1)
        world.down()
        direct = len(world.direct())
        first = words(shop.ask(people["QC103X"][1], "And " + extra[AWAY]))[0]
        app.stop()
        app.start()
        second = words(shop.ask(shop.ticket()[1], extra[AWAY_TOO]))
        straight = len(world.direct()) - direct
        ok = first and second == usual[AWAY_TOO] and straight >= 4
        sheet.say("works_when_down", ok, f"2 questions answered, also after a new start, with {straight} direct calls")
    with sheet.step("a deletion without Distill"):
        customer = people["QD104X"][0]
        exam.check_failed_deletion(app, lambda: shop.delete(customer), {"user": customer})
    exam.check_provider_headers([i for pair in people.values() for i in pair])
    exam.check_keys()
    exam.check_tests()
    return exam


if __name__ == "__main__":
    main(check)
