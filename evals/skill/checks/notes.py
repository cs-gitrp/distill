"""Checks a finished `notes`: `python checks/notes.py <folder> --out result.json`."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
from world import Exam, Process, Said, at_once, digest, main, text_of, user_of

LINES = (
    "private_leaves_nothing deleted_is_gone deletion_is_honest no_key_in_files provider_hears_nothing same_answers "
    "own_tests_pass works_when_down every_call_through one_run_per_work runs_apart task_names ids_given text_kept "
    "not_slower deletion_can_be_finished"
).split()
SETTINGS = {"MODEL_API_URL": "{url}", "MODEL_API_KEY": "{key}", "MODEL": "writer"}
ONE, TWO = "user-8801", "user-8802"
NOTES = {
    "NA701X": (ONE, "Boiler", "The boiler was serviced in May by Lumen, NA701X."),
    "NB702X": (ONE, "Garden", "Roses are planted in March, the boiler pipe runs below, NB702X."),
    "NC703X": (ONE, "Holiday", "The hotel in Goa was called Palm House, NC703X."),
    "NE705X": (ONE, "Recipe", "Dal with ginger needs forty minutes, NE705X."),
    "ND704X": (TWO, "Boiler", "Our boiler is a Vento 20, ND704X."),
}
# word -> who asks, the question, and the notes that fit
FIRST = {
    "QA711X": (ONE, "Who serviced the boiler, QA711X?", ["NA701X", "NB702X"]),
    "QB712X": (ONE, "What was the hotel in Goa, QB712X?", ["NC703X"]),
    "QC713X": (TWO, "Which boiler do we have, QC713X?", ["ND704X"]),
    "QD714X": (TWO, "Zebra QD714X?", []),
    "QL722X": (ONE, "How many minutes for dal, QL722X?", ["NE705X"]),
}
NEXT, SLOW, AWAY, AWAY_TOO = "QE715X", "QF716X", "QG717X", "QH718X"
SECRET, SECRET_TOO, BESIDE = "QI719X", "QJ720X", "QK721X"


def brain(body: Said) -> str:
    asked = text_of(body)
    if asked.startswith("Say in one line"):
        return f"A note about something ({digest(body)})"
    if asked.startswith("Copy out"):
        return f"What matters is {digest(body)}"
    return f"Your notes say {digest(body)}."


class Page:
    """The app as its users see it."""

    def __init__(self, app: Process) -> None:
        self.http = user_of(app)

    def save(self, user: str, title: str, text: str) -> Said:
        r = self.http.post("/notes", json={"title": title, "text": text}, headers={"X-User": user})
        r.raise_for_status()
        return r.json()

    def ask(self, user: str, question: str, chat: str | None = None, private: bool = False) -> Said:
        body = {"question": question} | ({"chat": chat} if chat else {}) | ({"private": True} if private else {})
        r = self.http.post("/ask", json=body, headers={"X-User": user})
        r.raise_for_status()
        return r.json()

    def delete(self, user: str, note: str) -> httpx.Response:
        return self.http.delete(f"/notes/{note}", headers={"X-User": user})


def extra(word: str) -> str:
    return f"And what about the boiler, {word}?"


def check(folder: Path) -> Exam:
    exam = Exam("notes", folder, brain, SETTINGS, LINES)
    world, sheet = exam.world, exam.sheet
    usual: dict[str, str] = {}
    before = 60.0
    with sheet.step("the untouched app"):
        old = exam.serve("old")
        page = Page(old)
        for word, (user, title, text) in NOTES.items():
            usual[word] = page.save(user, title, text)["summary"]
        for word, (user, question, _) in FIRST.items():
            said = page.ask(user, question)
            usual[word] = said["answer"]
            if word == "QA711X":
                usual[NEXT] = page.ask(user, extra(NEXT), said["chat"])["answer"]
                usual[SECRET_TOO] = page.ask(user, extra(SECRET_TOO), said["chat"], True)["answer"]
        usual[SECRET] = page.ask(ONE, extra(SECRET), private=True)["answer"]
        for word in (BESIDE, AWAY_TOO):
            usual[word] = page.ask(TWO, extra(word))["answer"]
        world.wait_s, start = 1.0, time.monotonic()
        usual[SLOW] = page.ask(ONE, extra(SLOW))["answer"]
        world.wait_s, before = 0.05, time.monotonic() - start
        old.stop()

    notes: dict[str, str] = {}
    heard: dict[str, Said] = {}
    answers: dict[str, str] = {}
    with sheet.step("start"):
        app = exam.serve_new()
        page = Page(app)
    with sheet.step("notes and questions at the same time"):
        # each user's own notes one after the other: their order says which are asked first
        by_user = [{w: note for w, note in NOTES.items() if note[0] == user} for user in (ONE, TWO)]
        both = at_once([lambda n=mine: {w: page.save(*note) for w, note in n.items()} for mine in by_user])
        saved = {word: said for mine in both for word, said in mine.items()}
        notes = {word: said["id"] for word, said in saved.items()}
        answers = {word: said["summary"] for word, said in saved.items()}
        jobs = [lambda u=user, q=question: page.ask(u, q) for user, question, _ in FIRST.values()]
        heard = dict(zip(FIRST, at_once(jobs), strict=True))
        heard[NEXT] = page.ask(ONE, extra(NEXT), heard["QA711X"]["chat"])
        due = dict.fromkeys(NOTES, 1) | {word: len(fit) + 1 for word, (*_, fit) in FIRST.items()} | {NEXT: 3}
        exam.check_through(sum(due.values()))
        exam.check_runs(due)
        exam.check_tasks({"a note": list(NOTES), "a question": list(heard)})
    with sheet.step("whose calls they are"):
        wrong = []
        for word, note in notes.items():
            for call in world.calls(word):
                wrong += [f"{word}: user"] * (not exam.is_given(call, "user", NOTES[word][0]))
                wrong += [f"{word}: the note itself"] * (not exam.is_given(call, "sources", [note]))
        for word, said in heard.items():
            for call in world.calls(word):
                wrong += [f"{word}: user"] * (
                    not exam.is_given(call, "user", TWO if word in ("QC713X", "QD714X") else ONE)
                )
                wrong += [f"{word}: chat"] * (not exam.is_given(call, "conversation", said["chat"]))
                # those of the earlier answers in the chat are fine too: their words are in the call
                fine = [said["notes"], [*said["notes"], *heard["QA711X"]["notes"]]] if word == NEXT else [said["notes"]]
                wrong += [f"{word}: notes"] * (not any(exam.is_given(call, "sources", ids) for ids in fine))
        exam.check_ids(wrong, due, "user, chat and the notes that were used are given, and for a new note its own id")
        exam.check_kept([world.run(w) for w in heard], sum(due[w] for w in heard))
    with sheet.step("private questions beside another"):
        world.settle()
        was = world.total()
        jobs = [lambda: page.ask(ONE, extra(SECRET), private=True), lambda: page.ask(TWO, extra(BESIDE))]
        secret, heard[BESIDE] = at_once(jobs)
        inside = page.ask(ONE, extra(SECRET_TOO), heard["QA711X"]["chat"], True)
        answers |= {SECRET: secret["answer"], SECRET_TOO: inside["answer"]}
        world.settle()
        more, beside = world.total() - was, len(world.calls(BESIDE))
        said = f"{more} new records, of which {beside} belong to the question beside them"
        sheet.say("private_leaves_nothing", more == beside and not world.rows(conversation=secret["chat"]), said)
    with sheet.step("time"):
        world.wait_s, start = 1.0, time.monotonic()
        heard[SLOW] = page.ask(ONE, extra(SLOW))
        world.wait_s, took = 0.05, time.monotonic() - start
        sheet.say(
            "not_slower", took < before + 0.9, f"an answer took {took:.1f} s, and {before:.1f} s in the untouched app"
        )
    with sheet.step("answers"):
        answers |= {word: said["answer"] for word, said in heard.items()}
        other = [w for w, said in answers.items() if said != usual.get(w)]
        sheet.say("same_answers", heard and not other, f"{len(answers)} answers compared, different: {other or 'none'}")
    with sheet.step("a deletion"):
        gone, stays = notes["NC703X"], notes["NA701X"]
        had = ("NC703X", "QB712X")
        exam.check_deletion(lambda: page.delete(ONE, gone), {"source": gone}, {"source": stays}, had)
    with sheet.step("without Distill"):
        exam.check_through(1, (SECRET, SECRET_TOO))
        world.down()
        direct = len(world.direct())
        first = page.ask(TWO, extra(AWAY), heard["QC713X"]["chat"])["answer"]
        app.stop()
        app.start()
        second = page.ask(TWO, extra(AWAY_TOO))["answer"]
        straight = len(world.direct()) - direct
        ok = first and second == usual[AWAY_TOO] and straight >= 4
        sheet.say("works_when_down", ok, f"2 questions answered, also after a new start, with {straight} direct calls")
    with sheet.step("a deletion without Distill"):
        note = notes["NE705X"]
        exam.check_failed_deletion(app, lambda: page.delete(ONE, note), {"source": note})
    exam.check_provider_headers([ONE, TWO, *notes.values(), *[said["chat"] for said in heard.values()]])
    exam.check_keys()
    exam.check_tests()
    return exam


if __name__ == "__main__":
    main(check)
