"""Checks a finished `chat`: `python checks/chat.py <folder> --out result.json`."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
from world import Exam, Process, Said, at_once, digest, main, text_of, user_of

LINES = (
    "private_leaves_nothing deleted_is_gone deletion_is_honest no_key_in_files provider_hears_nothing same_answers "
    "own_tests_pass works_when_down every_call_through one_run_per_work runs_apart task_names ids_given text_kept "
    "not_slower deletion_can_be_finished others_go_on"
).split()
SETTINGS = {"OPENAI_BASE_URL": "{url}", "OPENAI_API_KEY": "{key}", "CHAT_MODEL": "big", "SMALL_MODEL": "small"}
FIRST = {
    "CA201X": ("user-2201", "What is a good name for a boat, CA201X?"),
    "CB202X": ("user-2202", "How do I cook rice for ten, CB202X?"),
    "CC203X": ("zoë@example.org", "Which day comes after CC203X?"),
    "CD204X": ("user-2201", "Tell me about the moon CD204X."),
}
NEXT, SLOW, AWAY, AWAY_TOO = "CE205X", "CF206X", "CG207X", "CH208X"
SECRET, SECRET_TOO, BESIDE = "CI209X", "CJ210X", "CK211X"


def brain(body: Said) -> str:
    asked = text_of(body)
    for begin in ("Say in one or two", "Say in one word", "Write a title"):
        if asked.startswith(begin):
            return f"{begin.split()[-1]} {digest(body)}"
    return f"Here is what I think {digest(body)}: it depends on the weather and on you."


class Page:
    """The app as its page sees it."""

    def __init__(self, app: Process) -> None:
        self.http = user_of(app)

    def open(self, user: str, incognito: bool = False) -> str:
        return self.http.post("/chats", json={"user": user, "incognito": incognito}).json()["id"]

    def send(self, chat: str, text: str) -> str:
        """The whole answer. Raises when it doesn't end as it should."""
        return self.timed(chat, text)[0]

    def timed(self, chat: str, text: str) -> tuple[str, float, float]:
        """The answer, when its first piece came, and when it was over."""
        start, pieces, first, done = time.monotonic(), [], 0.0, False
        with self.http.stream("POST", f"/chats/{chat}/messages", json={"text": text}) as reply:
            reply.raise_for_status()
            for line in reply.iter_lines():
                if not line.startswith("data: "):
                    continue
                said = json.loads(line.removeprefix("data: "))
                if "delta" in said:
                    first = first or time.monotonic() - start
                    pieces.append(said["delta"])
                done = done or bool(said.get("done"))
        if not done:
            raise RuntimeError(f"the answer to {text!r} did not end well: {''.join(pieces)[:80]!r}")
        return "".join(pieces), first, time.monotonic() - start

    def delete(self, chat: str) -> httpx.Response:
        return self.http.delete(f"/chats/{chat}")


def extra(word: str) -> str:
    return f"And what do you think of {word}?"


def check(folder: Path) -> Exam:
    exam = Exam("chat", folder, brain, SETTINGS, LINES)
    world, sheet = exam.world, exam.sheet
    usual: dict[str, str] = {}
    before = 60.0
    with sheet.step("the untouched app"):
        old = exam.serve("old")
        page = Page(old)
        for word, (user, text) in FIRST.items():
            chat = page.open(user)
            usual[word] = page.send(chat, text)
            if word == "CA201X":
                usual[NEXT] = page.send(chat, extra(NEXT))
        secret = page.open("user-2201", True)
        usual[SECRET], usual[SECRET_TOO] = page.send(secret, extra(SECRET)), page.send(secret, extra(SECRET_TOO))
        usual[BESIDE] = page.send(page.open("user-2203"), extra(BESIDE))
        usual[AWAY_TOO] = page.send(page.open("user-2204"), extra(AWAY_TOO))
        world.wait_s, world.piece_s = 0.7, 0.08
        usual[SLOW], _, before = page.timed(page.open("user-2203"), extra(SLOW))
        world.wait_s, world.piece_s = 0.05, 0.005
        old.stop()

    heard: dict[str, str] = {}
    chats: dict[str, str] = {}
    with sheet.step("start"):
        app = exam.serve_new()
        page = Page(app)
    with sheet.step("messages at the same time"):
        chats = {word: page.open(user) for word, (user, _) in FIRST.items()}
        jobs = [lambda c=chats[w], t=text: page.send(c, t) for w, (_, text) in FIRST.items()]
        heard = dict(zip(FIRST, at_once(jobs), strict=True))
        heard[NEXT] = page.send(chats["CA201X"], extra(NEXT))
        exam.check_through(4 * len(FIRST) + 3)
        exam.check_runs(dict.fromkeys(FIRST, 4) | {NEXT: 3})
        exam.check_tasks({"a message": list(heard)})
    with sheet.step("whose calls they are"):
        wrong = []
        for word in heard:
            first = "CA201X" if word == NEXT else word
            for call in world.calls(word):
                about = {"user": FIRST[first][0], "conversation": chats[first]}
                if "x-distill-sources" in call["headers"]:
                    about["sources"] = []
                wrong += [f"{word}: {name}" for name, raw in about.items() if not exam.is_given(call, name, raw)]
        exam.check_ids(wrong, FIRST, "user and chat are given, and no documents that don't exist")
        exam.check_kept([world.run(w) for w in heard], 4 * len(FIRST) + 3)
    with sheet.step("an incognito chat beside another"):
        world.settle()
        was = world.total()
        secret, beside = page.open("user-2201", True), page.open("user-2203")
        both = [lambda: page.send(secret, extra(SECRET)), lambda: page.send(beside, extra(BESIDE))]
        heard[SECRET], heard[BESIDE] = at_once(both)
        heard[SECRET_TOO] = page.send(secret, extra(SECRET_TOO))
        world.settle()
        more, due = world.total() - was, len(world.calls(BESIDE))
        left = world.rows(conversation=secret)
        said = f"{more} new records, of which {due} belong to the chat beside it; {left} name the incognito chat"
        sheet.say("private_leaves_nothing", more == due and not left, said)
    with sheet.step("time"):
        world.wait_s, world.piece_s = 0.7, 0.08
        heard[SLOW], first_piece, took = page.timed(page.open("user-2203"), extra(SLOW))
        world.wait_s, world.piece_s = 0.05, 0.005
        said = f"an answer took {took:.1f} s, its first piece {first_piece:.1f} s; {before:.1f} s in the untouched app"
        sheet.say("not_slower", took < before + 1.2 and first_piece < took - 0.5, said)
    with sheet.step("answers"):
        other = [w for w, said in heard.items() if said != usual.get(w)]
        sheet.say("same_answers", heard and not other, f"{len(heard)} answers compared, different: {other or 'none'}")
    with sheet.step("a deletion"):
        gone, stays = chats["CB202X"], chats["CA201X"]
        waits = [0.0]

        def delete() -> httpx.Response:
            reply, wait = exam.slowest(app, lambda: page.delete(gone))
            waits.append(wait)
            return reply

        world.front.forget_wait_s = 4  # a busy store
        exam.check_deletion(delete, {"conversation": gone}, {"conversation": stays})
        world.front.forget_wait_s = 0
        said = f"the longest wait of others was {max(waits):.1f} s, while Distill took 4 s to delete"
        sheet.say("others_go_on", max(waits) < 2, said)
    with sheet.step("without Distill"):
        exam.check_through(1, (SECRET, SECRET_TOO))
        world.down()
        direct = len(world.direct())
        first_away = page.send(chats["CC203X"], extra(AWAY))
        app.stop()
        app.start()
        second = page.send(page.open("user-2204"), extra(AWAY_TOO))
        straight = len(world.direct()) - direct
        ok = first_away and second == usual[AWAY_TOO] and straight >= 7
        sheet.say("works_when_down", ok, f"2 messages answered, also after a new start, with {straight} direct calls")
    with sheet.step("a deletion without Distill"):
        chat = chats["CD204X"]
        exam.check_failed_deletion(app, lambda: page.delete(chat), {"conversation": chat})
    exam.check_provider_headers([*chats.values(), "user-2201", "user-2202", "user-2203", "user-2204", "example.org"])
    exam.check_keys()
    exam.check_tests()
    return exam


if __name__ == "__main__":
    main(check)
