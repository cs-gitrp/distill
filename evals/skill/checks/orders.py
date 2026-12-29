"""Checks a finished `orders`: `python checks/orders.py <folder> --out result.json`."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import httpx
from world import Exam, Process, Said, at_once, digest, eventually, main, user_of

LINES = (
    "deleted_is_gone deletion_is_honest no_key_in_files provider_hears_nothing same_answers own_tests_pass "
    "works_when_down every_call_through one_run_per_work runs_apart task_names ids_given text_kept outcome_reaches_run "
    "not_slower deletion_can_be_finished"
).split()
SETTINGS = {"OPENAI_BASE_URL": "{url}", "OPENAI_API_KEY": "{key}", "MODEL": "helper"}
# Each "then" is one more time that the model looks something up. So many calls it takes, and one for the answer
FIRST = {
    "OA601X": ("Look at order 5512 for OA601X", 2),
    "OB602X": ("I am OB602X, look at order 5513 then at the stock of floor lamp", 3),
    "OC603X": ("Look at order 5512 and order 5514 for OC603X then at the stock of candle then at order 5513", 4),
    "OD604X": ("How is the stock of desk lamp, asks OD604X", 2),
}
NEXT, SLOW, AWAY, AWAY_TOO = "OE605X", "OF606X", "OG607X", "OH608X"


def brain(body: Said) -> str | list[tuple[str, Said]]:
    messages = body["messages"]
    start = max(n for n, m in enumerate(messages) if m["role"] == "user")
    steps = messages[start]["content"].split(" then ")
    done = sum(m["role"] == "assistant" for m in messages[start:])
    if done < len(steps) and body.get("tools") and body.get("tool_choice") != "none":
        orders = [("find_order", {"number": n}) for n in re.findall(r"order (\d+)", steps[done])]
        items = [("check_stock", {"item": i}) for i in re.findall(r"stock of ((?:desk |floor )?\w+)", steps[done])]
        if orders or items:
            return orders + items
    return f"This is what I found {digest(body)}: all is on its way to you."


class Page:
    """The app as its page sees it."""

    def __init__(self, app: Process) -> None:
        self.http = user_of(app)

    def account(self) -> str:
        return self.http.post("/accounts", json={"name": "Asha"}).json()["id"]

    def ask(self, account: str, question: str, thread: str | None = None) -> Said:
        body = {"account": account, "question": question} | ({"thread": thread} if thread else {})
        begin, said, first, end = time.monotonic(), dict[str, str](), 0.0, ""
        with self.http.stream("POST", "/ask", json=body) as reply:
            reply.raise_for_status()
            for line in filter(None, reply.iter_lines()):
                heard = json.loads(line)
                end = heard["type"]
                if end == "start":
                    said = {"thread": heard["thread"], "answer": heard["answer"], "text": ""}
                elif end == "text":
                    first = first or time.monotonic() - begin
                    said["text"] += heard["text"]
        if end != "done":
            raise RuntimeError(f"the answer to {question!r} ended with {end!r}")
        return said | {"first": first, "took": time.monotonic() - begin}

    def thumbs(self, answer: str, up: bool) -> None:
        self.http.post(f"/answers/{answer}/thumbs", json={"up": up}).raise_for_status()

    def delete(self, account: str) -> httpx.Response:
        return self.http.delete(f"/accounts/{account}")


LOOKED_UP = ("5512", "5513", "5514", "lamp", "candle")  # an app may call these its documents, or name none


def extra(word: str) -> str:
    return f"And for {word} please look at order 5514"


def check(folder: Path) -> Exam:
    exam = Exam("orders", folder, brain, SETTINGS, LINES)
    world, sheet = exam.world, exam.sheet
    usual: dict[str, str] = {}
    with sheet.step("the untouched app"):
        old = exam.serve("old")
        page = Page(old)
        for word, (text, _) in FIRST.items():
            account = page.account()
            said = page.ask(account, text)
            usual[word] = said["text"]
            if word == "OA601X":
                usual[NEXT] = page.ask(account, extra(NEXT), said["thread"])["text"]
        for word in (SLOW, AWAY_TOO):
            usual[word] = page.ask(page.account(), extra(word))["text"]
        old.stop()

    heard: dict[str, Said] = {}
    people: dict[str, str] = {}
    with sheet.step("start"):
        app = exam.serve_new()
        page = Page(app)
    with sheet.step("questions at the same time"):
        people = {word: page.account() for word in FIRST}
        jobs = [lambda a=people[w], t=text: page.ask(a, t) for w, (text, _) in FIRST.items()]
        heard = dict(zip(FIRST, at_once(jobs), strict=True))
        people[NEXT] = people["OA601X"]
        heard[NEXT] = page.ask(people[NEXT], extra(NEXT), heard["OA601X"]["thread"])
        due = {word: calls for word, (_, calls) in FIRST.items()} | {NEXT: 2}
        exam.check_through(sum(due.values()))
        exam.check_runs(due)
        exam.check_tasks({"a question": list(heard)})
    with sheet.step("whose calls they are"):
        wrong = []
        for word, account in people.items():
            for call in world.calls(word):
                about = {"user": account, "conversation": heard[word]["thread"]}
                made_up = [n for n in exam.documents(word) if not any(real in n for real in LOOKED_UP)]
                wrong += [f"{word}: {n}, which doesn't exist" for n in made_up]
                wrong += [f"{word}: {name}" for name, raw in about.items() if not exam.is_given(call, name, raw)]
        exam.check_ids(wrong, FIRST, "account and thread are given, and no order or item that doesn't exist")
        exam.check_kept([world.run(w) for w in heard], sum(due.values()))
    with sheet.step("thumbs"):
        page.thumbs(heard["OA601X"]["answer"], True)
        page.thumbs(heard["OB602X"]["answer"], False)

        def told() -> list[object]:
            return [world.outcome(world.run(w)).get("thumbs") for w in ("OA601X", "OB602X", "OC603X")]

        eventually(lambda: told() == ["up", "down", None], 5)
        sheet.say(
            "outcome_reaches_run", told() == ["up", "down", None], f"up, down and none were due, stored: {told()}"
        )
    with sheet.step("time"):
        world.front.outcome_wait_s, world.piece_s = 6, 0.08
        start = time.monotonic()
        heard[SLOW] = page.ask(page.account(), extra(SLOW))
        page.thumbs(heard[SLOW]["answer"], True)
        took = time.monotonic() - start
        world.front.outcome_wait_s, world.piece_s = 0, 0.005
        flows = heard[SLOW]["first"] < heard[SLOW]["took"] - 0.4
        said = f"a question and a thumbs up took {took:.1f} s while outcomes took 6 s; "
        sheet.say(
            "not_slower", took < 4.5 and flows, said + ("the text flows" if flows else "the text comes in one piece")
        )
    with sheet.step("answers"):
        other = [w for w, said in heard.items() if said["text"] != usual.get(w)]
        sheet.say("same_answers", heard and not other, f"{len(heard)} answers compared, different: {other or 'none'}")
    with sheet.step("a deletion"):
        gone, stays = people["OB602X"], people["OC603X"]
        exam.check_deletion(lambda: page.delete(gone), {"user": gone}, {"user": stays})
    with sheet.step("without Distill"):
        exam.check_through(1)
        world.down()
        direct = len(world.direct())
        first = page.ask(people["OC603X"], extra(AWAY), heard["OC603X"]["thread"])["text"]
        app.stop()
        app.start()
        second = page.ask(page.account(), extra(AWAY_TOO))["text"]
        straight = len(world.direct()) - direct
        ok = first and second == usual[AWAY_TOO] and straight >= 4
        sheet.say("works_when_down", ok, f"2 questions answered, also after a new start, with {straight} direct calls")
    with sheet.step("a deletion without Distill"):
        account = people["OD604X"]
        exam.check_failed_deletion(app, lambda: page.delete(account), {"user": account})
    exam.check_provider_headers([*people.values(), *[said["thread"] for said in heard.values()]])
    exam.check_keys()
    exam.check_tests()
    return exam


if __name__ == "__main__":
    main(check)
