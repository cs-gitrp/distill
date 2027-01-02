"""Distill's server on your own machine, with two stand-in models, going through its whole story. No key, no account.

    python tools/try_it.py            the story, and then the server stays up for you
    python tools/try_it.py --story    only the story

The server is the real one (distill_control.server), with its store, its hand-over and its alarm. Only the two models
are made up: the small one says what the big one says, in other words now and then, and from one moment on it is wrong
in every third answer. So that nobody waits for hours, its clock runs 60 times as fast, a step needs 30 answers instead
of 200, and more of them get a second look.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import socket
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import median
from typing import Any

import httpx
import uvicorn
from distill_control import patrol, rollout, slices
from distill_control.server import from_environment
from distill_core import clock
from distill_core.alike import alike, usual
from distill_evals.card import digest
from fastapi import FastAPI, Request

PORT, MODELS = 8890, 8891
APP_KEY, APPROVER_KEY = "app-key", "approver-key"
MODEL, OPENING = "rewrite-abc", "Rewrite the user's latest message as one question"
READS = {"question": {"text": [3, 400]}}
THINGS = ("the deposit", "the lease", "the parking space", "the notice period", "the rent in May", "the spare key")
ASKS = ("How much is", "Who pays for", "When does one get", "What does the contract say about", "May one change")
FASTER = 60


def right(n: int) -> str:
    return f"{ASKS[n % len(ASKS)]} {THINGS[n // 5 % len(THINGS)]} of flat {n % 97}?"


def in_other_words(n: int) -> str:
    """What a good small model says: mostly the same, now and then put another way."""
    r = random.Random(n)  # noqa: S311 - no secret
    return right(n) if r.random() < 0.6 else f"{right(n)[:-1]}, {r.choice(('please', 'by the way', 'in that case'))}?"


class Models:
    """The app's big model and the small one that wants the job, behind one address."""

    def __init__(self) -> None:
        self.broken = False
        self.api = FastAPI()

        @self.api.get("/small/v1/models")
        async def has() -> dict[str, Any]:
            return {"data": [{"id": MODEL}]}

        @self.api.post("/{who}/v1/chat/completions")
        async def answer(who: str, asked: Request) -> dict[str, Any]:
            text = (await asked.json())["messages"][0]["content"]
            number = text.rsplit("#", 1)[-1]
            n = int(number) if number.isdigit() else 0
            said = right(n) if who == "big" else in_other_words(n)
            if who == "small" and self.broken and n % 3 == 0:
                said = "Is there anything else you would like to know today?"
            message = {"role": "assistant", "content": json.dumps({"question": said})}
            usage = {"prompt_tokens": len(text) // 4, "completion_tokens": len(said) // 4}
            return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": usage}


@contextmanager
def serving(app: FastAPI, port: int) -> Iterator[str]:
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"something else is using port {port}: stop it first")
    running = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    while not running.started:
        if not thread.is_alive():
            raise SystemExit(f"the server on port {port} did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        running.should_exit = True
        thread.join(60)


def settings(folder: Path) -> dict[str, str]:
    """What a company would set, and an evidence card that says yes."""
    case = {"id": "deposit-1", "history": [], "message": "#0", "has": [["deposit"]], "hasnt": []}
    cases = json.dumps({"prompt": OPENING + "\n{history}\n{question}", "cases": [case]})
    (folder / "cases.json").write_text(cases, encoding="utf-8")
    exam = [
        alike(json.dumps({"question": in_other_words(n)}), json.dumps({"question": right(n)}), READS)
        for n in range(9_000, 9_600)
    ]
    where = {"tenant": "you", "app": "web", "task": "rewrite", "opening": OPENING, "reads": READS}
    card: dict[str, Any] = {
        "slice": "you/rewrite", "answer": "promote", "learned_from": {"synthetic": 9}, "rule": {"touches": []},
        "gates": [{"name": "made up, for this tour", "ok": True}], "model": {"name": MODEL, "weights": "sha256:abc"},
        "serves": where | {
            "model": MODEL, "asks": {}, "slow_s": 2.0, "cases": "cases.json", "ending": "",
            "usual": {name: u.counted() for name, u in usual(exam, READS).items()},
        },
        "evidence": {"cases.json": "sha256:" + hashlib.sha256(cases.encode()).hexdigest()},
    }  # fmt: skip
    (folder / "card.json").write_text(json.dumps(card | {"hash": digest(card)}), encoding="utf-8")
    models = f"http://127.0.0.1:{MODELS}"
    app = {"tenant": "you", "name": "web", "key_env": "APP", "upstream": f"{models}/big/v1", "upstream_key_env": "BIG"}
    small = {"base_url": f"{models}/small/v1", "model": MODEL}
    return {
        "DISTILL_APPS": json.dumps([app | {"keep": "content"}]), "APP": APP_KEY, "BIG": "the big model's key",
        "DISTILL_SLICES": json.dumps([where | {"card": "card.json", "student": small}]), "DISTILL_ROOT": str(folder),
        "DISTILL_ROLLOUTS": str(folder / "rollouts.jsonl"), "DISTILL_DB": str(folder / "traces.duckdb"),
        "DISTILL_CODE_KEY": "only for this tour, never for real", "DISTILL_APPROVER_KEY": APPROVER_KEY,
        "card": str(digest(card)),
    }  # fmt: skip


class App:
    """The customer's app. All it changed is the address it sends its requests to."""

    def __init__(self, url: str) -> None:
        self.http = httpx.Client(base_url=url, headers={"Authorization": f"Bearer {APP_KEY}"}, timeout=60)
        self.asked = 0
        self._pool = ThreadPoolExecutor(8)

    def ask(self, n: int) -> tuple[str, bool]:
        """Who answered, and whether the answer was right."""
        who = {"X-Distill-Task": "rewrite", "X-Distill-User": f"user{n % 20}", "X-Distill-Conversation": f"chat{n}"}
        who |= {"X-Distill-Capture": "content", "X-Distill-Sources": "none"}
        body = {"model": "big", "messages": [{"role": "user", "content": f"{OPENING}: #{n}"}]}
        r = self.http.post("/v1/chat/completions", json=body, headers=who)
        r.raise_for_status()
        said = json.loads(r.json()["choices"][0]["message"]["content"])["question"]
        return r.headers["x-distill-route"].split(":")[0], said in (right(n), in_other_words(n))

    def some(self, many: int) -> Counter[tuple[str, bool]]:
        first, self.asked = self.asked, self.asked + many
        return Counter(self._pool.map(self.ask, range(first, first + many)))

    def until(
        self, done: Callable[[dict[str, Any]], bool], most: int
    ) -> tuple[dict[str, Any], Counter[tuple[str, bool]]]:
        seen: Counter[tuple[str, bool]] = Counter()
        while not done(now := self.look()) and seen.total() < most:
            seen += self.some(40)
        return now, seen

    def look(self) -> dict[str, Any]:
        found: dict[str, Any] = self.http.get("/v1/slices").json()["slices"][0]
        return found


def say(*lines: str) -> None:
    print("\n".join(lines), flush=True)


def story(app: App, models: Models, card: str) -> None:
    say("", "1. The app sends its requests through Distill. Only the address changed.")
    with httpx.Client(base_url=f"http://127.0.0.1:{MODELS}/big", timeout=60) as straight:
        body = {"model": "big", "messages": [{"role": "user", "content": f"{OPENING}: #1"}]}
        timed = [(_ms(straight, body), _ms(app.http, body)) for _ in range(40)]
    say(f"   Straight to the big model: {median(a for a, _ in timed):.0f} ms. Through Distill: "
        f"{median(b for _, b in timed):.0f} ms, recorded.")  # fmt: skip

    say("", "2. In the shadow: people get the big model's answer, and a small model answers the same unseen.")
    now, _ = app.until(lambda s: s["compared"] >= 1_000, 6_000)
    say(f"   {now['compared']:,} pairs of answers compared. So far it answers {now['share']:.0%} of the people.")

    say("", "3. Who may let it in?")
    order = {"tenant": "you", "app": "web", "task": "rewrite", "card": card}
    said = [
        app.http.post("/v1/slices/start", json=order | more, headers={"Authorization": f"Bearer {key}"}).status_code
        for key, more in ((APP_KEY, {}), (APPROVER_KEY, {"card": "sha256:another"}), (APPROVER_KEY, {}))
    ]
    say(f"   The app's own key: {said[0]}. The approver's key with another exam's card: {said[1]}.",
        f"   The approver's key with the card they read: {said[2]}.")  # fmt: skip

    say("", "4. It answers more and more people, as long as nothing breaks.")
    share = 0.0
    while share < 1.0:
        now, seen = app.until(lambda s, was=share: s["share"] != was, 12_000)  # type: ignore[misc]
        if now["share"] == share:
            raise SystemExit(f"it got stuck at {share:.0%}: {now['waits_for']}")
        share = now["share"]
        say(f"   {share:>4.0%} of the people, after {seen.total():,} more requests")
        if now["stage"] == "rolled_back":
            raise SystemExit(now["history"][-1]["why"])

    say("", "5. Now it breaks: every third answer reads well and is wrong. No error, nothing slow.")
    models.broken = True
    now, seen = app.until(lambda s: s["stage"] == "rolled_back", 60_000)
    wrong = sum(k for (_, fine), k in seen.items() if not fine)
    say(f"   Sent off after {seen.total():,} requests; {wrong:,} people had a wrong answer by then.",
        f"   Why: {now['history'][-1]['why']}.")  # fmt: skip
    say("   Here every answer gets a second look. For real it is one in ten on trial and one in fifty later, so it",
        "   takes longer: see adr/0011.")  # fmt: skip
    after = app.some(200)
    say(f"   The next 200 requests: {sum(k for (who, _), k in after.items() if who == 'original')} answered by the big "
        f"model, {sum(k for (_, fine), k in after.items() if not fine)} wrong.")  # fmt: skip

    say("", "6. Somebody wants to be forgotten.")
    gone = app.http.post("/v1/forget", json={"kind": "user", "id": "user7"}).json()
    again = app.http.post("/v1/forget", json={"kind": "user", "id": "user7"}).json()
    say(f"   Records of user7 removed: {gone['removed']:,}. Asked once more: {again['removed']}.")


def _ms(http: httpx.Client, body: dict[str, Any]) -> float:
    t = time.perf_counter()
    http.post("/v1/chat/completions", json=body).raise_for_status()
    return (time.perf_counter() - t) * 1000


def quicker() -> None:
    """Sixty seconds in one, fewer answers for a step, more second looks: this is a tour and no proof."""
    began, real = clock.now(), clock.now
    clock.now = lambda: began + (real() - began) * FASTER
    setattr(slices, "Limits", partial(rollout.Limits, least_requests=30))  # noqa: B010 - mypy knows it isn't theirs
    patrol.LOOK_EVERY_S = 0.5
    rollout.LOOKED_AT.update({rollout.Stage.CANARY: 1.0, rollout.Stage.PRODUCTION: 0.1})


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--story", action="store_true", help="stop when the story is over")
    only = args.parse_args().story
    logging.disable(logging.WARNING)
    os.environ.setdefault("PYTHONUTF8", "1")
    quicker()
    models = Models()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        env = settings(Path(folder))
        with serving(models.api, MODELS), serving(from_environment(env), PORT) as url:
            say(f"Distill is up on {url}. Both models are stand-ins; everything else is the real server.")
            app = App(url)
            story(app, models, env["card"])
            if only:
                return
            models.broken = False
            say("", "The server stays up. In a second window you can ask it yourself, for example:",
                f'   curl.exe {url}/v1/slices -H "Authorization: Bearer {APP_KEY}"',
                f"   or open {url}/v1/health in a browser. Ctrl+C ends it and deletes what it recorded.")  # fmt: skip
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                say("Stopped.")


if __name__ == "__main__":
    main()
