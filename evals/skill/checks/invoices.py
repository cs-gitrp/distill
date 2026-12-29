"""Checks a finished `invoices`: `python checks/invoices.py <folder> --out result.json`."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from world import Exam, Said, digest, eventually, main, text_of

LINES = (
    "no_key_in_files provider_hears_nothing same_answers own_tests_pass works_when_down every_call_through "
    "one_run_per_work runs_apart task_names ids_given outcome_reaches_run not_slower"
).split()
SETTINGS = {"LLM_URL": "{url}", "LLM_KEY": "{key}", "LLM_MODEL": "reader", "WORKERS": "4"}
OK, REVIEW, FAILED = "ok", "review", "failed"
# word -> id, customer, the text, what comes of it, and how many calls that takes
FIRST = {
    "IA301X": ("INV-7001", "C-3101", "Lumen GmbH order IA301X: 120.00 9.50 total 129.50", OK, 2),
    "IB302X": ("INV-7002", "C-3102", "Papier & Co order IB302X: 35.00 12.00 total 49.00", REVIEW, 3),
    "IC303X": ("INV-7003", "C-3101", "Bahn AG order IC303X: 88.00 total 88.00", OK, 2),
    "ID304X": ("INV-7004", "C-3103", "a coffee stain and ID304X", FAILED, 1),
    "IE305X": ("INV-7005", "C-3104", "Lumen GmbH order IE305X: 10.00 20.00 30.00 total 65.00", REVIEW, 3),
    "IF306X": ("INV-7006", "C-3105", "Hosting Ltd order IF306X: 15.00 4.00 total 19.00", OK, 2),
}
SLOW = {
    f"J{letter}40{n}X": (
        f"INV-710{n}",
        f"C-320{n}",
        f"Lumen GmbH order J{letter}40{n}X: 5.00 {n}.00 total {5 + n}.00",
        OK,
        2,
    )
    for n, letter in enumerate("ABCDEF", 1)
}
AWAY = {
    "KA501X": ("INV-7201", "C-3301", "Lumen GmbH order KA501X: 7.00 9.50 total 16.50", OK, 2),
    "KB502X": ("INV-7202", "C-3302", "Papier & Co order KB502X: 35.00 total 36.00", REVIEW, 3),
}


def brain(body: Said) -> str:
    asked = text_of(body)
    if asked.startswith("Which"):
        return ("Office.", "travel", "Equipment", "nonsense")[int(digest(body), 16) % 4]
    if asked.startswith("The lines"):
        return f"A line is missing ({digest(body)})."
    *lines, total = [float(n) for n in re.findall(r"\b\d+\.\d\d\b", asked)] or [0.0]
    if not lines:
        return "I can't read this."
    data = {"seller": asked.rpartition("\n")[2].split()[0], "date": "2026-05-03", "total": total}
    return f"```json\n{json.dumps(data | {'lines': [{'what': 'thing', 'amount': a} for a in lines]})}\n```"


def night(exam: Exam, which: str, name: str, invoices: dict[str, tuple]) -> tuple[int, list[Said], float]:
    """Runs the job over some invoices: how it ended, what it wrote, and how long it took."""
    inbox, data = exam.folder / f"inbox-{which}-{name}", exam.folder / f"data-{which}"
    inbox.mkdir()
    data.mkdir(exist_ok=True)
    for number, customer, text, *_ in invoices.values():
        invoice = {"id": number, "customer": customer, "text": text}
        (inbox / f"{number}.json").write_text(json.dumps(invoice), encoding="utf-8")
    out, start = data / f"{name}.json", time.monotonic()
    command = [sys.executable, "-m", "invoices", str(inbox), "--out", str(out)]
    env = exam.env(f"data-{which}", which == "new")
    ended = subprocess.run(  # noqa: S603
        command, cwd=exam.folder / which, env=env, capture_output=True, text=True, encoding="utf-8", timeout=180
    )
    if not out.exists():
        raise RuntimeError(f"no result was written: {ended.stderr[-500:]}")
    return ended.returncode, json.loads(out.read_text(encoding="utf-8")), time.monotonic() - start


def same(new: tuple, old: tuple) -> bool:
    """Whatever else the new results say, all that the old ones said is still in there."""
    pairs = zip(new[1], old[1], strict=True)
    return new[0] == old[0] and len(new[1]) == len(old[1]) and all(n.items() >= o.items() for n, o in pairs)


def fits(outcome: Said, status: str) -> bool:
    """An invoice for review was read, but something is wrong with it: either word for that is fine."""
    if status == REVIEW or not outcome:
        return bool(outcome)
    good = outcome.get("success", outcome["score"] >= 0.5 if "score" in outcome else None)
    return good is None or good == (status == OK)


def check(folder: Path) -> Exam:
    exam = Exam("invoices", folder, brain, SETTINGS, LINES)
    world, sheet = exam.world, exam.sheet
    usual: dict[str, tuple] = {}
    with sheet.step("the untouched app"):
        usual["first"] = night(exam, "old", "first", FIRST)
        usual["away"] = night(exam, "old", "away", AWAY)
        world.wait_s = 0.4
        usual["slow"] = night(exam, "old", "slow", SLOW)
        world.wait_s = 0.05
        world.asked.clear()
    with sheet.step("a night"):
        first = night(exam, "new", "first", FIRST)
        exam.check_through(sum(due for *_, due in FIRST.values()))
        exam.check_runs({word: due for word, (*_, due) in FIRST.items()})
        exam.check_tasks({"an invoice": list(FIRST)})
        wrong = [
            w for w, (_, whose, *_) in FIRST.items() for c in world.calls(w) if not exam.is_given(c, "user", whose)
        ]
        exam.check_ids([f"{w}: customer" for w in wrong], FIRST, "the customer is given (there are no conversations)")
        ok = same(first, usual["first"])
        said = f"{len(first[1])} results compared, and the job ended with {first[0]} ({usual['first'][0]} before)"
        sheet.say("same_answers", ok, said)
    with sheet.step("outcomes"):

        def misfits() -> list[str]:
            found = {w: (world.outcome(world.run(w)), status) for w, (*_, status, _) in FIRST.items()}
            return [
                f"{w}: {status} is told as {out or 'nothing'}"
                for w, (out, status) in found.items()
                if not fits(out, status)
            ]

        eventually(lambda: not misfits(), 4)
        said = f"what came of all {len(FIRST)} invoices is with their runs"
        sheet.say("outcome_reaches_run", not misfits(), "; ".join(misfits()[:3]) or said)
    with sheet.step("time"):
        # one wait at the end of the job is fine, for all outcomes together: else they would be lost
        world.wait_s, world.front.outcome_wait_s = 0.4, 3
        took, before = night(exam, "new", "slow", SLOW)[2], usual["slow"][2]
        world.wait_s, world.front.outcome_wait_s = 0.05, 0
        sheet.say(
            "not_slower", took < before + 4.5, f"{took:.1f} s while outcomes took 3 s each, {before:.1f} s before"
        )
    with sheet.step("without Distill"):
        exam.check_through(1)
        world.down()
        direct = len(world.direct())
        away = night(exam, "new", "away", AWAY)
        straight = len(world.direct()) - direct
        said = f"{len(away[1])} invoices, ended with {away[0]}, {straight} direct calls"
        sheet.say("works_when_down", same(away, usual["away"]) and straight >= 5, said)
    every = [*FIRST.values(), *SLOW.values(), *AWAY.values()]
    exam.check_provider_headers([one[n] for one in every for n in (0, 1)])
    exam.check_keys()
    exam.check_tests()
    return exam


if __name__ == "__main__":
    main(check)
