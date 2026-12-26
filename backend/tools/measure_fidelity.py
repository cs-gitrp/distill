"""Measure how far each way of answering a tool can be believed, and write it to a file in results/.

    python tools/measure_fidelity.py made-up <out.json> <runs>
    python tools/measure_fidelity.py documind <out.json> <what it is> <calls.jsonl> ...

`made-up` is the invented shop of `distill_envs.made_up`: it says that the machinery works, and nothing about any app.
`documind` is recordings of the traffic job. Only synthetic traffic is taken, because its texts aren't scrubbed
here. The bars and how it counts are in evals/bars/2026-12-26-phase3-env-fidelity.json. No recorded text is written.

A simulated tool (F3) isn't measured: it needs a language model, and none has been chosen for it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from distill_envs import documind, made_up
from distill_envs.episodes import Episode, Found
from distill_envs.fidelity import Ways, measure, read_bars, written
from distill_envs.live import Live
from distill_envs.play import play, teacher
from distill_envs.replay import Kind
from distill_envs.session import Attempt, Tools
from distill_learning.recorded import events

ROOT = Path(__file__).resolve().parents[2]
BARS = "evals/bars/2026-12-26-phase3-env-fidelity.json"


def same(e: Episode, a: Attempt) -> bool:
    """The teacher was told what it was told then, came to its answer, and left things as it had."""
    told = [r for s in e.steps for r in s.results]
    ended = a.standing is not None and a.standing.end == a.standing.goal
    return [x.result for x in a.made] == told and a.answer == e.answer and ended


def report(found: Found, kinds: Mapping[str, Kind], ways: Ways) -> dict[str, Any]:
    tools = Tools(kinds)
    again = [same(e, play(e, tools, teacher(e))) for e in found.episodes]
    return {
        "episodes": len(found.episodes),
        "left_out": dict(found.left_out),
        "calls_beside": found.beside,
        "tool_calls": sum(len(e.calls) for e in found.episodes),
        "replayed_from_their_own_recording": {"tried": len(again), "the_same": sum(again)},
        "tools": written(measure(found.episodes, kinds, ways), read_bars(json.loads((ROOT / BARS).read_text("utf-8")))),
    }


def main(args: Sequence[str]) -> None:
    what, out = args[0], Path(args[1])
    if what == "made-up":
        runs = int(args[2])
        # the shop as it stands at one hour; what depends on the hour can't agree with the recordings
        ways = Ways(live=lambda: Live("distill_envs.made_up:shop", made_up.start_of(0)))
        body = report(made_up.unscrubbed(made_up.runs(runs)), made_up.KINDS, ways)
        about = (
            f"{runs} runs of the made-up shop. Everything in it is invented: a check of the machinery, not of an app."
        )
    else:
        about, calls = args[2], [c for path in args[3:] for c in events(Path(path))]
        if any(c.tenant != "synthetic" for c in calls):
            raise SystemExit("this recording isn't synthetic, so it has to come through the scrubber first")
        found = made_up.unscrubbed(calls, chains=[documind.read])
        body = report(found, {"search_document": Kind.READ}, Ways())
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    commit = subprocess.run(git, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    unmeasured = ["F3: no model has been chosen to play a tool"]
    if what != "made-up":
        unmeasured.append("F0: DocuMind's search needs its models and the documents")
    head = {
        "eval": "L7.fidelity",
        "date": datetime.now(UTC).date().isoformat(),
        "commit": commit,
        "rule": BARS,
        "by": "backend/tools/measure_fidelity.py",
        "about": about,
        "not_measured": unmeasured,
    }
    out.write_text(json.dumps(head | body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(body, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
