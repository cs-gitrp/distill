"""Puts the results of several runs into one file, by the rules of the bars file: the worse run decides, and a run that
is left out is named with its reason.

    python together.py <folder> <result.json> --version "as it was: 123 456" --version "repaired: 789 790"
                       [--one-at-a-time "the collector: 777"] [--left-out "123/slow-readers: why"]

The folder holds the artifacts of each run: <run id>/<job>/<job>.json, and those of a job that was run again under
<run id>-2. A reason for a whole run ("123: why") is enough for everything that it lacks. A version is the same code of
the server in each of its runs. What fell short of its own situation (a doubt) is left out by itself, with that doubt as
the reason.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RULE, OLD = "evals/bars/2027-01-02-phase7-load-as-it-is.json", "evals/bars/2026-12-24-phase1.json"
RULES = json.loads((ROOT / RULE).read_text(encoding="utf-8"))
MOST_MS = next(b for b in json.loads((ROOT / OLD).read_text())["bars"] if b["id"] == "C1.overhead_production")["value"]
JOBS = (
    "load", "slow-models", "still-store", "slow-readers", "steps-50ms", "steps-3s", "steps-50ms-unrecorded",
    "steps-3s-unrecorded", "writer-alone",
)  # fmt: skip
# the same with one number changed: how many calls the front gives the server, and how many records may wait
TRIED = {"slow-models": "slow-models-900", "steps-3s": "steps-3s-900", "still-store": "still-store-20000"}
SHOWN = (
    "requests_a_second", "the_model_takes_s", "not_sent", "failed_with_status", "asked_of_the_provider_by",
    "open_at_once", "recorded_share", "kept_share", "waiting_to_be_written", "the_server_did_not_answer_our_look",
    "disk_stood_still_s", "suspended_says_the_kernel", "written_meanwhile", "waiting_at_the_end", "in_the_middle",
    "slow_readers", "processors_busy", "memory_mb", "records",
)  # fmt: skip

Found = dict[str, Any]


def link(run: str) -> str:
    number, _, attempt = run.partition("-")
    return f"https://github.com/cs-gitrp/distill/actions/runs/{number}" + (f"/attempts/{attempt}" if attempt else "")


def named(text: str) -> tuple[str, list[str]]:
    name, _, rest = text.rpartition(": ")
    return name, rest.split()


class Runs:
    def __init__(self, folder: Path, left_out: dict[str, str]) -> None:
        self._folder, self.left_out = folder, left_out

    def of(self, job: str, runs: list[str], quiet: bool = False) -> Iterator[tuple[str, Found]]:
        """What counts, with the id of its run. `quiet`: a job that isn't there needn't have been."""
        for run in runs:
            where = f"{run}/{job}"
            if where in self.left_out:
                continue
            found = list((self._folder / run / job).glob("*.json"))
            if not found:
                if not quiet and run not in self.left_out:
                    self.left_out[where] = "it left no result"
                continue
            made: Found = json.loads(found[0].read_text())
            if doubts := made.get("doubts"):
                self.left_out[where] = "; ".join(doubts)
                continue
            yield run, made


def good(f: Found) -> bool:
    return bool(f["added_by_front"]["p99"] < MOST_MS and not f["front"]["failed"] and not f["not_sent"])


def row(f: Found) -> Found:
    about = {"added_ms": f["added_by_front"], "answered": f["front"]["n"], "failed": f["front"]["failed"]}
    return about | {k: f[k] for k in SHOWN if k in f} | {"added_p99_under_15_ms_and_nothing_failed": good(f)}


def situations(runs: Runs, ids: list[str], jobs: Iterable[str] = JOBS) -> Found:
    out: Found = {}
    for job in jobs:
        if job == "writer-alone":
            continue
        out[job] = [
            {"run": run, "commit": d["commit"][:7], "where": d["where"].partition("(")[2].partition(")")[0]}
            | ({"tried": d["tried"]} if d.get("tried") else {})
            | {"steps": [row(f) for f in d.get("steps") or d["rates"]]}
            for run, d in runs.of(job, ids)
        ]
    return out


def verdicts(runs: Runs, ids: list[str], jobs: Iterable[str] = JOBS) -> list[Found]:
    """Each bar, and what the worse run says."""
    out = []
    for bar in RULES["bars"]:
        each: dict[str, Found] = {}
        for job in jobs:
            for run, d in runs.of(job, ids):
                for b in d.get("bars", ()):
                    if b["id"] == bar["id"]:
                        each[run] = b
        worst = max if bar["op"] == "<" else min
        why = [x for b in each.values() for x in b.get("the_machine_is_why", ())]
        out.append(
            {"id": bar["id"], "bar": f"{bar['op']} {bar['value']} {bar['unit']}"}
            | {"each_run": {run: b["measured"] for run, b in each.items()}}
            | {"measured": worst((b["measured"] for b in each.values()), default=None)}
            | {"nothing_failed": all(b["nothing_failed"] for b in each.values())}
            | {"met": len(each) > 1 and all(b["met"] for b in each.values()), "runs": len(each)}
            | ({"the_machine_is_why": why} if why else {})
        )
    return out


def lowest(steps: list[Found], bad: Callable[[Found], bool]) -> int | None:
    return min((f["requests_a_second"] for f in steps if bad(f)), default=None)


def highest_good(steps: list[Found]) -> int | None:
    """The highest rate up to which every run was good."""
    worse = lowest(steps, lambda f: not good(f))
    return max((f["requests_a_second"] for f in steps if worse is None or f["requests_a_second"] < worse), default=None)


def steps_of(runs: Runs, ids: list[str], *jobs: str, takes: float | None = None) -> list[Found]:
    every = [f for job in jobs for _, d in runs.of(job, ids) for f in d.get("steps") or d["rates"]]
    return [f for f in every if takes is None or f["the_model_takes_s"] == takes]


def without_a_bar(runs: Runs, ids: list[str]) -> Found:
    writer = {run: d for run, d in runs.of("writer-alone", ids)}
    return {
        "highest_rate_up_to_which_every_run_met_15_ms": {
            job: highest_good(steps_of(runs, ids, job)) for job in JOBS if job.startswith("steps")
        },
        "writer_alone": {
            run: {k: d[k] for k in ("written_a_second_from_a_pile", "its_line_grows_from", "where")}
            | {
                "kept_up_with_a_second": max(
                    (
                        r["records_a_second"]
                        for r in d["rates"]
                        if not r["grows"] and r["came"] >= 58.8 * r["records_a_second"]
                    ),
                    default=None,
                ),
                "processors_busy": {r["records_a_second"]: r["processors_busy"] for r in d["rates"]},
            }
            for run, d in writer.items()
        },
    }


def what_comes_first(runs: Runs, ids: list[str], tried: bool = False) -> Found:
    """The rule of the bars file, with the rates that were tried."""
    slow, seconds, still = (TRIED[j] if tried else j for j in ("slow-models", "steps-3s", "still-store"))
    misses = lowest(steps_of(runs, ids, "load", "steps-50ms", takes=0.05), lambda f: not good(f))
    misses_slow = lowest(steps_of(runs, ids, slow, seconds), lambda f: not good(f))
    unrecorded = lowest(steps_of(runs, ids, slow), lambda f: f["recorded_share"] < 0.99)
    grows = min((d["its_line_grows_from"] or 10**9 for _, d in runs.of("writer-alone", ids)), default=None)
    lost = lowest(steps_of(runs, ids, still), lambda f: f["kept_share"] < 1)
    limits = {
        "gateway": {
            "misses_15_ms_from": misses,
            "misses_it_with_answers_of_3_s_from": misses_slow,
            "leaves_answers_of_3_s_unrecorded_from": unrecorded,
        },
        "writer": {
            "its_line_grows_from": grows if grows != 10**9 else None,
            "loses_requests_while_its_disk_stands_still_from": lost,
        },
    }
    at = {part: min((v for v in said.values() if v is not None), default=None) for part, said in limits.items()}
    known = {part: v for part, v in at.items() if v is not None}
    first = [part for part, v in known.items() if v == min(known.values())]
    return {
        "rule": RULES["what_comes_first"]["rule"],
        "limits_in_requests_a_second": limits,
        "lowest": at,
        "first": first[0] if len(first) == 1 else f"the same for {' and '.join(first)}: the rule does not decide",
    }


def version(runs: Runs, ids: list[str]) -> Found:
    out = {
        "bars": verdicts(runs, ids),
        "what_comes_first": what_comes_first(runs, ids),
        "without_a_bar": without_a_bar(runs, ids),
        "situations": situations(runs, ids),
    }
    there = [job for job in TRIED.values() if any(True for _ in runs.of(job, ids, quiet=True))]
    if there:
        out["with_one_number_changed"] = {
            "bars": [b for b in verdicts(runs, ids, there) if b["runs"]],
            "what_comes_first": what_comes_first(runs, ids, tried=True),
            "situations": situations(runs, ids, there),
        }
    return out


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("folder", type=Path)
    ask.add_argument("out", type=Path)
    for name in ("--version", "--one-at-a-time", "--left-out"):
        ask.add_argument(name, action="append", default=[])
    a = ask.parse_args()
    runs = Runs(a.folder, dict(x.split(": ", 1) for x in a.left_out))
    versions = {name: version(runs, ids) for name, ids in map(named, a.version)}
    made = {
        "eval": "what the gateway has to hold besides many short answers",
        "date": "2027-01-02",
        "rule": RULE,
        "made_by": "deploy/load/together.py, from the artifacts of the workflow Cluster",
        "how_to_read": "added_ms: how much longer a call through the front took than the same call straight to the "
        "provider, as the difference of the two percentiles. The worse run decides each bar.",
        "runs": {name: [link(run) for run in ids] for name, ids in map(named, a.version + a.one_at_a_time)},
        "versions": versions,
        "one_change_at_a_time": {name: situations(runs, ids) for name, ids in map(named, a.one_at_a_time)},
        "left_out": runs.left_out,
    }
    a.out.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, v in versions.items():
        print(name, json.dumps(v["what_comes_first"]["limits_in_requests_a_second"]), v["what_comes_first"]["first"])
        for b in v["bars"] + v.get("with_one_number_changed", {}).get("bars", []):
            print(f"  {'ok  ' if b['met'] else 'MISS'} {b['id']}: {b['each_run']} ({b['bar']})")


if __name__ == "__main__":
    main()
