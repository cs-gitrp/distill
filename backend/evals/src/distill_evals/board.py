"""Which of an app's jobs a small model could take over, and what stands in the way of each (M2).

A job is what the app itself calls a kind of work, or, for calls it gave no name, one the miner found. For each one the
board says only what was counted: how often, for how many people, what the provider charged. It gives no chance of
success: no job has been tried yet, so any number would be made up. What stands in the way is a list:

- `no_text`: only counts are kept of this job, so there is nothing to learn from;
- `text_waits`: its text is still being scrubbed, and there is none yet. Look again later;
- `too_few`: too few conversations to show later that a small model is as good (EVALS §4.4), and how many are missing;
- `cheaper_as_it_is`: the provider charges less for the job than a machine of its own would cost around the clock;
- `cost_unknown`: tokens or a price are missing, or less than a day was seen, so nobody can tell;
- `repeats`: many requests are word for word the same, so an answer cache comes before any training (ADR-0006).

It also says whether a job touches something nobody can put right afterwards (distill_evals.safety).
"""

from __future__ import annotations

import contextlib
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from distill_core.events import Kind
from distill_core.store import LATER
from distill_learning.mine import Call, mine, read

from distill_evals.datasets import Settings, goldens_needed
from distill_evals.decide import LEAST_DISCORDANCE, Rule
from distill_evals.safety import touches

DAY = 86_400.0
WEEK = 7 * DAY
MINED = 2_000  # the newest calls without a name that are looked at: comparing texts takes time
REPEATS = 0.10  # from this share of repeated requests on, a cache is tried first
Prices = Mapping[str, tuple[float, float]]  # model -> dollars for a million tokens, in and out


def board(
    calls: Sequence[Mapping[str, Any]],
    prices: Prices,
    machine_usd_per_hour: float | None,
    examples: Sequence[Mapping[str, Any]] = (),
    owner_says: Mapping[str, Sequence[Kind]] | None = None,
) -> dict[str, Any]:
    """`calls` is what `TraceStore.calls` gives, oldest first, and `examples` what `TraceStore.examples` gives: the
    text of a few calls of each named job. `owner_says` is what named jobs touch (`App.touches`)."""
    if not calls:
        return {"jobs": [], "calls": 0, "seen_for_s": 0.0, "without_a_job": 0}
    span = max(c["at"] for c in calls) - min(c["at"] for c in calls)
    named: defaultdict[tuple[str, bool], list[Mapping[str, Any]]] = defaultdict(list)
    for c in calls:
        if c["task"] is not None:
            named[c["task"], True].append(c)
    unnamed = [c for c in calls if c["task"] is None and c["request"] is not None][-MINED:]
    by_id = {c["id"]: c for c in unnamed}
    texts: defaultdict[tuple[str, bool], list[Call]] = defaultdict(list)
    for e in examples:
        with contextlib.suppress(ValueError):  # one odd text doesn't take the board away
            texts[e["task"], True].append(_read(e))
    read_ = {c["id"]: _read(c) for c in unnamed}
    for s in mine(list(read_.values())).slices:
        named[f"{s.id + 1}", False] = [by_id[i] for i in s.calls]
        texts[f"{s.id + 1}", False] = [read_[i] for i in s.calls]
    bills = {k: bill(theirs, prices) for k, theirs in named.items()}
    whole = None if None in bills.values() else sum(b for b in bills.values() if b is not None)
    jobs: list[dict[str, Any]] = [
        {"name": name, "named_by_the_app": by_the_app}
        | _job(theirs, bills[name, by_the_app], span, machine_usd_per_hour)
        | {"share_of_calls": len(theirs) / len(calls), "share_of_the_bill": _share(bills[name, by_the_app], whole)}
        | {"touches": touches(texts[name, by_the_app], (owner_says or {}).get(name) if by_the_app else None).told()}
        for (name, by_the_app), theirs in named.items()
    ]
    jobs.sort(key=lambda j: (-(j["usd"] or 0.0), -j["calls"], j["name"]))
    return {
        "jobs": jobs,
        "calls": len(calls),
        "seen_for_s": round(span, 1),
        "without_a_job": len(calls) - sum(map(len, named.values())),
    }


def _read(row: Mapping[str, Any]) -> Call:
    return read(row["id"], row["run"], row["request"], row["person"])


def bill(calls: Sequence[Mapping[str, Any]], prices: Prices) -> float | None:
    """What the provider charged for these calls; unknown as soon as one of them is."""
    total = 0.0
    for c in calls:
        price = prices.get(c["model"] or "")
        if price is None or c["input_tokens"] is None or c["output_tokens"] is None:
            return None
        total += (c["input_tokens"] * price[0] + c["output_tokens"] * price[1]) / 1e6
    return total


def _share(part: float | None, whole: float | None) -> float | None:
    return part / whole if part is not None and whole else None


def _job(
    calls: Sequence[Mapping[str, Any]], usd: float | None, span: float, machine_usd_per_hour: float | None
) -> dict[str, Any]:
    talks = {c["conversation"] or c["run"] for c in calls}
    texts = Counter(c["text_code"] for c in calls if c["text_code"])
    with_text = texts.total()
    waits = any(c["no_text"] == LATER for c in calls)
    repeats = 1 - len(texts) / with_text if with_text else None
    # less than a day says nothing about a week: mornings aren't evenings
    a_week = usd * WEEK / span if usd is not None and span >= DAY else None
    machine = machine_usd_per_hour * 24 * 7 if machine_usd_per_hour is not None else None
    missing = max(0, conversations_needed() - len(talks))
    stands_in_the_way = [
        reason
        for reason, so in (
            ("no_text", not with_text and not waits),
            ("text_waits", not with_text and waits),
            ("repeats", repeats is not None and repeats >= REPEATS),
            ("too_few", missing > 0),
            ("cost_unknown", a_week is None or machine is None),
            ("cheaper_as_it_is", a_week is not None and machine is not None and a_week <= machine),
        )
        if so
    ]
    return {
        "calls": len(calls),
        "conversations": len(talks),
        "people": len({c["person"] for c in calls if c["person"]}),
        "models": dict(Counter(c["model"] for c in calls if c["model"]).most_common()),
        "with_text": with_text,
        "repeats": repeats,
        "input_tokens": _mean(c["input_tokens"] for c in calls),
        "output_tokens": _mean(c["output_tokens"] for c in calls),
        "took_s": _mean(None if c["total_ms"] is None else c["total_ms"] / 1000 for c in calls),
        "usd": usd,
        "usd_a_week": a_week,
        "machine_usd_a_week": machine,
        "more_conversations": missing,
        "stands_in_the_way": stands_in_the_way,
    }


def conversations_needed() -> int:
    """To show that a small model is at most the usual margin worse. The least it can take: a job where the two models
    disagree more often than in one of twenty questions needs more."""
    return math.ceil(goldens_needed(LEAST_DISCORDANCE, Rule().margin) / Settings().golden)


def _mean(values: Any) -> float | None:
    known = list(values)
    return None if not known or None in known else sum(known) / len(known)
