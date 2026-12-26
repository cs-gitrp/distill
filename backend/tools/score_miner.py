"""Score the miner (M1) on a recording: does it find the jobs of an app that hides their names?

    python tools/score_miner.py <traces.duckdb> [<result.json>]

Every call is given to the miner as the product keeps it, after the scrubber and without the name the app gave it. Then
the app's names say how good the slices are: purity (bar M1.purity) and, because many tiny slices would be pure as well,
the mutual information of the two and how many slices there are. Two stand-ins that look at nothing show what the number
is worth: everything in one slice, and one slice for every shape of answer.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

from distill_core.store import TraceStore
from distill_learning.mine import mine, purity, read, shape

TENANT = "synthetic"


def nmi(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """How much one sorting says about the other: 0 is nothing, 1 is all. The two entropies are averaged."""

    def entropy(counts: Counter[Any]) -> float:
        return -sum(n / len(a) * math.log(n / len(a)) for n in counts.values())

    x, y = entropy(Counter(a)), entropy(Counter(b))
    both = x + y - entropy(Counter(zip(a, b, strict=True)))
    return 1.0 if x + y == 0 else 2 * both / (x + y)


def score(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """`rows` is what `TraceStore.training_rows` gives."""
    truth = {r["request_id"]: r["task"] for r in rows if r["task"]}
    calls = [read(r["request_id"], r["run_id"] or r["request_id"], r["request"], r["user_code"]) for r in rows]
    made = mine(calls)
    found = made.slice_of()
    names = list(truth.values())

    def told(sorted_: Mapping[str, Hashable]) -> dict[str, float]:
        # a call nobody sorted stands alone: it says nothing, and it can't hide
        given = [sorted_.get(c, ("alone", c)) for c in truth]
        as_ids = {g: i for i, g in enumerate(dict.fromkeys(sorted_.values()))}
        return {
            "purity": round(purity({c: as_ids[g] for c, g in sorted_.items()}, truth), 4),
            "nmi": round(nmi(given, names), 4),
        }

    return {
        "calls": len(rows),
        "with_a_name": len(truth),
        "jobs": dict(Counter(names).most_common()),
        **told(found),
        "slices": [
            {"calls": len(s.calls), "jobs": dict(Counter(truth.get(c, "none") for c in s.calls).most_common())}
            for s in made.slices
        ],
        "in_no_slice": len(made.left),
        "for_comparison": {
            "everything in one slice": told(dict.fromkeys(truth, 0)),
            "one slice for each shape of answer": told({c.id: shape(c.request) for c in calls if c.id in truth}),
        },
    }


if __name__ == "__main__":
    store = TraceStore(sys.argv[1])
    out = score(store.training_rows(TENANT))
    store.close()
    text = json.dumps(out, indent=1, ensure_ascii=False)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
