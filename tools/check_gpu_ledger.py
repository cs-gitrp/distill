"""Fail if the GPU ledger is malformed or a week goes over Distill's Kaggle share."""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

WEEKLY_LIMIT_H = 12.0
STATUSES = {"complete", "error", "cancelled"}


def problems(path: Path) -> list[str]:
    out = []
    weeks: defaultdict[str, float] = defaultdict(float)
    with path.open(encoding="utf-8", newline="") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            year, week, _ = date.fromisoformat(row["date_utc"]).isocalendar()
            if row["week"] != f"{year}-W{week:02d}":
                out.append(f"line {n}: week {row['week']} does not match {row['date_utc']}")
            if row["status"] not in STATUSES:
                out.append(f"line {n}: unknown status {row['status']!r}")
            weeks[row["week"]] += float(row["gpu_hours"])
    out += [f"{w}: {h:.2f} GPU-hours, limit {WEEKLY_LIMIT_H:g}" for w, h in weeks.items() if h > WEEKLY_LIMIT_H]
    return out


if __name__ == "__main__":
    found = problems(Path(__file__).resolve().parent.parent / "results" / "gpu-ledger.csv")
    print("\n".join(found) or "gpu ledger: ok")
    sys.exit(bool(found))
