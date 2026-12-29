"""Makes up jobs in the shapes of the router's exam, so that `measure_router.py` can be run at full size beforehand.

    python tools/router_rehearsal.py <folder>

The exam stopped twice at a kind of job nobody had thought of. These have as many questions and models as the real
ones, and among them are the odd cases: a job where nobody writes little, one that nobody can read, one without
prices, one with answers missing. The answers are drawn by chance, so what comes out says nothing about the router.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

SHAPES = {  # questions, models, what is odd
    "hle-test": (2157, 15, "hard"),
    "korbench-test": (1248, 20, "answers missing"),
    "livecodebench-test": (1055, 38, "no prices"),
    "medqa-test": (1273, 20, "nobody can be read"),
    "meld-test": (1231, 20, "nobody writes little"),
    "mmlupro-test_3000": (3000, 15, ""),
    "simpleqa-test": (4326, 15, ""),
}
WORDS = [f"w{i}" for i in range(3000)]


def made_up(questions: int, models: int, odd: str, seed: int) -> dict[str, Any]:
    draw = random.Random(seed)  # noqa: S311
    asked = [" ".join(draw.choices(WORDS, k=draw.randint(8, 60))) + f" {i}?" for i in range(questions)]
    out: dict[str, list[list[Any] | None]] = {}
    for m in range(models):
        best = m == 0
        right = (0.3 if odd == "hard" else 0.85) - m * 0.002
        long = 500 if best or odd == "nobody writes little" else draw.choice([60, 80, 100, 400])
        read = 0.0 if odd == "nobody can be read" and not best else 0.99
        rows: list[list[Any] | None] = []
        for q in asked:
            harder = 0.0 if best else 0.5 if q.startswith(("w1", "w2")) else 0.02
            cost = 0.0 if odd == "no prices" else 0.01 if best else 0.0008
            wrote = max(1, int(draw.gauss(long, long / 5)))
            rows.append([float(draw.random() < right - harder), cost, wrote, "Answer: " + draw.choice("ABCD")])
            rows[-1] = [*rows[-1], draw.random() < read]  # type: ignore[misc]
        for i in draw.sample(range(questions), 30) if odd == "answers missing" else ():
            rows[i] = None
        out[f"m{m}"] = rows
    return {"questions": asked, "models": out}


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for seed, (name, (questions, models, odd)) in enumerate(SHAPES.items()):
        (folder / f"{name}.json").write_text(json.dumps(made_up(questions, models, odd, seed)), encoding="utf-8")
        print(name, questions, models, odd)


if __name__ == "__main__":
    main()
