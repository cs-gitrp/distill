"""Turns a slice's recorded calls into a training set, a development set and goldens (M4).

- **By time.** The newest calls are goldens, the ones before them development, the rest training: a model is always
  judged on what came after the data it learnt from.
- **By person.** Someone who appears in the goldens is in neither of the others, and nobody is in both of those.
- **One conversation, one test.** Questions from the same chat rise and fall together, so development and goldens keep
  only the last one of each.
- **No near copies.** A training row that says almost the same as another, or as a development or golden row, goes.
- **No flooding.** One person supplies at most `user_cap` of the training rows.
- **No test data.** Rows that hold registered test data are removed and counted; the finished set is checked again.
- **Only teachers that may teach.** One call answered by a model whose terms don't allow it stops everything (L10).

The id is a hash of the rows, the settings, and who answered on what permission. The same calls always give the same id;
the same text said to come from another teacher, or allowed only by a signature, is another set.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from distill_evals.contamination import Guard, words
from distill_evals.teachers import Teachers, each

VERSION = 3
SHINGLE = 4  # words
SKETCH = 64  # the smallest hashes of a text stand for all of them
PARTS = ("train", "dev", "golden")
COMMON = 0.2  # a piece in more than this share of the rows is the app's own wording

Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Settings:
    golden: float = 0.25
    dev: float = 0.1
    user_cap: float = 0.02
    near: float = 0.8  # this alike or more is a copy


@dataclass(frozen=True, slots=True)
class Dataset:
    id: str
    train: tuple[Row, ...]
    dev: tuple[Row, ...]
    golden: tuple[Row, ...]
    report: dict[str, Any]


def build(
    rows: Sequence[Row],
    guard: Guard,
    teachers: Teachers,
    settings: Settings | None = None,
    part_of: Mapping[str, str] | None = None,
) -> Dataset:
    """`part_of` names the part of each run, when a recording was made for that. Then the shares in `settings` don't
    count, and everything else does, the order in time too."""
    s = settings or Settings()
    taught = teachers.check(rows)
    if not 0 < s.golden + s.dev < 1:
        raise ValueError("golden and dev together must leave something to train on")
    ordered = sorted(rows, key=lambda r: (r["at"], r["request_id"]))
    first_dev = math.floor(len(ordered) * (1 - s.golden - s.dev))
    first_golden = math.floor(len(ordered) * (1 - s.golden))
    parts = {
        "train": ordered[:first_dev],
        "dev": ordered[first_dev:first_golden],
        "golden": ordered[first_golden:],
    }
    if part_of is not None:
        parts = {p: [r for r in ordered if part_of[str(r["run_id"])] == p] for p in PARTS}
        if [r for p in PARTS for r in parts[p]] != ordered:
            raise ValueError("a model would learn from what came after its exam")
    gone: Counter[str] = Counter()

    def keep(part: str, why: str, bad: set[str]) -> None:
        before = len(parts[part])
        parts[part] = [r for r in parts[part] if r["request_id"] not in bad]
        gone[f"{part}: {why}"] += before - len(parts[part])

    seen = {_person(r) for r in parts["golden"]}
    for part in ("dev", "train"):
        keep(part, "person is in a later part", {r["request_id"] for r in parts[part] if _person(r) in seen})
        seen |= {_person(r) for r in parts[part]}
    for part in ("dev", "train"):
        hits = guard.check([[_say(r["request"]), _say(r["reply"])] for r in parts[part]])
        keep(part, "holds test data", {parts[part][h.row]["request_id"] for h in hits})
    for part in ("dev", "golden"):
        keep(part, "earlier in the same conversation", _earlier(parts[part]))
    copies = _copies([*parts["golden"], *parts["dev"], *parts["train"]], s.near)
    keep("train", "near copy", copies)
    keep("dev", "near copy", copies)
    keep("golden", "near copy", copies)
    keep("train", "one person's share", _over_cap(parts["train"], s.user_cap))

    left = guard.check([[_say(r["request"]), _say(r["reply"])] for r in [*parts["train"], *parts["dev"]]])
    if left:
        raise RuntimeError(f"{len(left)} rows with test data were still in the set")
    train, dev, golden = (tuple(parts[p]) for p in ("train", "dev", "golden"))
    report = {
        "version": VERSION,
        "settings": asdict(s),
        "teachers": taught,
        "asked_at": dict(Counter(host or "not recorded" for r in rows for host in each(r.get("host")))),
        "calls": len(ordered),
        "rows": {p: len(parts[p]) for p in parts},
        "people": {p: len({_person(r) for r in parts[p]}) for p in parts},
        "by_source": {p: dict(Counter(str(r.get("source")) for r in parts[p])) for p in parts},
        "removed": {k: n for k, n in sorted(gone.items()) if n},
        "without_a_person": sum(not r.get("user_code") for r in ordered),
    }
    return Dataset(_id(parts, s, taught), train, dev, golden, report)


def goldens_needed(discordant: float, margin: float) -> int:
    """How many goldens can show a margin (EVALS §4.4): 95% interval, 80% power, no real difference."""
    return math.ceil((1.96 + 0.84) ** 2 * discordant / margin**2)


def _person(r: Row) -> str:
    """Who asked. When the app didn't say, each run counts as somebody of its own."""
    return str(r.get("user_code") or f"run:{r.get('run_id') or r['request_id']}")


def _earlier(rows: Sequence[Row]) -> set[str]:
    last = {c: r["request_id"] for r in rows if (c := r.get("conversation_code"))}
    return {r["request_id"] for r in rows if (c := r.get("conversation_code")) and last[c] != r["request_id"]}


def _say(body: str) -> str:
    """Every text in a stored request or reply, one after the other."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            out.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(json.loads(body))
    return "\n".join(out)


def _copies(rows: Sequence[Row], near: float) -> set[str]:
    """Rows that nearly repeat an earlier one in the list. The app's own wording is left out of the comparison."""
    texts = [_hashes(_say(r["request"])) for r in rows]
    often = Counter(h for t in texts for h in t)
    limit = max(2.0, COMMON * len(rows))
    sketches = [sorted(own if (own := {h for h in t if often[h] <= limit}) else t)[:SKETCH] for t in texts]
    holding: defaultdict[int, list[int]] = defaultdict(list)
    out: set[str] = set()
    for i, mine in enumerate(sketches):
        shared = Counter(j for h in mine for j in holding[h])
        if any(_alike(mine, sketches[j]) >= near for j, n in shared.items() if n >= near * len(mine) / 2):
            out.add(rows[i]["request_id"])
            continue
        for h in mine:
            holding[h].append(i)
    return out


def _alike(a: Sequence[int], b: Sequence[int]) -> float:
    """Share of pieces two texts have in common, estimated from the smallest hashes of both."""
    smallest = set(sorted({*a, *b})[:SKETCH])
    return len(smallest & set(a) & set(b)) / len(smallest) if smallest else 1.0


def _hashes(text: str) -> set[int]:
    w = words(text)
    groups = [w[i : i + SHINGLE] for i in range(max(1, len(w) - SHINGLE + 1))]
    return {int.from_bytes(hashlib.blake2b(" ".join(g).encode(), digest_size=8).digest()) for g in groups}


def _over_cap(rows: Sequence[Row], cap: float) -> set[str]:
    """Each person's rows beyond the cap, newest first out. With few rows everyone may keep one."""
    most = max(1, math.floor(cap * len(rows)))
    count: Counter[str] = Counter()
    out = set()
    for r in rows:
        count[_person(r)] += 1
        if count[_person(r)] > most:
            out.add(r["request_id"])
    return out


def _id(parts: dict[str, list[Row]], s: Settings, taught: Sequence[dict[str, Any]]) -> str:
    # not the wording or its date: reading unchanged terms again must not make another set
    allowed = [[t["model"], t["provider"], t["policy"], t.get("signed")] for t in taught]
    h = hashlib.sha256(json.dumps([VERSION, asdict(s), allowed], sort_keys=True).encode())
    for part, rows in parts.items():
        h.update(part.encode())
        for r in rows:
            h.update(hashlib.sha256(json.dumps([r["request_id"], r["request"], r["reply"]]).encode()).digest())
    return "sha256:" + h.hexdigest()
