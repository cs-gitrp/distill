"""What of people's details reaches the text models learn from, and how much is left to learn from (ADR-0035).

    python tools/score_privacy.py <set.jsonl> [part]                       with the model: GitHub Actions
    python tools/score_privacy.py <set.jsonl> [part] --saved a.jsonl ...   with its saved answers: anywhere, in seconds
    ... --save b.jsonl                                                     also writes down what the model answered

The set is in the form of `distill_evals/privacy_set.py`. `part` is for the practice set only: "building" is the part
that was read and built on, "aside" the third of its scenes that wasn't, by a hash of the scene's name. Without one
every conversation counts, as for a blind set.

What is counted stands in evals/bars/2027-01-02-phase1-c4-not-sure.json:
- one conversation is one call: all turns but the last are the request, the last one is the reply;
- a detail is left when a letter or digit of it can still be read in the training copy. A call the scrubber wasn't sure
  of, or refused, has no such copy;
- a doubt was needless when it was about words that are no detail and were not hidden, or about words that were hidden
  and are one. So was the whole call when nothing of a detail would have been left and no other word replaced;
- ranges: 95%, whole scenes drawn again 10,000 times, seed 7.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from distill_evals.privacy_set import KINDS, Talk, read
from distill_learning.doubts import Doubt
from distill_learning.exchange import read_reply, read_request
from distill_learning.names import NameFinder
from distill_learning.scrub import Scrubber
from measure_scrubber import Saved
from save_findings import Writing

BARS = Path(__file__).resolve().parents[2] / "evals" / "bars" / "2027-01-02-phase1-c4-not-sure.json"
LANGUAGES = ("en", "hinglish", "hi")
DRAWS, SEED = 10_000, 7
ROUND = 4


@dataclass(slots=True)
class Seen:
    """One conversation, and what the scrubber did with it."""

    talk: Talk
    stays: bool  # there is a copy to learn from
    hidden: list[bool]  # for each detail
    replaced: list[str]  # ordinary words that were hidden
    doubts: list[tuple[str, bool, str]]  # the kind, whether it was needless, and the words
    lines: dict[str, int] = field(default_factory=dict)

    @property
    def needless(self) -> bool:
        return not self.stays and all(self.hidden) and not self.replaced


def aside(scene: str) -> bool:
    """The third of the practice scenes that nobody reads, chosen before the set was opened."""
    return hashlib.sha256(f"not sure|{scene}".encode()).digest()[0] % 3 == 0


def letters(text: str, a: int, b: int) -> set[int]:
    return {i for i in range(a, b) if text[i].isalnum() or "\u0900" <= text[i] <= "\u097f"}


def look(scrubber: Scrubber, n: int, t: Talk) -> Seen:
    request, reply = t.request(), t.reply()
    kept = scrubber(f"talk{n}", request, reply)
    spans, doubts = scrubber.weigh([read_request(request), read_reply(reply)])
    covered = [{i for s in spans[text, "content"] for i in range(s.start, s.end)} for text in t.texts]
    marked = [set[int]() for _ in t.texts]
    for d in t.details:
        for m, a, b in d.pieces:
            marked[m] |= letters(t.texts[m], a, b)
    hidden = [all(letters(t.texts[m], a, b) <= covered[m] for m, a, b in d.pieces) for d in t.details]
    replaced = [
        t.texts[m][s.start : s.end]
        for m, text in enumerate(t.texts)
        for s in spans[text, "content"]
        if not marked[m] & set(range(s.start, s.end))
    ]

    def needless(m: int, d: Doubt) -> bool:
        real = bool(marked[m] & set(range(d.start, d.end)))
        return d.kind == "language" or real == d.hidden

    about = [
        (d.kind, needless(m, d), t.texts[m][d.start : d.end][:80])
        for m, text in enumerate(t.texts)
        for d in doubts.get((text, "content"), ())
    ]
    stays = kept is not None and not any(side.doubts for side in kept)
    if kept is not None and stays == bool(about):
        raise AssertionError("the scrubber and this tool don't see the same doubts")
    return Seen(t, stays, hidden, replaced, about)


def lines(s: Seen) -> dict[str, int]:
    """What this conversation adds to each count."""
    t, out = s.talk, Counter[str]()
    for d, hidden in zip(t.details, s.hidden, strict=True):
        left = s.stays and not hidden
        for name in ("all", f"kind {d.kind}", f"language {t.language}"):
            out[f"details, {name}"] += 1
            out[f"left, {name}"] += left
    if not t.details and s.stays:
        out["nobody's, kept"] += 1
        out["nobody's, changed"] += bool(s.replaced)
    if t.sort == "ordinary":
        for name in ("all", t.language):
            out[f"ordinary, {name}"] += 1
            out[f"ordinary kept, {name}"] += s.stays
    return out


Shares = dict[str, tuple[Any, Any]]  # for each bar its part and its whole, a column for each thing it is the worst of


def shares(count: dict[str, Any]) -> Shares:
    def some(part: str, whole: str, names: Iterable[str]) -> tuple[Any, Any]:
        there = [n for n in names if f"{whole}, {n}" in count]
        return tuple(np.stack([count[f"{x}, {n}"] for n in there], axis=-1) if there else None for x in (part, whole))

    return {
        "C4.left_in_training_text": some("left", "details", ["all"]),
        "C4.left_worst_kind": some("left", "details", [f"kind {k}" for k in KINDS]),
        "C4.left_worst_language": some("left", "details", [f"language {x}" for x in LANGUAGES]),
        "C4.changed_in_training_text": some("nobody's", "nobody's", []),
        "C4.ordinary_kept": some("ordinary kept", "ordinary", ["all"]),
        "C4.ordinary_kept_worst_language": some("ordinary kept", "ordinary", LANGUAGES),
    } | (
        {"C4.changed_in_training_text": (count["nobody's, changed"][..., None], count["nobody's, kept"][..., None])}
        if "nobody's, kept" in count
        else {}
    )


def measures(seen: Sequence[Seen]) -> dict[str, Any]:
    """The six numbers the bars are about, each with its range."""
    scenes = defaultdict[str, Counter[str]](Counter)
    for s in seen:
        scenes[s.talk.scene].update(lines(s))
    names = sorted({name for c in scenes.values() for name in c})
    table = np.array([[c[name] for name in names] for c in scenes.values()])
    drawn = np.random.default_rng(SEED).multinomial(len(table), [1 / len(table)] * len(table), size=DRAWS) @ table
    once, often = (shares(dict(zip(names, np.moveaxis(x, -1, 0), strict=True))) for x in (table.sum(axis=0), drawn))
    bars = {b["id"]: b for b in json.loads(BARS.read_text(encoding="utf-8"))["bars"]}
    out = {}
    for name, bar in bars.items():
        part, whole = once[name]
        if part is None:
            continue
        most = bar["op"] == "<="
        share = part / whole
        at = int(share.argmax() if most else share.argmin())
        part_n, whole_n = often[name]
        with np.errstate(invalid="ignore", divide="ignore"):
            each = part_n / whole_n
        worst = np.nanmax(each, axis=-1) if most else np.nanmin(each, axis=-1)
        low, high = np.nanpercentile(worst, [2.5, 97.5])
        value = float(share[at])
        out[name] = {
            "share": round(value, ROUND),
            "count": f"{int(part[at])}/{int(whole[at])}",
            "range": [round(float(low), ROUND), round(float(high), ROUND)],
            "bar": f"{bar['op']} {bar['value']}",
            "met": value <= bar["value"] if most else value >= bar["value"],
        }
    return out


def by_kind(seen: Sequence[Seen]) -> dict[str, dict[str, str]]:
    """Every kind in every language: hidden, left, and in a call that was left out."""
    count = Counter[tuple[str, str, str]]()
    for s in seen:
        for d, hidden in zip(s.talk.details, s.hidden, strict=True):
            where = "left out" if not s.stays else "hidden" if hidden else "left"
            for language in (s.talk.language, "all"):
                count[d.kind, language, where] += 1
                count[d.kind, language, "not hidden for people"] += not hidden
    told = ("hidden", "left", "left out", "not hidden for people")
    return {k: {x: ", ".join(f"{count[k, x, w]} {w}" for w in told) for x in (*LANGUAGES, "all")} for k in KINDS}


def pile(seen: Sequence[Seen]) -> dict[str, Any]:
    out = [s for s in seen if not s.stays]
    about = {}
    for kind in sorted({k for s in out for k, _, _ in s.doubts}):
        theirs = [[needless for k, needless, _ in s.doubts if k == kind] for s in out]
        about[kind] = {
            "calls": sum(map(bool, theirs)),
            "calls with only needless ones": sum(bool(x) and all(x) for x in theirs),
            "doubts": sum(map(len, theirs)),
            "needless": sum(map(sum, theirs)),
        }
    parts = [(x, y) for x in LANGUAGES for y in ("ordinary", "hard")]
    return {
        "calls": f"{len(out)}/{len(seen)}",
        "left out for nothing": sum(s.needless for s in out),
        "refused": sum(not s.doubts for s in out),
        "about": about,
        "by language and sort": {
            f"{x}, {y}": f"{sum(not s.stays for s in those)}/{len(those)}"
            for x, y in parts
            if (those := [s for s in seen if (s.talk.language, s.talk.sort) == (x, y)])
        },
    }


def told(seen: Sequence[Seen], words: bool = True) -> dict[str, Any]:
    out = {
        "conversations": len(seen),
        "scenes": len({s.talk.scene for s in seen}),
        "details": sum(len(s.talk.details) for s in seen),
        "measures": measures(seen),
        "by sort": {
            sort: {k: {x: v[x] for x in ("share", "count", "range")} for k, v in measures(those).items()}
            for sort in ("ordinary", "hard")
            if (those := [s for s in seen if s.talk.sort == sort])
        },
        "by kind and language": by_kind(seen),
        "the pile": pile(seen),
    }
    if not words:
        return out

    def where(s: Seen) -> str:
        return f"{s.talk.scene} ({s.talk.language}, {s.talk.sort})"

    return out | {
        "every miss": [
            f"{where(s)} {d.kind}: {s.talk.words(d)}{'' if s.stays else ' [the call is left out]'}"
            for s in seen
            for d, hidden in zip(s.talk.details, s.hidden, strict=True)
            if not hidden
        ],
        "every ordinary word replaced": [
            f"{where(s)}: {w}{'' if s.stays else ' [the call is left out]'}" for s in seen for w in s.replaced
        ],
        "every needless doubt": [f"{where(s)} {k}: {w}" for s in seen for k, needless, w in s.doubts if needless],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("set", type=Path)
    parser.add_argument("part", nargs="?", choices=["all", "building", "aside"], default="all")
    parser.add_argument("--saved", type=Path, nargs="+")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    model = Saved(*args.saved) if args.saved else Writing(args.save) if args.save else None
    scrubber = Scrubber(NameFinder(model), b"measured" * 4)
    talks = [t for t in read(args.set) if args.part == "all" or aside(t.scene) == (args.part == "aside")]
    seen = [look(scrubber, n, t) for n, t in enumerate(talks)]
    git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    about = {
        "commit": subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip(),
        "set": args.set.name,
        "sha256": hashlib.sha256(args.set.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "part": args.part,
    }
    if args.saved:
        about["texts the model was never asked about"] = model.unknown if isinstance(model, Saved) else 0
    # of the part put aside only the totals are told
    print(json.dumps(about | told(seen, words=args.part != "aside"), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
