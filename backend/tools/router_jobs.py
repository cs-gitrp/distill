"""Turns LLMRouterBench into jobs a router can be tried on: the same questions, answered by many models and marked.

    curl -sSfL <address of bench-release.tar.gz> | python -I tools/router_jobs.py <folder>

The benchmark (https://arxiv.org/abs/2601.07206, MIT) is one archive of 1.3 GB,
https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/b95870f9e60c589e82f7972c91ffa8de9ca89f85/bench-release.tar.gz.
It isn't kept: it is read as it comes, and nothing is written before the whole of it had the right sha256. Each of its
sets of questions is taken as one job of one app, as Distill cuts them. What comes out is small: the questions once, and
for each model whether it was right, what it cost, how much it wrote and how its answer ends.

The sets are parted before anybody looks at them: `practice` is for building the router, `exam` is opened once, after
its bars are registered. tau2's conversations are in the archive as well. They are jumped over unread, because the exam
of ADR-0028 is on them.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import IO, Any, cast

ARCHIVE = "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1"
# parted by what kind of job it is, so that both halves have some of each, and before a single router was tried
PRACTICE = ("arcc/test", "bbh/test", "finqa/test", "mbpp/test", "mmlupro/test_1000", "winogrande/valid")
EXAM = (
    "hle/test",
    "korbench/test",
    "livecodebench/test",
    "medqa/test",
    "meld/test",
    "mmlupro/test_3000",
    "simpleqa/test",
)


class Counted:
    """A stream that remembers the hash of what was read from it."""

    def __init__(self, stream: IO[bytes]) -> None:
        self.stream, self.sha = stream, hashlib.sha256()

    def read(self, n: int = -1) -> bytes:
        some = self.stream.read(n)
        self.sha.update(some)
        return some


def main(archive: IO[bytes], out: Path) -> None:
    whole = Counted(archive)
    jobs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    asked: dict[str, dict[str, str]] = {}
    with tarfile.open(fileobj=cast(IO[bytes], whole), mode="r|gz") as t:
        for m in t:
            parts = m.name.split("/")
            if not m.isfile() or len(parts) != 5 or "tau2" in m.name or not m.name.endswith(".json"):
                continue
            job, model, stamp = f"{parts[1]}/{parts[2]}", parts[3], parts[4].rsplit("-", 1)[-1]
            if job not in PRACTICE + EXAM or stamp <= jobs[job].get(model, {}).get("stamp", ""):
                continue
            file = t.extractfile(m)
            jobs[job][model] = {"stamp": stamp} | _answers(
                json.load(cast(IO[bytes], file))["records"], asked.setdefault(job, {})
            )
    while whole.read(1 << 20):
        pass  # what stands behind the archive's end belongs to its hash, too
    if whole.sha.hexdigest() != ARCHIVE:
        raise SystemExit("this isn't the archive the numbers are about")
    for part, names in (("practice", PRACTICE), ("exam", EXAM)):
        (out / part).mkdir(parents=True, exist_ok=True)
        for job in names:
            _save(out / part / f"{job.replace('/', '-')}.json", job, asked[job], jobs[job])


def _answers(records: list[dict[str, Any]], asked: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in records:
        # the number alone isn't enough: a set was changed between two runs of the benchmark
        key = hashlib.sha256(r["prompt"].encode("utf-8", "replace")).hexdigest()[:16]
        asked[key] = r["prompt"]
        said = r.get("raw_output")
        text = said if isinstance(said, str) else json.dumps(said, ensure_ascii=False)
        out[key] = [r["score"], r["cost"], r["completion_tokens"], text[-400:], r.get("prediction") not in (None, "")]
    return {"answers": out}


def _save(file: Path, job: str, asked: dict[str, str], models: dict[str, dict[str, Any]]) -> None:
    whole = max(len(m["answers"]) for m in models.values())
    kept = {name: m["answers"] for name, m in sorted(models.items()) if len(m["answers"]) == whole}
    keys = [k for k in asked if all(k in a for a in kept.values())]
    body = {
        "job": job,
        "questions": [asked[k] for k in keys],
        "models": {name: [a[k] for k in keys] for name, a in kept.items()},
        "fields": ["score", "cost in dollars", "words written, in tokens", "end of the answer", "could be read"],
        "left_out": sorted(set(models) - set(kept)),
    }
    file.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    print(job, len(keys), "questions,", len(kept), "models, left out:", body["left_out"], flush=True)


if __name__ == "__main__":
    main(sys.stdin.buffer, Path(sys.argv[1]))
