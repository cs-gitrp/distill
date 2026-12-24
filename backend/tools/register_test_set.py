"""Write the hash list of DocuMind's test data to evals/exclusions/ (C8).

    python tools/register_test_set.py <documind-backend checkout> <commit>

Reads every question in its `evals/` folder at that commit (also those written in the scripts), the right answers, and
the documents of the frozen benchmark. Answers a model gave are left out: DocuMind's "I cannot find this" is among them.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from distill_evals.contamination import Registered, words

QUESTIONS = {"question", "query", "q", "question_hi", "followup"}
ANSWERS = {"answer", "expected", "evidence"}
LEAST = 5  # words: "Yes." or "72%" would be found everywhere
OUT = Path(__file__).resolve().parents[2] / "evals" / "exclusions"


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def texts(node: Any, fields: set[str], key: str = "") -> Iterator[str]:
    if isinstance(node, str) and key in fields and len(words(node)) >= LEAST:
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from texts(v, fields, k)
    elif isinstance(node, list):
        for v in node:
            yield from texts(v, fields, key)


def written_in(script: str) -> list[str]:
    strings = (n.value for n in ast.walk(ast.parse(script)) if isinstance(n, ast.Constant) and isinstance(n.value, str))
    return [s for s in strings if s.strip().endswith("?") and "\n" not in s and len(words(s)) >= LEAST]


def main(repo: Path, commit: str) -> None:
    commit = git(repo, "rev-parse", commit).decode().strip()
    found: list[str] = []
    documents: list[str] = []
    for path in git(repo, "ls-tree", "-r", "--name-only", commit, "evals").decode().splitlines():
        if path.startswith("evals/benchmark/corpus/") and path.endswith((".pdf", ".txt")):
            raw = git(repo, "show", f"{commit}:{path}")
            documents.append(pdf_text(raw) if path.endswith(".pdf") else raw.decode("utf-8"))
        elif path.endswith(".py"):
            found += written_in(git(repo, "show", f"{commit}:{path}").decode("utf-8", "replace"))
        elif path.endswith((".json", ".jsonl")):
            body = git(repo, "show", f"{commit}:{path}").decode("utf-8", "replace")  # one old file isn't UTF-8
            rows = body.splitlines() if path.endswith(".jsonl") else [body]
            by_a_model = "/results" in path or "/answers" in path
            fields = QUESTIONS if by_a_model else QUESTIONS | ANSWERS
            new = [t for row in rows if row.strip() for t in texts(json.loads(row), fields)]
            print(f"{len(new):6d}  {path}")
            found += new
    done = Registered.of("documind", f"cs-gitrp/documind-backend@{commit}, evals/", found, documents)
    OUT.mkdir(exist_ok=True)
    print(f"{len(done.texts)} texts, {len(done.documents)} document pieces -> {done.save(OUT)}")


def pdf_text(raw: bytes) -> str:
    import pymupdf  # type: ignore[import-untyped, import-not-found, unused-ignore]

    return "\n".join(page.get_text() for page in pymupdf.open(stream=raw))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
