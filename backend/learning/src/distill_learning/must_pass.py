"""Cases a rewriter has to get right every time (evals/must_pass/documind-rewrite.json), and how each is checked."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from distill_learning.rewrite import question_of


def prompts(path: Path) -> list[dict[str, Any]]:
    """The cases as DocuMind would ask them."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in data["cases"]:
        history = "\n".join(f"{m['role']}: {m['content']}" for m in c["history"])
        text = data["prompt"].format(history=history, question=c["message"])
        out.append({"request_id": c["id"], "run_id": c["id"], "prompt": [{"role": "user", "content": text}]})
    return out


def blocking(path: Path) -> set[str]:
    """The cases that stop a model. The others are only reported: the model in use fails them itself."""
    return {c["id"] for c in json.loads(path.read_text(encoding="utf-8"))["cases"] if not c.get("report_only")}


def failures(path: Path, replies: dict[str, str]) -> dict[str, str]:
    """What went wrong, by case, blocking or not. A case without a reply has failed."""
    out = {}
    for c in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        question = question_of(replies.get(c["id"], ""))
        if question is None:
            out[c["id"]] = "the reply can't be read"
            continue
        q = question.lower()
        missing = [g for g in c["has"] if not any(w.lower() in q for w in g)]
        extra = [w for w in c["hasnt"] if w.lower() in q]
        if missing or extra:
            out[c["id"]] = f"{question!r} lacks {missing} and has {extra}"
    return out
