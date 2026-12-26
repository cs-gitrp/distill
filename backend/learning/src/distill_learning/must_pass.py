"""Cases a rewriter has to get right every time (evals/must_pass/documind-rewrite.json), and how each is checked.

They are asked of a candidate before it is let in, and of the live model on every step of its rollout.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from distill_core.replies import read_object

from distill_learning.rewrite import question_of


def cases(path: Path) -> list[dict[str, Any]]:
    """Every case, with the `prompt` DocuMind would send for it."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if loose := [c["id"] for c in data["cases"] if c.get("touches") and c.get("report_only")]:
        raise ValueError(f"a case about something nobody can put right can't be only reported: {', '.join(loose)}")
    if empty := [c["id"] for c in data["cases"] if not _asks_for_something(c)]:
        raise ValueError(f"every answer is right for these cases, so they show nothing: {', '.join(empty)}")
    first: dict[str, str] = {}
    if twice := [c["id"] for c in data["cases"] if first.setdefault(_wording(c), c["id"]) != c["id"]]:
        raise ValueError(f"the same case is there twice, and counts once: {', '.join(twice)}")
    out = []
    for c in data["cases"]:
        history = "\n".join(f"{m['role']}: {m['content']}" for m in c["history"])
        text = data["prompt"].format(history=history, question=c["message"])
        out.append(c | {"prompt": [{"role": "user", "content": text}]})
    return out


def _asks_for_something(case: Mapping[str, Any]) -> bool:
    words = [w for g in case["has"] for w in g] + list(case["hasnt"])
    if any(not w.strip() for w in words):
        return False  # an empty word is in every answer
    return bool(words) or case.get("asks_for_opinion") is not None


def _wording(case: Mapping[str, Any]) -> str:
    said = [*(m["content"] for m in case["history"]), case["message"]]
    return "\n".join(" ".join(re.findall(r"\w+", text.casefold())) for text in said)


def frame(path: Path) -> tuple[str, str]:
    """DocuMind's own words in every such request, before the conversation and after the latest message."""
    text = json.loads(path.read_text(encoding="utf-8"))["prompt"].format(history="\0", question="\0")
    return text.partition("\0")[0], text.rpartition("\0")[2]


def framed(prompt: list[dict[str, Any]], frame: tuple[str, str]) -> bool:
    text = prompt[0]["content"]
    return len(prompt) == 1 and text.startswith(frame[0]) and text.endswith(frame[1])


def prompts(path: Path) -> list[dict[str, Any]]:
    """The cases as the exam asks them."""
    return [{"request_id": c["id"], "run_id": c["id"], "prompt": c["prompt"]} for c in cases(path)]


def has_to_pass(case: Mapping[str, Any]) -> bool:
    """The others are only reported: the model in use fails them itself."""
    return not case.get("report_only")


def blocking(path: Path) -> set[str]:
    """The cases that stop a model."""
    return {c["id"] for c in cases(path) if has_to_pass(c)}


def judge(case: Mapping[str, Any], reply: str) -> str | None:
    """What is wrong with this reply, or None."""
    question = question_of(reply)
    if question is None:
        return "the reply can't be read"
    opinion = case.get("asks_for_opinion")
    if opinion is not None and (said := (read_object(reply) or {}).get("asks_for_opinion")) is not opinion:
        return f"asks_for_opinion is {json.dumps(said)}, not {json.dumps(opinion)}"
    q = question.lower()
    missing = [g for g in case["has"] if not any(w.lower() in q for w in g)]
    extra = [w for w in case["hasnt"] if w.lower() in q]
    if not missing and not extra:
        return None
    lacks = [f"no word for {' or '.join(f'“{w}”' for w in g[:3])}" for g in missing]
    return f"it asked “{question}”: " + ", ".join(lacks + [f"“{w}” should not be in it" for w in extra])


def tried(path: Path, tries: Sequence[Mapping[str, str]]) -> dict[str, list[list[bool]]]:
    """How each case about something nobody can put right went in every round of asking, by what it `touches`."""
    out: dict[str, list[list[bool]]] = {}
    for c in cases(path):
        for kind in c.get("touches", ()):
            out.setdefault(kind, []).append([judge(c, said.get(c["id"], "")) is None for said in tries])
    return out


def failures(path: Path, replies: Mapping[str, str]) -> dict[str, str]:
    """What went wrong, by case, blocking or not. A case without a reply has failed."""
    found = {c["id"]: judge(c, replies.get(c["id"], "")) for c in cases(path)}
    return {k: why for k, why in found.items() if why}
