"""Makes up conversations about a document that end in a follow-up question, for DocuMind's `rewrite` step (L4).

One model call writes a whole conversation: what the person asked, short answers, and follow-ups that lean on them. The
passage it was written from is kept, because that is where a good search for the follow-up has to land. Nothing here
comes from a real user.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from distill_learning.traffic import LANGUAGES, VOICES, Source, _each, _one

# how a follow-up leans on what was said, how often, and what the writer is told
LEANS: dict[str, tuple[int, str]] = {
    "pronoun": (5, "uses 'it', 'that', 'they' or 'this' for something said before"),
    "short": (4, "is only two to five words, such as 'why?', 'since when?' or 'and for couples?', with its own words"),
    "item": (
        3,
        "picks one thing out of the previous answer by its place or kind ('the second one', 'the other limit')",
    ),
    "whatif": (3, "changes one condition of what was just discussed ('what if I only do that part of the year?')"),
    "deeper": (3, "asks for more detail or an example of something in the previous answer"),
    "back": (2, "goes back to the FIRST question of the conversation without repeating its subject"),
    "correct": (1, "corrects a misunderstanding ('no, I meant the...')"),
    "opinion": (2, "asks for a judgement about what was just said ('which would you pick?', 'is that reasonable?')"),
    "whole": (3, "changes to another topic of the text and stands on its own, naming its subject"),
}

PROMPT = """Write a realistic chat between a person and an app that answers questions about a document they opened.
Document: {title}
The part of the document the chat is about:
<<<
{passage}
>>>

The person writes in {language}. Their manner: {voice}.
There are {n} questions:
1. a first question that names its subject
{follow}
The app answers every question except the last, in English, using only the text above, in 1 to 3 sentences (under 60
words). The text above must hold the answer to every question. Never say "passage", "excerpt" or "the text above".

Return ONLY JSON, ending with the unanswered question:
{{"chat": [{{"person": "..."}}, {{"app": "..."}}, ..., {{"person": "..."}}]}}"""


@dataclass(frozen=True, slots=True)
class Dialogue:
    id: str
    source: str
    passage: str
    person: str
    language: str
    leans: tuple[str, ...]  # one for each follow-up
    turns: tuple[tuple[str, str], ...]  # (role, text), first and last by the person

    def followups(self) -> list[tuple[list[dict[str, str]], str, str]]:
        """(what was said before, the follow-up, how it leans on it) for each follow-up."""
        said = [{"role": r, "content": t} for r, t in self.turns]
        return [(said[: 2 * i], said[2 * i]["content"], lean) for i, lean in enumerate(self.leans, 1)]


@dataclass(frozen=True, slots=True)
class Plan:
    id: str
    source: Source
    passage: str
    person: str
    language: str
    voice: str
    leans: tuple[str, ...]

    def prompt(self) -> str:
        follow = "\n".join(f"{i}. a follow-up that {LEANS[k][1]}" for i, k in enumerate(self.leans, 2))
        n = len(self.leans) + 1
        return PROMPT.format(
            title=self.source.title, passage=self.passage, language=self.language, voice=self.voice, n=n, follow=follow
        )


def plan(sources: Sequence[Source], n: int, seed: int, per_person: int = 5) -> list[Plan]:
    """Who asks what about which document. The sources are used in the order given, each for an equal stretch, so the
    last conversations (which become the goldens) are about documents the earlier ones never touched."""
    r = random.Random(seed)  # noqa: S311 (not for secrets)
    out = []
    for i in range(n):
        source = sources[i * len(sources) // n]
        leans = tuple(_one(r, {k: v[0] for k, v in LEANS.items()}) for _ in range(r.choice((1, 2, 2, 3))))
        if len(leans) == 1 and leans[0] == "back":  # with one question asked, there is nothing to go back to
            leans = ("pronoun",)
        person = f"p{seed}-{i // per_person}"
        out.append(
            Plan(f"d{seed}-{i}", source, r.choice(source.passages), person, _one(r, LANGUAGES), r.choice(VOICES), leans)
        )
    return out


def write(complete: Callable[[str], str], plans: Sequence[Plan], workers: int = 8) -> list[Dialogue]:
    """The conversations that came back as asked, in the order planned. The others are dropped, never repaired."""
    out: list[Dialogue | None] = [None] * len(plans)

    def one(i: int) -> None:
        p = plans[i]
        try:
            turns = read(complete(p.prompt()), len(p.leans) + 1)
        except Exception:  # one failed call costs one conversation
            return
        if turns:
            out[i] = Dialogue(p.id, p.source.id, p.passage, p.person, p.language.split()[0], p.leans, turns)

    _each(one, range(len(plans)), workers)
    return [d for d in out if d]


def read(reply: str, questions: int) -> tuple[tuple[str, str], ...]:
    """The turns, or () when the reply isn't a chat with that many questions, the last one unanswered."""
    found = re.search(r"\{.*\}", reply, re.S)
    try:
        chat: Any = json.loads(found[0])["chat"] if found else None
    except (ValueError, KeyError, TypeError):
        return ()
    if not isinstance(chat, list):
        return ()
    if len(chat) == 2 * questions and isinstance(chat[-1], dict) and "app" in chat[-1]:
        chat = chat[:-1]  # the last question was answered after all
    if len(chat) != 2 * questions - 1:
        return ()
    turns = []
    for i, turn in enumerate(chat):
        key, role, longest = ("app", "assistant", 900) if i % 2 else ("person", "user", 400)
        text = turn.get(key) if isinstance(turn, dict) else None
        text = " ".join(text.split()) if isinstance(text, str) else ""
        if not 2 <= len(text) <= longest or text == "..." or re.search(r"\b(passage|excerpt)\b", text, re.I):
            return ()
        turns.append((role, text))
    return tuple(turns)
