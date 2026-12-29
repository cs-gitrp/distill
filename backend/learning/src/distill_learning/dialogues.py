"""Makes up conversations about a document that end in a follow-up question, for DocuMind's `rewrite` step (L4).

One model call writes a whole conversation: what the person asked, short answers, and follow-ups that lean on them. For
the conversations models are judged on, a second call reads the finished chat and says what the last message means and
which words of the document answer it. A rewrite can then be judged by whether it finds that answer, and not only the
subject of the chat. (Asked for in the first call, the notes spoiled the questions: they came out complete and stiff.)
Nothing here comes from a real user.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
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
    "whatif": (3, "changes one condition of what was just discussed (another person, time, amount or place)"),
    "deeper": (3, "asks for more detail or an example of something in the previous answer"),
    "back": (2, "goes back to the FIRST question of the conversation without repeating its subject"),
    "correct": (1, "corrects a misunderstanding ('no, I meant the...')"),
    "opinion": (2, "asks for a judgement about what was just said ('which would you pick?', 'is that reasonable?')"),
    "whole": (3, "changes to another topic of the text and stands on its own, naming its subject"),
}

# for lessons only, never for an exam: what is hard to rewrite, and not how often people do it (ADR-0027)
POINTING = {
    "pronoun": 6, "short": 5, "item": 4, "back": 4, "opinion": 4, "whatif": 2, "deeper": 2, "correct": 1, "whole": 1,
}  # fmt: skip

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
words). The text above answers every question, the last one too, each in a different sentence. Never say "passage",
"excerpt" or "the text above", and never ask about headings, lists or page numbers: the person cares about the subject.

A follow-up is typed by somebody in the middle of a chat. Unless it changes the topic it leaves the subject out, so that
nobody could answer it without having read the chat. Use your own words, not the examples given here.

Return ONLY JSON, ending with the unanswered question:
{{"chat": [{{"person": "..."}}, {{"app": "..."}}, ..., {{"person": "..."}}]}}"""

NOTES = """A person is chatting with an app about a document. Explain the person's last message.
The part of the document the chat is about:
<<<
{passage}
>>>

The chat so far:
{chat}

The last message: {question}

Return ONLY JSON: {{"means": "...", "found_in": "..."}}
means: what the last message asks, in English, as one complete question for somebody who has not seen the chat. Keep its
conditions and what it refers to; add nothing else.
found_in: the words of the document part that answer it, copied letter for letter, 6 to 30 words. For an opinion, the
words that matter most for it. If the document part does not answer it, an empty string."""

PIECE = 3  # words
SMALL = frozenset(
    "about after also and are can does for from had has have how into its may not that the their them then there these "
    "they this those was what when where which who why will with would you your".split()
)
COPIED = 0.8  # share of a quotation's pieces that must be there


@dataclass(frozen=True, slots=True)
class Dialogue:
    id: str
    source: str
    passage: str
    person: str
    language: str
    leans: tuple[str, ...]  # one for each follow-up
    turns: tuple[tuple[str, str], ...]  # (role, text), first and last by the person
    meant: str = ""  # the last question in full, as somebody who read the document and the chat understands it
    answer: str = ""  # the document's words that answer it; "" when there are none or they were not copied right

    @classmethod
    def read(cls, d: Mapping[str, Any]) -> Dialogue:
        """From the JSON it was written as, where pairs are lists."""
        return cls(**{**d, "leans": tuple(d["leans"]), "turns": tuple((role, text) for role, text in d["turns"])})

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


def plan(sources: Sequence[Source], n: int, seed: int, per_person: int = 5, lessons: int = 0) -> list[Plan]:
    """Who asks what about which document. The sources are used in the order given, each for an equal stretch, so the
    last conversations (which become the goldens) are about documents the earlier ones never touched. The first
    `lessons` conversations lean on what was said more often than people do."""
    r = random.Random(seed)  # noqa: S311 (not for secrets)
    out = []
    for i in range(n):
        source = sources[i * len(sources) // n]
        often = POINTING if i < lessons else {k: v[0] for k, v in LEANS.items()}
        leans = tuple(_one(r, often) for _ in range(r.choice((1, 2, 2, 3))))
        if len(leans) == 1 and leans[0] == "back":  # with one question asked, there is nothing to go back to
            leans = ("pronoun",)
        person = f"p{seed}-{i // per_person}"
        out.append(
            Plan(f"d{seed}-{i}", source, r.choice(source.passages), person, _one(r, LANGUAGES), r.choice(VOICES), leans)
        )
    return out


def write(
    complete: Callable[[str], str], plans: Sequence[Plan], workers: int = 8, until: float = float("inf")
) -> list[Dialogue]:
    """The conversations that came back as asked, in the order planned. The others are dropped, never repaired.
    No new one is started after `until` (a `time.monotonic()` time)."""
    out: list[Dialogue | None] = [None] * len(plans)

    def one(i: int) -> None:
        p = plans[i]
        try:
            turns = read(complete(p.prompt()), len(p.leans) + 1)
        except Exception:  # one failed call costs one conversation
            return
        if turns:
            out[i] = Dialogue(p.id, p.source.id, p.passage, p.person, p.language.split()[0], p.leans, turns)

    order = list(range(len(plans)))
    random.Random(0).shuffle(order)  # noqa: S311 - when time runs out, every document has lost a few, not the last all
    _each(one, order, workers, until)
    return [d for d in out if d]


def endings(d: Dialogue) -> list[Dialogue]:
    """A conversation for each follow-up, which ends with it, so that each can have a note of its own. Their ids are
    those of the runs in which DocuMind rewrote them."""
    ends = range(1, len(d.leans) + 1)
    return [
        replace(d, id=f"{d.id}-{i}", turns=d.turns[: 2 * i + 1], leans=d.leans[:i], meant="", answer="") for i in ends
    ]


def annotate(complete: Callable[[str], str], talks: Sequence[Dialogue], workers: int = 8) -> list[Dialogue]:
    """The same conversations, each with what its last question means and where the answer is, when that worked."""
    out = list(talks)

    def one(i: int) -> None:
        d = talks[i]
        chat = "\n".join(f"{'person' if role == 'user' else 'app'}: {text}" for role, text in d.turns[:-1])
        try:
            said = complete(NOTES.format(passage=d.passage, chat=chat, question=d.turns[-1][1]))
            found = re.search(r"\{.*\}", said, re.S)
            notes: Any = json.loads(found[0]) if found else None
        except Exception:  # a conversation without notes is kept, and not judged by them
            return
        means, words = _line(notes, "means"), _line(notes, "found_in")
        out[i] = replace(d, meant=means, answer=words if quotes(d.passage, words) else "")

    _each(one, range(len(talks)), workers)
    return out


def pieces(text: str) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i : i + PIECE]) for i in range(len(w) - PIECE + 1)}


def quotes(text: str, words: str) -> bool:
    """Whether `text` holds these words, give or take a slip in copying."""
    own = pieces(words)
    return len(own) >= PIECE and len(own & pieces(text)) >= COPIED * len(own)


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
        text = _line(turn, key)
        if not 2 <= len(text) <= longest or text == "..." or re.search(r"\b(passage|excerpt)\b", text, re.I):
            return ()
        turns.append((role, text))
    return tuple(turns)


def left_out(d: Dialogue) -> float:
    """Share of what the last question means that the person did not type but had said, or been told, before: how much a
    model has to take from the chat. 0 for a question that stands alone."""
    typed, said = words(d.turns[-1][1]), words(" ".join(t for _, t in d.turns[:-1]))
    meant = words(d.meant)
    return len((meant - typed) & said) / len(meant) if meant else 0.0


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if (len(w) > 2 or w.isdigit()) and w not in SMALL}


def _line(turn: Any, key: str) -> str:
    text = turn.get(key) if isinstance(turn, dict) else None
    return " ".join(text.split()) if isinstance(text, str) else ""
