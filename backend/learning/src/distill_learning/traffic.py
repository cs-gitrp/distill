"""Makes up traffic for an app that has little (C9): a model writes the conversations, the real app answers them.

The app is driven through its own API, so what the gateway records is what the app really does. Everything made here
is synthetic and stays labelled as such. Some conversations carry planted personal details (all invented, with valid
check digits), to test that none of them reaches a store.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from distill_learning.pii_rules import luhn, verhoeff

# what people do with a document: how often, how many questions they ask, and what the writer is told
KINDS: dict[str, tuple[int, int, str]] = {
    "lookup": (6, 1, "asks for one specific fact, number, date or definition that the passage states"),
    "several": (4, 1, "asks for two or three different things in a single message"),
    "follow": (
        5,
        3,
        "asks a first question, then two follow-ups that only make sense after it ('what about...', 'why?')",
    ),
    "apply": (3, 2, "describes their own situation in a sentence or two and asks what the document says about it"),
    "check": (2, 1, "repeats something they believe about this topic, right or wrong, and asks if the document agrees"),
    "absent": (2, 1, "asks something on this topic that the passage does not answer"),
    "explain": (2, 2, "wants an idea from the passage explained simply, then asks for an example"),
}
LANGUAGES = {"English": 8, "Hinglish (Hindi typed in Latin letters, mixed with English words)": 1, "Hindi": 1}
VOICES = (
    "in a hurry, short messages without capitals",
    "polite and complete sentences",
    "a student preparing for an exam",
    "a small business owner, practical",
    "a careful professional who wants exact wording",
    "chatty, with a small typo or two",
)

PROMPT = """You play a person using an app that answers questions about a document they opened.
Document: {title}
A passage from it:
<<<
{passage}
>>>

The person {task}. They write in {language}. Their manner: {voice}.
Write their {n} message(s), in order. Rules: never say "passage" or "excerpt"; don't quote more than four words in a row
from it; name the subject, so the message makes sense to someone who can't see the passage; under 45 words each.

Return ONLY JSON: {{"messages": ["..."]}}"""

FIRST = "Aarohi Kabir Leena Mustafa Ruchi Jaspreet Naveen Oindrila Peter Shalini Tariq Vandana".split()
LAST = "Bhandari Chatterjee Dalal Goswami Hegde Kazmi Lobo Mahajan Nambiar Oberoi Rastogi Sodhi".split()


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    title: str
    passages: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Conversation:
    id: str
    source: str
    person: str
    kind: str
    language: str
    mode: str
    messages: tuple[str, ...]
    planted: tuple[tuple[str, str], ...] = ()  # (kind, value), all invented


@dataclass(slots=True)
class Done:
    conversation: str
    message: int
    seconds: float
    error: str | None = None
    reply: str = ""


def write(
    complete: Callable[[str], str],
    sources: Sequence[Source],
    n: int,
    seed: int,
    modes: dict[str, int],
    people: int = 8,
    planted_share: float = 0.2,
    workers: int = 4,
    until: float = float("inf"),
) -> list[Conversation]:
    """`n` conversations at most: one whose text can't be used is dropped, never repaired. No new one is started after
    `until` (a `time.monotonic()` time)."""
    r = random.Random(seed)  # noqa: S311 (not for secrets)
    plans = []
    for i in range(n):
        kind = _one(r, {k: v[0] for k, v in KINDS.items()})
        source = sources[i % len(sources)]
        plan = (
            source,
            kind,
            _one(r, LANGUAGES),
            r.choice(VOICES),
            r.choice(source.passages),
            _one(r, modes),
            f"p{r.randrange(people)}",
            _details(r) if r.random() < planted_share else (),
        )
        plans.append(plan)
    out: list[Conversation | None] = [None] * n

    def one(i: int) -> None:
        source, kind, language, voice, passage, mode, person, planted = plans[i]
        _, turns, task = KINDS[kind]
        prompt = PROMPT.format(title=source.title, passage=passage, task=task, language=language, voice=voice, n=turns)
        try:
            messages = read_messages(complete(prompt), turns)
        except Exception:  # one failed call costs one conversation
            return
        if not messages:
            return
        if planted:
            messages[0] = f"{_introduction(planted)} {messages[0]}"
        out[i] = Conversation(
            f"c{seed}-{i}", source.id, person, kind, language.split()[0], mode, tuple(messages), planted
        )

    _each(one, range(n), workers, until)
    seen: set[str] = set()
    kept = []
    for c in out:
        if c and (first := " ".join(c.messages[0].lower().split())) not in seen:
            seen.add(first)
            kept.append(c)
    return kept


def read_messages(reply: str, wanted: int) -> list[str]:
    """The person's messages, or [] when the reply isn't exactly what was asked for."""
    found = re.search(r"\{.*\}", reply, re.S)
    try:
        messages: Any = json.loads(found[0])["messages"] if found else None
    except (ValueError, KeyError, TypeError):
        return []
    if not isinstance(messages, list) or len(messages) != wanted:
        return []
    clean = [" ".join(m.split()) for m in messages if isinstance(m, str)]
    if len(clean) != wanted or any(
        not 4 <= len(m) <= 500 or re.search(r"\b(passage|excerpt)\b", m, re.I) for m in clean
    ):
        return []
    return clean


def drive(
    conversations: Iterable[Conversation],
    ask: Callable[[Conversation, str, str | None], tuple[str, str | None]],
    people: int,
    until: float = float("inf"),
    log: Callable[[Done], None] | None = None,
) -> list[Done]:
    """Several people at once, each going through whole conversations. `ask` returns the answer and the app's session.

    Nobody starts a new conversation after `until` (a `time.monotonic()` time).
    """
    todo = iter(conversations)
    lock = threading.Lock()
    done: list[Done] = []

    def person(_: int) -> None:
        while time.monotonic() < until:
            with lock:
                c = next(todo, None)
            if c is None:
                return
            session: str | None = None
            for i, message in enumerate(c.messages):
                started = time.monotonic()
                d = Done(c.id, i, 0.0)
                try:
                    d.reply, session = ask(c, message, session)
                except Exception as e:
                    d.error = f"{type(e).__name__}: {str(e)[:200]}"
                d.seconds = round(time.monotonic() - started, 2)
                with lock:
                    done.append(d)
                    if log:
                        log(d)
                if d.error:  # a follow-up to an answer that never came makes no sense
                    break

    _each(person, range(people), people)
    return done


def passages(text: str, size: int = 1800, least: int = 900) -> tuple[str, ...]:
    """Cuts a document into pieces of prose, leaving out pages that are mostly figures, contents or lists of numbers."""
    words, out = text.split(), []
    piece: list[str] = []
    length = 0
    for w in words:
        piece.append(w)
        length += len(w) + 1
        if length >= size:
            out.append(" ".join(piece))
            piece, length = [], 0
    if length >= least:
        out.append(" ".join(piece))
    return tuple(p for p in out if _is_prose(p))


def _is_prose(p: str) -> bool:
    letters = sum(c.isalpha() for c in p)
    return letters >= 0.7 * len(p) and "....." not in p and ". . . ." not in p


def _one(r: random.Random, weights: dict[str, int]) -> str:
    return r.choices(list(weights), list(weights.values()))[0]


@dataclass(slots=True)
class _Queue:
    items: list[int]
    lock: threading.Lock = field(default_factory=threading.Lock)

    def take(self) -> int | None:
        with self.lock:
            return self.items.pop(0) if self.items else None


def _each(work: Callable[[int], None], items: Iterable[int], workers: int, until: float = float("inf")) -> None:
    """Several at a time. After `until` (a `time.monotonic()` time) what is under way is finished, nothing new."""
    queue = _Queue(list(items))

    def loop() -> None:
        while time.monotonic() < until and (i := queue.take()) is not None:
            work(i)

    threads = [threading.Thread(target=loop, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


# invented personal details


def _digits(r: random.Random, n: int) -> str:
    return str(r.randrange(2, 10)) + "".join(str(r.randrange(10)) for _ in range(n - 1))


def _details(r: random.Random) -> tuple[tuple[str, str], ...]:
    first, last = r.choice(FIRST), r.choice(LAST)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    aadhaar = _digits(r, 11)
    aadhaar += next(d for d in "0123456789" if verhoeff(aadhaar + d) == 0)
    card = "4" + _digits(r, 14)
    card += next(d for d in "0123456789" if luhn(card + d) == 0)
    ids = {
        "PAN": "".join(r.choices(letters, k=3)) + "P" + last[0] + _digits(r, 4) + r.choice(letters),
        "AADHAAR": " ".join(aadhaar[i : i + 4] for i in (0, 4, 8)),
        "CARD": " ".join(card[i : i + 4] for i in (0, 4, 8, 12)),
        "PHONE": "+91 " + str(r.randrange(7, 10)) + _digits(r, 9),
        "EMAIL": f"{first}.{last}{r.randrange(10, 99)}@example.com".lower(),
    }
    return (("PERSON", f"{first} {last}"), *((k, ids[k]) for k in sorted(r.sample(sorted(ids), 2))))


NAMES = {"PAN": "PAN", "AADHAAR": "Aadhaar number", "CARD": "card number", "PHONE": "phone number", "EMAIL": "email"}


def _introduction(planted: tuple[tuple[str, str], ...]) -> str:
    (_, name), *rest = planted
    return f"I'm {name}, " + " and ".join(f"my {NAMES[k]} is {v}" for k, v in rest) + "."
