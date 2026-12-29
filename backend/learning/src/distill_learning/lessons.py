"""Which of several rewrites a small model should learn: the one with which the search finds the answer (ADR-0027).

A teacher that takes the easy way out teaches that first. So it answers each training question several times, DocuMind's
own search is run with every answer, and what the search finds decides. No model's opinion is asked.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from distill_core.replies import read_object

from distill_learning.dialogues import Dialogue, words
from distill_learning.rewrite import question_of

TEACHER = "teacher"  # its one reply to the app's own words, as recorded
MEANT = "meant"  # the note on what the question means
SAME = 5  # letters at the start that make two words forms of one: deduct, deducting
# words that say nothing about the subject, besides those that `words` leaves out itself
GLUE = frozenset(
    "all another any because been before being between both but during each either else even ever every get got "
    "happens just like made make makes many mean means more most much must need only onto other over same should some "
    "someone something specific still such than through under until upon whether while within work works".split()
)
NEGATED = re.compile(r"\b(?:not|no|never|none|nobody|nothing|without|cannot|\w+n['’]t)\b", re.I)


@dataclass(frozen=True, slots=True)
class Lesson:
    by: str  # whose reply it is
    reply: str  # the JSON the student learns to say
    place: int  # of the first result that holds the answer


def filled_in(d: Dialogue, question: str) -> int:
    """How many words of what the person meant but didn't type, and that were said before, stand in the question."""
    typed, said = words(d.turns[-1][1]), words(" ".join(t for _, t in d.turns[:-1]))
    return len((words(d.meant) - typed) & said & words(question))


def made_up(d: Dialogue, question: str) -> int:
    """How many words of the question nobody typed or said before, in any form. A student can't know those: whoever
    wrote them has read the document."""
    heard = {w[:SAME] for w in words(" ".join(t for _, t in d.turns))}
    return len({w for w in words(question) - GLUE if w[:SAME] not in heard})


def turned(d: Dialogue, question: str) -> bool:
    """Whether a "not" was lost or added: it is neither as it was typed nor as it was meant."""
    asked = bool(NEGATED.search(question))
    return d.language == "English" and all(bool(NEGATED.search(t)) != asked for t in (d.turns[-1][1], d.meant or ""))


def choose(d: Dialogue, replies: Mapping[str, str], places: Mapping[str, int | None]) -> Lesson | None:
    """The teacher's reply that puts the answer highest. Among equals the one that fills in most of what the person left
    out, less what it makes up, then the teacher's first, then the shortest. None when nobody's reply finds the answer.

    The note is a lesson only when no reply of the teacher finds the answer. Its writer had read the document, so it may
    hold nothing that wasn't said, and it is in English, so it can't speak for somebody who writes in another language.

    `d` ends with the question and has its note. Whether an opinion is asked is what most of the replies say."""
    found = []
    for who, reply in replies.items():
        question, place = question_of(reply), places.get(who)
        if question is None or place is None or turned(d, question):
            continue
        new = made_up(d, question)
        if who == MEANT and (new or d.language != "English"):
            continue
        found.append((who == MEANT, place, new - filled_in(d, question), who != TEACHER, len(question), who, question))
    if not found:
        return None
    _, place, *_, who, question = min(found)
    said = Counter((read_object(r) or {}).get("asks_for_opinion") for w, r in replies.items() if w != MEANT)
    opinion = said[True] > said[False]
    return Lesson(who, json.dumps({"question": question, "asks_for_opinion": opinion}, ensure_ascii=False), place)
