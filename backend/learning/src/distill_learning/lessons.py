"""Which of several rewrites a small model should learn: the one with which the search finds the answer (ADR-0027).

A teacher that takes the easy way out teaches that first. So it answers each training question several times, DocuMind's
own search is run with every answer, and what the search finds decides. No model's opinion is asked.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from distill_core.replies import read_object

from distill_learning.dialogues import Dialogue, words
from distill_learning.rewrite import question_of

TEACHER = "teacher"  # its one reply to the app's own words, as recorded
MEANT = "meant"  # the note on what the question means


@dataclass(frozen=True, slots=True)
class Lesson:
    by: str  # whose reply it is
    reply: str  # the JSON the student learns to say
    place: int  # of the first result that holds the answer


def filled_in(d: Dialogue, question: str) -> int:
    """How many words of what the person meant but didn't type, and that were said before, stand in the question."""
    typed, said = words(d.turns[-1][1]), words(" ".join(t for _, t in d.turns[:-1]))
    return len((words(d.meant) - typed) & said & words(question))


def choose(d: Dialogue, replies: Mapping[str, str], places: Mapping[str, int | None]) -> Lesson | None:
    """The reply that puts the answer highest. Among equals the one that fills in most of what the person left out, then
    the teacher's own, then the shortest. None when nobody's reply finds the answer.

    `d` ends with the question and has its note. Whether an opinion is asked is what most of the replies say."""
    found = []
    for who, reply in replies.items():
        question, place = question_of(reply), places.get(who)
        if question is not None and place is not None:
            found.append((place, -filled_in(d, question), who != TEACHER, len(question), who, question))
    if not found:
        return None
    place, *_, who, question = min(found)
    said = Counter((read_object(r) or {}).get("asks_for_opinion") for w, r in replies.items() if w != MEANT)
    opinion = said[True] > said[False]
    return Lesson(who, json.dumps({"question": question, "asks_for_opinion": opinion}, ensure_ascii=False), place)
