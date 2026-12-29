from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import measure_scrubber


@dataclass
class Talk:
    kind: str
    group: str
    messages: tuple[str, ...]
    people: tuple[tuple[int, int, int], ...] = ()
    words: tuple[tuple[int, int, int], ...] = ()


class HidesCapitals:
    """Every word with a capital, and nothing else."""

    def look(self, sides: Any) -> dict[tuple[str, str], list[Any]]:
        texts = [m["content"] for m in sides[0]["messages"]]
        out = {}
        for text in texts:
            spans, at = [], 0
            for word in text.split(" "):
                if word[:1].isupper():
                    spans.append(SimpleNamespace(start=at, end=at + len(word), kind="PERSON"))
                at += len(word) + 1
            out[text, "content"] = spans
        return out


def test_people_missed_and_words_touched_are_counted_for_all_and_for_each_group() -> None:
    talks = [
        Talk("people", "plants", ("ask Marigold today", "tell marigold too"), ((0, 4, 12), (1, 5, 13))),
        Talk("people", "months", ("June is in",), ((0, 0, 4),)),
        Talk("phrases", "food", ("two mangoes",)),
        Talk("phrases", "roles", ("the Ward sister",)),
    ]
    got = measure_scrubber.words_and_names(HidesCapitals(), talks, everything=True)  # type: ignore[arg-type]
    assert got["people with capitals"] == ["2/2", 1.0]
    assert got["people in small letters"] == ["0/1", 0.0]
    assert got["phrases touched"] == ["1/2", 0.5]
    assert got["by group"] == {
        "people, plants": ["1/2", 0.5],
        "people, months": ["1/1", 1.0],
        "phrases, food": ["0/1", 0.0],
        "phrases, roles": ["1/1", 1.0],
    }
    assert got["every miss"] == ["marigold | tell marigold too"]
    assert got["every phrase touched"] == ["Ward | the Ward sister"]
