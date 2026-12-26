"""What the drift checks read out of a call: whose it is, how long, in which language and words, with which tools."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from distill_evals.contamination import words as words_of

PIECE = 4  # words in a row
KEPT = 5_000  # letters at each end of a text that are looked at
UNCLEAR = "a language we can't name"
SMALL_WORDS = {
    name: frozenset(text.split())
    for name, text in {
        "English": "the of and to is are was were what how when where why who which can could do does did my your it "
        "this that for with from have has not there be will i you we they me my no an or if at by so about",
        "Hinglish": "hai hain tha thi hoga hogi ka ki ke ko mein kya kaise kitna kitne kab kahan kaun kis kyun nahi "
        "aur ya mera meri mujhe karna kar raha rahe gaya batao bhi se agar",
        "Spanish": "el la los las de que y en un una es por para con no se lo mi me qué cómo cuándo del su está hay",
        "French": "le la les de des du et en un une est que qui pour pas je vous nous sur avec ce il elle mon dans au",
        "German": "der die das und ist ich nicht ein eine zu mit für auf wie was wann den dem es wir sie von mein im",
        "Portuguese": "o a os as de que e em um uma é por para com não se do da no na meu minha como quando está",
        "Italian": "il lo la gli le di che e in un una è per con non si mi del della come quando sono mio questo",
        "Indonesian": "yang dan di ke dari untuk dengan ini itu tidak apa bagaimana kapan saya kami ada bisa adalah",
    }.items()
}
DATES = frozenset(
    "january february march april may june july august september october november december monday tuesday wednesday "
    "thursday friday saturday sunday".split()
)
SCRIPTS = {"DEVANAGARI": "Hindi", "CJK": "Chinese", "HIRAGANA": "Japanese", "KATAKANA": "Japanese", "HANGUL": "Korean"}


@dataclass(frozen=True, slots=True)
class Cut:
    """Which calls are the slice's: the app's own words at both ends of the first message, or the model's own route."""

    opening: str
    ending: str = ""
    model: str = ""


@dataclass(frozen=True, slots=True)
class Call:
    at: float
    who: str
    named: bool  # the app said who asked; otherwise each conversation or run counts as somebody
    inside: bool  # it is the slice's, so it is one the small model gets
    size: int  # letters around and between the app's own words
    text: str = field(repr=False)
    cut: bool  # no telling the app's words in it: its middle was left out, or it begins like no call of the slice
    tools: frozenset[str]
    shape: str  # of the answer that is asked for


@dataclass(frozen=True, slots=True)
class Told:
    """What the app said of a run: 1 is good, 0 is bad."""

    at: float
    who: str
    kind: str
    value: float


def read(row: Mapping[str, Any], cut: Cut) -> Call | None:
    """One row of `TraceStore.asked` with its scrubbed request. None when there is no making sense of it."""
    try:
        request = json.loads(row["request"])
        messages = [(str(m["role"]), _text(m.get("content"))) for m in request["messages"]]
        tools = [t["function"]["name"] for t in request.get("tools") or [] if isinstance(t.get("function"), dict)]
        wanted = request.get("response_format") or {}
        shape = f"{wanted.get('type') or 'text'} {(wanted.get('json_schema') or {}).get('name') or ''}".strip()
        first = messages[0][1]
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError):
        return None
    fits = len(first) >= len(cut.opening) + len(cut.ending)
    fits = fits and first.startswith(cut.opening) and first.endswith(cut.ending)
    if fits:
        messages[0] = (messages[0][0], first[len(cut.opening) : len(first) - len(cut.ending)])
    person = row.get("person")
    asked = "\n".join(text for role, text in messages if role not in ("assistant", "tool"))
    return Call(
        at=float(row["at"]),
        who=str(person or row.get("conversation") or row.get("run") or row["id"]),
        named=bool(person),
        inside=fits or row.get("route") in (f"student:{cut.model}", f"escalated:{cut.model}"),
        size=sum(len(text) for _, text in messages),
        text=_ends(asked),
        cut=len(asked) > 2 * KEPT or not fits,
        tools=frozenset(str(t)[:64] for t in tools),
        shape=shape[:80],
    )


def told(rows: Iterable[Mapping[str, Any]]) -> list[Told]:
    """Rows of `TraceStore.outcomes_between`. An `event` is left out: only the app knows which ones are good."""
    good = {"true": 1.0, "false": 0.0, '"up"': 1.0, '"down"': 0.0}
    out = []
    for r in rows:
        if r["kind"] in ("success", "thumbs", "score"):
            value = good[r["value"]] if r["value"] in good else float(r["value"])
            out.append(Told(float(r["at"]), str(r["person"] or r["run"]), r["kind"], value))
    return out


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content)
    return str(content or "")


def _ends(text: str) -> str:
    return text if len(text) <= 2 * KEPT else f"{text[:KEPT]}\n{text[-KEPT:]}"


def plain(text: str) -> list[str]:
    """Its words. Numbers and dates are all the same one: an app that writes today's date into its prompt says something
    new every day."""
    return [
        w if w.isalpha() and w not in DATES else "0" if w in DATES or any(c.isdigit() for c in w) else w
        for w in words_of(text)
    ]


def language(text: str) -> str:
    letters = [c for c in text if c.isalpha()][:1_000]
    other = Counter(unicodedata.name(c, "?").split()[0] for c in letters if c > "\u024f")
    if other and (most := other.most_common(1)[0])[1] >= 0.3 * len(letters):
        return SCRIPTS.get(most[0], most[0].capitalize())
    said = Counter(words_of(text))
    hits = sorted(((sum(said[w] for w in small), name) for name, small in SMALL_WORDS.items()), reverse=True)
    return hits[0][1] if hits[0][0] >= 2 and hits[0][0] > hits[1][0] else UNCLEAR


def pieces_of(text: str) -> frozenset[str]:
    w = plain(text)
    return frozenset(" ".join(w[i : i + PIECE]) for i in range(len(w) - PIECE + 1))
