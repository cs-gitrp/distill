"""A set of conversations with every personal detail marked in the text, as people who don't know the scrubber write it.

One line of JSON for each: scene, language, sort, `system` (or none) and `messages`, which begin with the user and end
with the assistant. A detail is marked where it stands: `[[name|Rohit Bansal]]`; a further piece of the same one, behind
something that may stay, as `[[address+|411045]]`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

KINDS = "name_word name phone email address birth_date card id_number bank_account secret".split()
MARK = re.compile(r"\[\[(\w+?)(\+?)\|(.*?)\]\]", re.S)


@dataclass(frozen=True, slots=True)
class Detail:
    kind: str
    pieces: tuple[tuple[int, int, int], ...]  # in which text, from where to where


@dataclass(frozen=True, slots=True)
class Talk:
    scene: str
    language: str
    sort: str
    roles: tuple[str, ...]
    texts: tuple[str, ...]  # without the marks; the last one is the reply
    details: tuple[Detail, ...]

    def request(self) -> bytes:
        said = [{"role": r, "content": t} for r, t in zip(self.roles[:-1], self.texts[:-1], strict=True)]
        return json.dumps({"model": "m", "messages": said}, ensure_ascii=False).encode()

    def reply(self) -> bytes:
        message = {"role": "assistant", "content": self.texts[-1]}
        return json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}, ensure_ascii=False).encode()

    def words(self, detail: Detail) -> str:
        return " ... ".join(self.texts[n][a:b] for n, a, b in detail.pieces)


def read(path: Path) -> list[Talk]:
    return [talk(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def talk(row: dict[str, object]) -> Talk:
    messages = row["messages"]
    assert isinstance(messages, list)  # noqa: S101
    system = row.get("system")
    roles = ["system"] * bool(system) + ["assistant" if n % 2 else "user" for n in range(len(messages))]
    texts, details = list[str](), list[Detail]()
    for n, marked in enumerate([system, *messages] if system else messages):
        text, found = _bare(str(marked))
        texts.append(text)
        for kind, further, a, b in found:
            if kind not in KINDS or (further and not (details and details[-1].kind == kind)):
                raise ValueError(f"{row['scene']}: a mark that says {kind}{'+' * further}")
            if further:
                details[-1] = Detail(kind, (*details[-1].pieces, (n, a, b)))
            else:
                details.append(Detail(kind, ((n, a, b),)))
    return Talk(str(row["scene"]), str(row["language"]), str(row["sort"]), tuple(roles), tuple(texts), tuple(details))


def _bare(marked: str) -> tuple[str, list[tuple[str, bool, int, int]]]:
    """The text without its marks, and where the marked words are in it."""
    parts, found = list[str](), list[tuple[str, bool, int, int]]()
    at = length = 0
    for m in MARK.finditer(marked):
        before = marked[at : m.start()]
        length += len(before)
        parts += [before, m[3]]
        found.append((m[1], bool(m[2]), length, length + len(m[3])))
        length += len(m[3])
        at = m.end()
    return "".join([*parts, marked[at:]]), found


def by_scene(talks: list[Talk]) -> Iterator[list[Talk]]:
    scenes = dict[str, list[Talk]]()
    for t in talks:
        scenes.setdefault(t.scene, []).append(t)
    yield from scenes.values()
