"""Reads and compares the arguments of tool calls. Replay, fidelity and rewards all compare here, so that a call can't
count as the same in one place and as another in the next.

Two values are the same only if they are the same kind of thing: "5" is not 5, true is not 1, and 5.0 is 5 only because
JSON has one kind of number.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry

DEEPEST = 40  # levels; anything deeper is an attack or a mistake
WORDY = 4  # a text of this many words says something that can be said in other words
WORD = re.compile(r"[^\W_]+(?:[.,:/-](?=\d)\d+)*")  # 1,250.00 and 2026-12-05 are one word each

Schema = Mapping[str, Any]
Arguments = dict[str, Any]
Alike = Callable[[str, str], float]


class _Unfit(ValueError):
    pass


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len({k for k, _ in pairs}) != len(pairs):
        raise _Unfit("a field is given twice")  # one reader takes the first, another the last
    return dict(pairs)


def _constant(name: str) -> Any:
    raise _Unfit(f"{name} is not JSON")


def read_json(text: str) -> Any:
    """The value in a JSON text. A ValueError for whatever no app can use: NaN, 1e999, a field given twice, a value
    nested without end."""
    try:
        value = json.loads(text, object_pairs_hook=_object, parse_constant=_constant)
    except RecursionError as e:
        raise _Unfit("nested too deep") from e
    if any(isinstance(leaf, float) and not math.isfinite(leaf) for _, leaf in leaves(value)):
        raise _Unfit("a number too large for JSON")
    return value


def read_arguments(text: str) -> Arguments | None:
    """What a call asks for, or None when no tool could be called with it."""
    try:
        value = read_json(text.strip() or "{}")
        json.dumps(value, ensure_ascii=False).encode()  # half an emoji can't be sent, stored or hashed
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def leaves(value: Any, path: tuple[str | int, ...] = ()) -> Iterator[tuple[tuple[str | int, ...], Any]]:
    """Every single value and where it stands. An empty list or object is a value too."""
    if len(path) > DEEPEST:
        raise _Unfit("nested too deep")
    if isinstance(value, dict) and value:
        for k, v in value.items():
            yield from leaves(v, (*path, k))
    elif isinstance(value, list) and value:
        for i, v in enumerate(value):
            yield from leaves(v, (*path, i))
    else:
        yield path, value


def misfit(value: Any, schema: Schema) -> str | None:
    """What is wrong with a value, in a sentence for the model, or None. A schema that is broken itself, or that points
    outside, forbids nothing: nothing is fetched for it, and the tool's own code never minded either."""
    try:
        found = next(iter(Draft202012Validator(dict(schema), registry=Registry()).iter_errors(value)), None)
    except Exception:
        return None
    if found is None:
        return None
    where = ".".join(map(str, found.absolute_path))
    return f"{where}: {found.message}"[:300] if where else found.message[:300]


def normal(arguments: Arguments, schema: Schema) -> str:
    """The one way to write these arguments: what only JSON can tell apart is gone (order, 5.0 for 5, a field that is
    null or holds the declared default anyway). Spaces and capitals stay, since a tool may care about them."""
    fields, required = _fields(schema), schema.get("required") or ()

    def silent(name: str, value: Any) -> bool:
        if name in required:
            return False
        default = fields.get(name, {})
        return value is None or ("default" in default and same(value, default["default"]))

    kept = {k: _plain(v) for k, v in arguments.items() if not silent(k, v)}
    return json.dumps(kept, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _fields(schema: Schema) -> Mapping[str, Any]:
    found = schema.get("properties")
    return {k: v for k, v in found.items() if isinstance(v, dict)} if isinstance(found, dict) else {}


def _plain(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {unicodedata.normalize("NFC", k): _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def same(a: Any, b: Any) -> bool:
    """The same value of the same kind. Text may differ in capitals and spacing."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return tidy(a) == tidy(b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    return a is None and b is None


def tidy(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def words(text: str) -> list[str]:
    return WORD.findall(tidy(text))


def words_alike(a: str, b: str) -> float:
    """The share of words two texts have in common, 0 to 1. Extra words cost as much as missing ones. Texts with other
    numbers in them are not alike, however much the rest is."""
    x, y = Counter(words(a)), Counter(words(b))
    if {w for w in x if _has_digit(w)} != {w for w in y if _has_digit(w)}:
        return 0.0
    return dice(x, y) if x or y else float(tidy(a) == tidy(b))


def _has_digit(word: str) -> bool:
    return any(c.isdigit() for c in word)


def dice(a: Counter[str], b: Counter[str]) -> float:
    return 2 * (a & b).total() / (a.total() + b.total())


def nearness(asked: Arguments, recorded: Arguments, schema: Schema, alike: Alike = words_alike) -> float:
    """How near a recorded call is to what was asked, 0 to 1. Every field but free text has to be the same; the free
    text decides, by its least alike field."""
    a, b = dict(leaves(asked)), dict(leaves(recorded))
    if a.keys() != b.keys():
        return 0.0
    least = 1.0
    for path, value in a.items():
        other = b[path]
        if same(value, other):
            continue
        if not (_is_free(path, schema) and _is_wordy(value) and _is_wordy(other)):
            return 0.0
        least = min(least, alike(value, other))
    return least


def _is_wordy(value: Any) -> bool:
    return isinstance(value, str) and len(words(value)) >= 2


def _is_free(path: Sequence[str | int], schema: Schema) -> bool:
    """Whether a field is text a person would phrase in their own way, as far as the schema says."""
    field: Any = schema
    for step in path:
        if not isinstance(field, dict):
            return True
        field = field.get("items") if isinstance(step, int) else _fields(field).get(step)
    return not (isinstance(field, dict) and field.keys() & {"enum", "const", "pattern", "format"})


def closeness(given: Arguments, wanted: Arguments, schema: Schema) -> float:
    """How right a call's arguments are, 0 to 1: the share of fields that hold what the teacher's call held. After
    BFCL's checker, but stricter in one thing: in a text that one ignores ".", "-" and "/", so "1.5" passes for "15".

    A field of free text counts by the words it shares. A field too many counts as much as one too few."""
    a, b = (json.loads(normal(x, schema)) for x in (given, wanted))
    names = a.keys() | b.keys()
    if not names:
        return 1.0
    return sum(_right(a[n], b[n]) if n in a and n in b else 0.0 for n in names) / len(names)


def _right(given: Any, wanted: Any) -> float:
    if same(given, wanted):
        return 1.0
    if isinstance(given, str) and isinstance(wanted, str) and len(words(wanted)) >= WORDY:
        found = words_alike(given, wanted)
        return found if found >= 0.5 else 0.0
    if isinstance(given, dict) and isinstance(wanted, dict):
        return _mean(_right(given[k], wanted[k]) if k in given and k in wanted else 0.0 for k in given | wanted)
    if isinstance(given, list) and isinstance(wanted, list):
        pairs = (_right(x, y) for x, y in zip(given, wanted, strict=False))
        return sum(pairs) / max(len(given), len(wanted))
    return 0.0


def _mean(values: Iterable[float]) -> float:
    found = list(values)
    return sum(found) / len(found) if found else 0.0
