"""List the names that are more a name than a word in Hindi written in Latin letters: "suman", "kalpana", but not
"umar", which is also "age". Makes `distill_learning/mostly_names.txt`.

    python tools/mostly_names.py <folder with the sources> > <out>

A word is on the list if the share of people who are called that is at least twice its share of the words people write.

- How often a word is written, per million, is counted in text nobody here wrote. Most Hindi is written in its own
  letters, so the most is known about conversation there: OpenSubtitles 2018, counted by FrequencyWords (CC BY-SA 4.0),
  each word read through the transliteration in Wiktionary (`hindi_words.typed`). Then news in Latin letters
  (COMI-LINGUA, CC BY 4.0). Both are careful, and people who chat aren't: "kardo", "huwe", "subha". Those come from
  posts (PHINC, CC BY 4.0) and from what people ask an assistant (the training part of Hinglish-TOP, Apache-2.0,
  without the people in it), which count less, because the first is short and the second is all about alarms and the
  weather.
- How many people are called that: the names of 92,277 people from India for the first list, which is in the one
  spelling of `spelling.fold` (Aarti, Arti), if at least two have it. Everybody else, by the counts of
  `ordinary_words.py`, is on the second as it is written: "jaane" (to go) is not Jane. Indian family names count half,
  family names from elsewhere and names from the USA a third.

The sources, in one folder: `hindi.jsonl` (kaikki.org), `hi_full.txt`, `MT_train.csv`, `phinc.csv`, `made.tsv` (the
made part of Hinglish-TOP) and those of `ordinary_words.py`: `given.tsv`, `family.tsv`, `indians.tsv`, `babynames.tsv`
and the census in `census/`.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from distill_learning.spelling import fold
from hindi_words import NO_WORD, spoken, typed
from ordinary_words import census, children, counts, indians

HEADER = """\
# Names that are more a name than a word in Hindi written in Latin letters. Made by backend/tools/mostly_names.py.
# Names: Wikidata, the US census of 1990 and babynames, CC0. Which of them are here was decided by how often a word is
# written in OpenSubtitles 2018 (http://www.opensubtitles.org) as counted by https://github.com/hermitdave/FrequencyWords
# (CC BY-SA 4.0), read through https://en.wiktionary.org (CC BY-SA 4.0), in COMI-LINGUA (CC BY 4.0, IIT Gandhinagar), in
# PHINC (CC BY 4.0, V. Srivastava and M. Singh) and in Hinglish-TOP (Apache-2.0, Google). This file is under
# CC BY-SA 4.0."""
SMALL = re.compile(r"(?<![\w@#'’./-])[a-z]{2,}(?![\w@’'/-])")
A_PERSON = {
    *("SL:RECIPIENT", "SL:SENDER", "SL:CONTACT", "SL:CONTACT_ADDED", "SL:CONTACT_REMOVED", "SL:CONTACT_RELATED"),
    *("SL:ATTENDEE", "SL:ATTENDEE_EVENT", "SL:ATTENDEE_ADDED", "SL:ORGANIZER_EVENT", "SL:PERSON_REMINDED"),
    "SL:NAME_APP",
}
UNSEEN = 0.3  # per million, for a word that none of the texts has
FEW = 2  # Indians, or people elsewhere per million


def without_people(parse: str) -> str:
    """The words of a request that are in no part for a person: "[SL:CONTACT suman ] ko call karo" is "ko call karo"."""
    out, inside = list[str](), list[str]()
    for word in parse.split():
        if word.startswith("["):
            inside.append(word[1:])
        elif word == "]":
            inside = inside[:-1]
        elif not A_PERSON & {*inside}:
            out.append(word)
    return " ".join(out)


def rows(path: Path, of: str, delimiter: str = ",", quotechar: str = '"') -> Iterator[str]:
    csv.field_size_limit(10**9)
    with path.open(encoding="utf-8", newline="") as f:
        yield from (row[of] or "" for row in csv.DictReader(f, delimiter=delimiter, quotechar=quotechar))


def share(found: Mapping[str, int], total: float | None = None) -> dict[str, float]:
    """Per million, in the one spelling."""
    out, total = Counter[str](), total or sum(found.values())
    for word, n in found.items():
        out[fold(word)] += n
    return {word: 1e6 * n / total for word, n in out.items()}


def conversation(subtitles: Path, wiktionary: Path) -> dict[str, float]:
    """How often each word is said, read from Hindi letters into Latin ones."""
    plain = str.maketrans("", "", "\u093c")  # the dot below a letter is often left out
    read = dict[str, set[str]]()
    with wiktionary.open(encoding="utf-8") as f:
        for entry in map(json.loads, f):
            if entry["pos"] in NO_WORD:
                continue
            pairs = [(x["form"], x["roman"]) for x in entry.get("forms", []) if x.get("roman")]
            for head in entry.get("head_templates", []):
                if m := re.match(r"([\u0900-\u097f]+) •", head.get("expansion", "")):
                    pairs += [(m[1], said.strip()) for said in spoken({"head_templates": [head]})]
            for form, said in pairs:
                if " " not in form:
                    read.setdefault(form.translate(plain), set()).update(typed(said))
    said, total = Counter[str](), 0
    for line in subtitles.read_text(encoding="utf-8").splitlines():
        word, n = line.split()
        total += int(n)
        word = word.translate(plain)
        latin = read.get(word) or read.get(word.replace("ँ", "ं")) or read.get(word.replace("ां", "ाँ")) or set()
        for one in {fold(w) for w in latin if re.fullmatch("[a-z]+", w)}:
            said[one] += int(n)
    return {word: 1e6 * n / total for word, n in said.items()}


def news(path: Path) -> dict[str, float]:
    small, words = Counter[str](), 0
    for text in {t for one in rows(path, "Annotator_1_RH_translation") if (t := one.strip())}:
        if not re.search("[\u0900-\u097f]", text):
            words += len(found := re.findall(r"[A-Za-z']+", text))
            small.update(w for w in found if w.islower())
    return share(small, words)


def typing(texts: Iterable[str]) -> dict[str, float]:
    found = Counter(w for text in texts for w in SMALL.findall(text))
    return share({w: n for w, n in found.items() if n > 1}, found.total())


def main() -> None:
    of = Path(sys.argv[1])
    said, printed = conversation(of / "hi_full.txt", of / "hindi.jsonl"), news(of / "MT_train.csv")
    posted = typing(rows(of / "phinc.csv", "Sentence"))
    asked = typing(map(without_people, rows(of / "made.tsv", "cs_parses", delimiter="\t", quotechar="\0")))

    def written(word: str) -> float:
        chat = 0.5 * posted.get(word, 0) + 0.1 * asked.get(word, 0)
        return (said.get(word, 0) + printed.get(word, 0)) / 2 + chat + UNSEEN

    first, later = map(Counter, indians(str(of / "indians.tsv")))
    people = Counter[str](), Counter[str]()
    for together, one in zip(people, (first, later), strict=True):
        for name, n in one.items():
            together[fold(name)] += n
    begins, ends = (share(p) for p in people)
    by_sound = {
        name
        for name in {*begins, *ends}
        if len(name) > 1 and people[0][name] + people[1][name] >= FEW
        if max(begins.get(name, 0), ends.get(name, 0) / 2) >= 2 * written(name)
    }
    given, family = counts(str(of / "given.tsv")), counts(str(of / "family.tsv"))
    born = children(str(of / "babynames.tsv"))
    last = census(str(of / "census"))[0]
    kinds: list[tuple[Mapping[str, float], float, float]] = [
        (given, given.total(), 1.0),
        (family, family.total(), 0.3),
        (born, born.total(), 0.3),
        (last, 100, 0.3),
    ]
    elsewhere = defaultdict[str, float](float)
    for names, total, weight in kinds:
        for name, many in names.items():
            elsewhere[name.lower()] = max(elsewhere[name.lower()], 1e6 * weight * many / total)
    as_written = {
        name
        for name, n in elsewhere.items()
        if re.fullmatch("[a-z]{3,}", name) and n >= FEW and fold(name) not in by_sound and n >= 2 * written(fold(name))
    }
    print(HEADER)
    print("\n[names from India, in the one spelling]", *sorted(by_sound), sep="\n")
    print("\n[names from elsewhere, as they are written]", *sorted(as_written), sep="\n")


if __name__ == "__main__":
    main()
