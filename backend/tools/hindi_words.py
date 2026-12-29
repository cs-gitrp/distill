"""List Hindi words as they are typed in Latin letters, by whether people are called that. Makes
`distill_learning/hindi_words.txt`.

    python tools/hindi_words.py <kaikki.org-dictionary-Hindi.jsonl> <given.tsv> <family.tsv> <indians.tsv> \\
        <babynames.tsv> <open-english-wordnet folder> > <out>

- The words: every Hindi word and its forms in the English Wiktionary (CC BY-SA 4.0), as extracted by kaikki.org, with
  the transliteration given there. "ब्याज" is byāj there and byaj, byaaj or biyaj in a chat, so the list holds one
  spelling for all of them (`spelling.fold`), and what somebody typed is looked up in that form.
- The counts of names are those of `ordinary_words.py`, brought to the same form. A word is only on the first list if
  nobody is called that by any of them. The second list has those that hardly anybody is: they show that a sentence is
  Hindi, but are not left because of that.
- Suraj (sun), Kamal (lotus) and Sona (gold) are names that are things in nature. Which words are, their English meaning
  says, looked up in Open English WordNet 2024 (CC BY 4.0). Every other name that is somehow in the dictionary (Rohan)
  is left out: it is a name. The fourth list has what only such a thing has: "suraj ki roshni" is the light of the sun.
- Then come the words sentences are built with, by Wiktionary's word classes: pronouns, postpositions,
  conjunctions, determiners, particles and numbers, and then adverbs. They tell that a sentence is Hindi, so people
  may be called that ("maine", "kya", "abhi"), but no more than a few Indians. In a chat "mujhe" is also "muje". The
  list after them has those that somebody is called, by any count: being such a word is no reason to leave them.
- The very last are names that come to the same spelling as such a word and aren't how it is written (Kinsey, Jessa),
  or are the family name of many (Barr).
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from distill_learning.spelling import fold
from ordinary_words import children, counts, indians

HEADER = """\
# Hindi words in Latin letters, in the one spelling of `spelling.fold`. Made by backend/tools/hindi_words.py.
# Words: the English Wiktionary (https://en.wiktionary.org), extracted by https://kaikki.org, CC BY-SA 4.0. Changed:
# only the transliterations were taken, brought to one spelling and sorted by how many people are called that. This file
# is under the same licence. Counts of names: Wikidata and babynames, CC0."""
# The files of WordNet for objects in nature, phenomena, plants, shapes, substances and times
NATURE = {17, 19, 20, 25, 27, 28}
OF_NATURE = NATURE - {28}  # "suraj ka din" may be somebody's day
BUILDS = {"pron", "postp", "prep", "conj", "det", "article", "particle", "num"}
NO_WORD = {"character", "suffix", "prefix", "symbol", "combining_form", "interfix", "punct", "name"}


def typed(word: str) -> set[str]:
    """Wiktionary's transliteration as people would type it: "chuṭṭī" is written with c for "ch", and "thoṛā" is mostly
    "thoda", but "thora" too."""
    return {_typed(word.replace("ṛ", letter)) for letter in "dr"}


def _typed(word: str) -> str:
    word = word.lower().replace("ch", "chh").replace("c", "ch").replace("chhh", "chh")
    word = word.replace("ś", "sh").replace("ṣ", "sh").replace("ŕ", "ri").replace("ŋ", "n")
    word = unicodedata.normalize("NFD", word).replace("\u0303", "n").replace("\u0310", "n")
    return "".join(c for c in word if not unicodedata.combining(c))


def spoken(entry: Mapping[str, Any]) -> Iterator[str]:
    """How the word and its forms are pronounced."""
    for form in entry.get("forms", []):
        yield form.get("roman") or (form["form"] if "romanization" in form.get("tags", []) else "")
    for head in entry.get("head_templates", []):
        if m := re.search(r"•\s*\(([^(),]+)", head.get("expansion", "")):  # not "(demonstrative)"
            yield m[1].split("Urdu")[0]


def meaning(entry: Mapping[str, Any], english: Mapping[str, set[int]]) -> set[int]:
    """What kind of thing its first meaning is: "the sun" is an object in nature."""
    gloss = next((g for sense in entry.get("senses", [])[:1] for g in sense.get("glosses", [])[-1:]), "")
    first = re.split(r"[,;:(]| of ", re.sub(r"\([^)]*\)", "", gloss))[0].strip().lower()
    first = re.sub(r"^(?:an?|the) ", "", first).replace(" ", "_")
    return english.get(first, set())


def meanings(folder: str) -> dict[str, set[int]]:
    """The files of the first two meanings of an English noun."""
    out = dict[str, set[int]]()
    for line in (Path(folder) / "index.sense").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"([a-z_]+)%1:(\d\d):\d\d:: \d+ [12] ", line):
            out.setdefault(m[1], set()).add(int(m[2]))
    return out


def main() -> None:
    words, things = set[str](), dict[str, set[int]]()
    classes, written = dict[str, set[str]](), set[str]()
    english = meanings(sys.argv[6])
    with Path(sys.argv[1]).open(encoding="utf-8") as f:
        for entry in map(json.loads, f):
            if entry["pos"] in NO_WORD:
                continue
            for said in map(str.strip, spoken(entry)):
                if " " not in said or entry["pos"] == "verb":  # "karta hai"; elsewhere it's a whole phrase
                    parts = [w for part in re.split(r"[\s/-]+", said) for w in typed(part)]
                    forms = {fold(w) for w in parts if re.fullmatch("[a-z]+", w)}
                    words |= forms
                    if " " not in said:
                        written.update(parts)
                        for form in forms:
                            classes.setdefault(form, set()).add(entry["pos"])
                    if entry["pos"] == "noun":
                        for form in forms:
                            things.setdefault(form, set()).update(meaning(entry, english))
    first, later = indians(sys.argv[4])
    names = [Counter[str]() for _ in range(5)]
    of_all = (counts(sys.argv[2]), counts(sys.argv[3]), first, later, children(sys.argv[5]))
    for together, one in zip(names, of_all, strict=True):
        for name, n in one.items():
            together[fold(name)] += n
    given, family, first, later, born = names
    held = {name for people in names for name in people}
    nobody, hardly, too = list[str](), list[str](), list[str]()
    for w in sorted(w for w in words if len(w) > 2):
        if w not in held:
            nobody.append(w)
        elif given[w] <= 2 and family[w] <= 10 and first[w] <= 1 and later[w] <= 2 and born[w] <= 50:
            hardly.append(w)
        elif things.get(w, set()) & NATURE:
            too.append(w)
    for w in [w for w, of in classes.items() if of & BUILDS]:
        classes.setdefault(re.sub("(?<=[bdgjkt])h", "", w), set()).update(classes[w])

    def built_with(of: set[str]) -> list[str]:
        found = sorted(w for w in classes if len(w) > 1 and classes[w] & of)
        return [w for w in found if first[w] < 5 and later[w] < 100 and given[w] < 500 and born[w] < 10_000]

    has = sorted(w for w in {*nobody, *hardly, *too} if things.get(w, set()) & OF_NATURE)
    print(HEADER)
    print("\n[nobody is called this]", *nobody, sep="\n")
    print("\n[hardly anybody is called this]", *hardly, sep="\n")
    print("\n[things in nature that people are called after]", *too, sep="\n")
    print("\n[what such a thing has]", *has, sep="\n")
    builds = built_with(BUILDS)
    print("\n[pronouns, postpositions, conjunctions, determiners, particles, numbers]", *builds, sep="\n")
    adverbs = sorted({*built_with({"adv"})}.difference(builds))
    print("\n[adverbs]", *adverbs, sep="\n")
    little = {*builds, *adverbs}
    many = ((of_all[0], 10), (of_all[1], 50), (of_all[2], 2), (of_all[4], 100))
    called = {name for people, n in many for name in people if people[name] >= n}
    sounds = {n for n in called if n.isascii() and fold(n) in little}
    others = sorted(n for n in sounds if n not in written or of_all[1][n] >= 200)
    print("\n[of these, what somebody is called]", *sorted(little & held), sep="\n")
    print("\n[names that sound like one of these]", *others, sep="\n")


if __name__ == "__main__":
    main()
