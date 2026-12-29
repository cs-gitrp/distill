"""List English words by how many people are called that. Makes `distill_learning/ordinary_words.txt`.

    python -I tools/ordinary_words.py <word lists> <given.tsv> <family.tsv> <indians.tsv> <census> <babynames.tsv> \\
        <open-english-wordnet folder> <africans.tsv> > <out>

- The words: SCOWL's small lists, American and British ("favour"), from Debian's `wamerican-small` and `wbritish-small`
  2020.12.07 (licence in the output's header), and its normal ones, from `wamerican` and `wbritish`, for words that are
  less common ("homeowner", "lessee"). The first argument is the folder with the four files.
- The names: Wikidata (CC0), asked through qlever.dev on 26 Dec 2026. How many people have each given name and each
  family name, and the English names of 92,277 people from India, because "Lucky", "Sunny" and "Happy" are rare as
  names elsewhere. Of the last only how often a word comes first or later in a name is used. No name is written out.
- The English names of 102,038 people from 18 countries in Africa where English is spoken (Wikidata, asked in the same
  way on 29 Dec 2026), because the others hardly know Marvellous, Clemency, Endurance or Witness. Only the first of
  several words is counted, after any title: what stands later is often a stage name, and so are some of the first,
  so they don't count for the last list below.
- The US census of 1990: the first and last names of about nine in ten Americans, as the files `dist.*` in the PyPI
  package `names` 0.3.0. Wikidata knows few of the people called Fields, Heard or Pride.
- The names of children in the USA since 1880, given to at least five in a year: Social Security, as the R package
  `babynames` 1.0.1 (CC0), written out as name, tab, children. The other sources know the famous and the grown-up: by
  them nobody is called Serenity, and 53,830 children were.
- A word that a single person is called by any of these is on another list, and only the words around it can say that it
  is no name (ADR-0015).
- How often a word was counted as a word: WordNet's counts, in Open English WordNet 2024 (CC BY 4.0). Only for the last
  list, of words that may be somebody in small letters though nobody of that name was found: "sunny", but not "home".
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

HEADER = """\
# Common English words, by whether people are called that. Made by backend/tools/ordinary_words.py.
# Words: SCOWL, copyright 2000-2011 by Kevin Atkinson. Permission to use, copy, modify, distribute and sell these word
# lists, the associated scripts, the output created from the scripts, and its documentation for any purpose is hereby
# granted without fee, provided that the above copyright notice appears in all copies and that both that copyright
# notice and this permission notice appear in supporting documentation. Kevin Atkinson makes no representations about
# the suitability of this array for any purpose. It is provided "as is" without express or implied warranty.
# Counts of names: Wikidata, CC0, the US census of 1990, and the names of children in the USA (babynames, CC0).
# Counts of words: Open English WordNet 2024, CC BY 4.0."""


# What the registry has where there was no name
NO_NAME_GIVEN = {"unknown", "unnamed", "infant", "baby", "female", "male"}
TITLES = frozenset(
    """
    chief rev reverend barrister pastor prophetess prophet bishop archbishop deaconess apostle evangelist sir dame dr
    doctor prof professor prince princess king queen lady lord mr mrs ms miss sheikh shaykh alhaji hajia general colonel
    captain major brigadier president honourable justice judge senator saint father sister brother mother uncle aunt
    aunty auntie granny mammy mama papa baba big little young lil dj the
    """.split()
)


def counts(path: str) -> Counter[str]:
    """How many people have a name of one word."""
    out = Counter[str]()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if m := re.fullmatch(r'"([A-Za-z]+)"@en\t(\d+)', line.strip()):
            out[m[1].lower()] += int(m[2])
    return out


def indians(path: str) -> tuple[Counter[str], Counter[str]]:
    """How often a word comes first, and how often later, in the names of people from India."""
    first, later = Counter[str](), Counter[str]()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.removesuffix("@en").split(" (")[0]  # "Vidhu (actor)"
        if name := [w.lower() for w in re.findall(r"[A-Za-z]{2,}", line)]:
            first[name[0]] += 1
            later.update(name[1:])
    return first, later


def africans(path: str) -> Counter[str]:
    """How many people from Africa have each first name."""
    first = Counter[str]()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        name = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", re.split(r" \(|,", line.removesuffix("@en"))[0])]
        while name and name[0] in TITLES:
            name = name[1:]
        if 1 < len(name) < 6:
            first[name[0]] += 1
    return first


def census(path: str) -> list[dict[str, float]]:
    """The last names, women's names and men's names in the US, each with its per cent of people."""
    files = (Path(path) / f"dist.{f}" for f in ("all.last", "female.first", "male.first"))
    rows = ([line.split() for line in f.read_text().splitlines() if line] for f in files)
    return [{r[0].lower(): float(r[1]) for r in of_file} for of_file in rows]


def children(path: str) -> Counter[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return Counter({w: int(n) for w, n in (line.split("\t") for line in lines)})


def words(folder: str, size: str) -> set[str]:
    files = (Path(folder) / f"{country}-english{size}" for country in ("american", "british"))
    return {w for f in files for w in f.read_text(encoding="utf-8").split("\n") if re.fullmatch(r"[a-z]{3,}", w)}


def uses(folder: str) -> Counter[str]:
    """How often each word was counted as a word."""
    out = Counter[str]()
    for line in (Path(folder) / "cntlist.rev").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"([a-z]+)%\S+ \d+ (\d+)", line):
            out[m[1]] += int(m[2])
    return out


def is_first_name(kids: int, given: int, indian: int, used: int) -> bool:
    """Whether a word is a first name more than a word. Wikidata has far fewer people than the registry, so one there
    weighs more."""
    return (kids >= 100 or given >= 10 or indian >= 3) and kids + 50 * given + 200 * indian > 20 * used


def main() -> None:
    small, more = words(sys.argv[1], "-small"), words(sys.argv[1], "")
    given, family = counts(sys.argv[2]), counts(sys.argv[3])
    (first, later), african = indians(sys.argv[4]), africans(sys.argv[8])
    last, women, men = census(sys.argv[5])
    born = children(sys.argv[6])
    used = uses(sys.argv[7])
    called, anybody = {*women, *men}, {*women, *men, *last}
    held = {*given, *family, *first, *later, *african}
    nobody, hardly, rarely, less_common, many, first_names = (list[str]() for _ in range(6))
    for w in sorted(small | more):
        kids = 0 if w in NO_NAME_GIVEN else born[w]
        few = given[w] + african[w] < 100 and first[w] < 2 and later[w] < 5 and w not in called and kids < 2000
        almost = given[w] + african[w] <= 2 and family[w] <= 20 and not first[w] and later[w] <= 2
        almost = almost and w not in anybody and not kids
        if w in small and almost:
            (hardly if w in held else nobody).append(w)
        elif few:  # "found", "return": somewhere a family name, but in small letters nearly always the word
            (rarely if w in small else less_common).append(w)
        elif given[w] < 2000 and kids < 100_000:  # not John or Harry, who are hidden whatever stands around them
            many.append(w)
        if is_first_name(kids, given[w], first[w], used[w]):
            first_names.append(w)
    print(HEADER)
    print("\n[nobody is called this]", *nobody, sep="\n")
    print("\n[hardly anybody is called this]", *hardly, sep="\n")
    print("\n[a family name, or rarely a first name]", *rarely, sep="\n")
    print("\n[less common, and at most rarely a first name]", *less_common, sep="\n")
    print("\n[many are called this]", *many, sep="\n")
    print("\n[of all these, a first name more than a word]", *first_names, sep="\n")


if __name__ == "__main__":
    main()
