"""List the words for people by what they do or are: "warden", "policyholder". Makes `distill_learning/role_words.txt`.

    python tools/role_words.py <open-english-wordnet folder> <given.tsv> <family.tsv> <indians.tsv> <census> \\
        <babynames.tsv> <ordinary_words.txt> <africans.tsv> > <out>

- The words: Open English WordNet 2024 (CC BY 4.0), the nouns it files under "person", without names and what is
  written like one (Swiss, Marxist).
- The counts of names are those of `ordinary_words.py`. A word that nobody is called by any of them is no name wherever
  it stands. For one that somebody is called the words around it decide: "huntsman" on the second list, and those that
  more are called (Dean, Mason, Buddy) on the third, but only if a person is their first meaning.
- "Preparers" and "prover" are on no list, so the scrubber makes them from "preparer" and "prove" by itself. If hardly
  anybody is called such a word ("lenders"), it is on the second list. The last list are the names that only look made
  that way: Glover, Samer. For it the list of words nobody is called is read, so that one is made first.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

from distill_learning.spelling import made_from
from ordinary_words import NO_NAME_GIVEN, africans, census, children, counts, indians, is_first_name, uses

PERSON = 18  # the number of the file "noun.person" in WordNet
HEADER = """\
# Words for people by what they do or are. Made by backend/tools/role_words.py.
# Words: Open English WordNet 2024, https://en-word.net, CC BY 4.0, which builds on Princeton WordNet 3.1,
# copyright 2011 by Princeton University. Only single words that mean a person were taken, and sorted by how many people
# are called that. Counts of names: Wikidata, CC0, the US census of 1990, and babynames, CC0."""


def main() -> None:
    folder = Path(sys.argv[1])
    words = set[str]()
    for line in (folder / "data.noun").read_text(encoding="utf-8").splitlines():
        head = line.split(" | ")[0].split(" ")
        if line[:1].isdigit() and int(head[1]) == PERSON and "@i" not in head:  # "@i": one real person
            words.update(w for n in range(int(head[3], 16)) if re.fullmatch(r"[a-z]{3,}", w := head[4 + 2 * n]))
    first = dict[str, int]()  # the file of a word's first meaning
    for line in (folder / "index.sense").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"([a-z]{3,})%1:(\d\d):\d\d:: \d+ 1 ", line):
            first[m[1]] = int(m[2])
    african = Counter({w: n for w, n in africans(sys.argv[8]).items() if n > 1})  # one "Editor" may be no name
    given, family = counts(sys.argv[2]), counts(sys.argv[3])
    begins, later = indians(sys.argv[4])
    last, women, men = census(sys.argv[5])
    kids = children(sys.argv[6])
    unused = Path(sys.argv[7]).read_text(encoding="utf-8").split("\n[")[1].split()

    def hardly_anybody(w: str, most_born: int = 500) -> bool:
        born = 0 if w in NO_NAME_GIVEN else kids[w]
        few = given[w] + african[w] <= 5 and family[w] <= 30 and last.get(w, 0) <= 0.001  # per cent of Americans
        return few and begins[w] < 2 and later[w] <= 5 and born < most_born and w not in women and w not in men

    held = {*given, *african, *family, *begins, *later, *last, *women, *men, *(kids.keys() - NO_NAME_GIVEN)}
    nobody = sorted(words - held)
    few = set(filter(hardly_anybody, words & held))
    too = sorted(w for w in (words & held) - few if first.get(w) == PERSON)
    used = uses(sys.argv[1])
    names = [w for w in too if is_first_name(kids[w], given[w], begins[w], used[w])]
    many, made = {w + "s" for w in {*nobody, *few}} & held, made_from(unused) & held
    anybody = {w for people in (given, african, family, begins, kids) for w, n in people.items() if n > 5} | {*last}
    looks_made = {w for w in many | (made & anybody) if not hardly_anybody(w, 100)}
    few = (few | many | made).difference(looks_made, unused)
    others = sorted((looks_made | {w + "s" for w in few} & held).difference(few, unused))
    print(HEADER)
    print("\n[nobody is called this]", *nobody, sep="\n")
    print("\n[hardly anybody is called this]", *sorted(few), sep="\n")
    print("\n[people are called this too]", *too, sep="\n")
    print("\n[of these, a first name more than a word]", *names, sep="\n")
    print("\n[names that look made from another word]", *others, sep="\n")


if __name__ == "__main__":
    main()
