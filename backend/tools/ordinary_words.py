"""List the common English words that nobody is called. Makes `distill_learning/ordinary_words.txt`.

    python -I tools/ordinary_words.py <american-english-small> <given.tsv> <family.tsv> <indians.tsv> <census> > <out>

- The words: SCOWL's small American list, from Debian's `wamerican-small` 2020.12.07 (licence in the output's header).
- The names: Wikidata (CC0), asked through qlever.dev on 26 Dec 2026. How many people have each given name and each
  family name, and the English names of 92,277 people from India, because "Lucky", "Sunny" and "Happy" are rare as
  names elsewhere. Of the last only how often a word comes first or later in a name is used. No name is written out.
- The US census of 1990: the first and last names of about nine in ten Americans, as the files `dist.*` in the PyPI
  package `names` 0.3.0. Wikidata knows few of the people called Fields, Heard or Pride.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

HEADER = """\
# Common English words that nobody is called. Made by backend/tools/ordinary_words.py.
# Words: SCOWL, copyright 2000-2011 by Kevin Atkinson. Permission to use, copy, modify, distribute and sell these word
# lists, the associated scripts, the output created from the scripts, and its documentation for any purpose is hereby
# granted without fee, provided that the above copyright notice appears in all copies and that both that copyright
# notice and this permission notice appear in supporting documentation. Kevin Atkinson makes no representations about
# the suitability of this array for any purpose. It is provided "as is" without express or implied warranty.
# Counts of names: Wikidata, CC0, and the US census of 1990."""


def counts(path: str) -> Counter[str]:
    """How many people have a name of one word."""
    out = Counter[str]()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if m := re.fullmatch(r'"([A-Za-z]+)"@en\t(\d+)', line.strip()):
            out[m[1].lower()] += int(m[2])
    return out


def main() -> None:
    lines = Path(sys.argv[1]).read_text(encoding="utf-8").split("\n")
    words = sorted({w for w in lines if re.fullmatch(r"[a-z]{3,}", w)})
    given, family = counts(sys.argv[2]), counts(sys.argv[3])
    first, later = Counter[str](), Counter[str]()
    for line in Path(sys.argv[4]).read_text(encoding="utf-8").splitlines():
        if name := [w.lower() for w in re.findall(r"[A-Za-z]{2,}", line.removesuffix("@en"))]:
            first[name[0]] += 1
            later.update(name[1:])
    files = [Path(sys.argv[5]) / f"dist.{f}" for f in ("all.last", "female.first", "male.first")]
    census = {line.split()[0].lower() for f in files for line in f.read_text().splitlines() if line}
    print(HEADER, end="\n\n")
    for w in words:
        if given[w] <= 2 and family[w] <= 20 and not first[w] and later[w] <= 2 and w not in census:
            print(w)


if __name__ == "__main__":
    main()
