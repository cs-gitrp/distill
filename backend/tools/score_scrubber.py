"""Score the scrubber on the seeded set. Run in GitHub Actions ("Scrubber score"), where the name model fits.

    python tools/score_scrubber.py <dev|test|second> <how many> <seed>

How it counts, fixed before the `test` half was ever scored:
- each snippet goes through the whole scrubber as a user message in a run of its own;
- a detail is found when every letter and digit of it lies inside something the scrubber replaced, whatever it called it
  (hiding a phone number as a "card" still hides it); the bars C4.recall_all and C4.recall_checksum use this;
- `precision` is the share of replaced pieces that touch a labelled detail;
- `leaked` counts snippets whose stored text still holds a labelled detail in full: a second look, by another route.
The `test` half is scored once. Whatever it says is published.

`second` is another set, written blind after `test` was used up and the scrubber had changed. Fixed before it was ever
scored: 1,000 snippets from seed 4051, scored once, and published whatever it says. Counted as above, but for this:
- the 95% bar (C4.recall_all) is read on `recall_first_kinds`: names, emails, Indian phones, Aadhaar, PAN, cards, UPI,
  IFSC, GSTIN and vehicle numbers. Those are the kinds the first set had, and it is the set that bar was written for;
- `recall_all` stands beside it and counts the new kinds too: phones abroad, passports, voter ids, licences, bank
  accounts, IBANs and social security numbers. It has no bar;
- the 99% bar (C4.recall_checksum) is still read on Aadhaar, PAN and cards, every one of them;
- one way of writing one id was named in a report before the run, so nobody can call it blind. It counts like the rest,
  since leaving it out would lower a bar. `named_early` says how many of these there were and how many were found;
- home addresses, and passwords with one-time codes, have recall lines of their own (`ADDRESS`, `SECRET`). They are left
  out of every total, of the lines by language and of `leaked`. What was missed of them is listed apart;
- an address is found only when all of it is hidden, from the house to the PIN code. Hiding the street but not the town
  is a miss;
- a replaced piece that touches an address or a password is not a mistake, so it counts as right in `precision`;
- birth dates are not in the set, so nothing here says whether they are hidden;
- every miss is printed, not the first 40, because there is no second run to look at.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Collection

from distill_evals import pii_set_2
from distill_evals.pii_set import build
from distill_learning.names import NameFinder
from distill_learning.scrub import Scrubber

split, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
git = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
commit = subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()
scrubber = Scrubber(NameFinder(), b"score" * 8)
reply = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()
hit, total = Counter[str](), Counter[str]()
right = pieces = leaked = refused = touched = 0
missed: list[str] = []
missed_apart: list[str] = []
extra: list[str] = []
started = time.perf_counter()
snippets = pii_set_2.build(count, seed) if split == "second" else build(split, count, seed)
for n, s in enumerate(snippets):
    request = json.dumps({"model": "m", "messages": [{"role": "user", "content": s.text}]}).encode()
    kept = scrubber(f"run{n}", request, reply)
    refused += kept is None
    found = scrubber.find(s.text)
    covered = {i for f in found for i in range(f.start, f.end)}
    labelled = {i for a, b, _ in s.labels for i in range(a, b)}
    for f in found:
        good = bool(labelled & set(range(f.start, f.end)))
        pieces, right = pieces + 1, right + good
        if not good:
            extra.append(f"{f.kind}: {s.text[f.start : f.end]}")
    stored = "" if kept is None else kept[0].train + kept[0].display
    leaked += any(s.text[a:b] in stored for a, b, kind in s.labels if kind not in pii_set_2.APART)
    for a, b, kind in s.labels:
        ok = {i for i in range(a, b) if s.text[i].isalnum()} <= covered
        apart = kind in pii_set_2.APART
        names = [kind] if apart else ["all", kind, f"{kind}/{s.language}" if kind == "PERSON" else s.language]
        if pii_set_2.NAMED_EARLY.fullmatch(s.text[a:b]):
            names.append("named_early")
        for name in names:
            total[name] += 1
            hit[name] += ok
        if not ok:
            (missed_apart if apart else missed).append(f"{kind}: {s.text}")
    touched += bool(s.labels)


def recall(kinds: Collection[str]) -> float:
    return round(sum(hit[k] for k in kinds) / sum(total[k] for k in kinds), 4)


most = None if split == "second" else 40
out = {
    "commit": commit,
    "split": split,
    "seed": seed,
    "snippets": len(snippets),
    "snippets_with_details": touched,
    "recall_all": recall(["all"]),
    "recall_first_kinds": recall(pii_set_2.FIRST_KINDS),
    "recall_checksum": recall(["AADHAAR", "PAN", "CARD"]),
    "precision": round(right / pieces, 4),
    "by_kind": {k: f"{hit[k]}/{total[k]}" for k in sorted(total)},
    "leaked_snippets": leaked,
    "refused": refused,
    "ms_per_snippet": round((time.perf_counter() - started) * 1000 / len(snippets), 1),
    "missed": missed[:most],
    "missed_apart": missed_apart[:most],
    "replaced_for_nothing": extra[:most],
}
print(json.dumps(out, ensure_ascii=False, indent=1))
