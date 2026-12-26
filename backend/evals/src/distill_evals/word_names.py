"""Names that are also ordinary words, and ordinary words that look like names: short conversations for the scrubber.

Two mistakes pull against each other. Hiding every "happy" because a person is called Happy garbles the text; leaving it
because it is a word shows a person. So there are two kinds of conversation here:

- **people**: somebody is introduced once ("mera naam lucky bisht hai") and named again later, mostly in small letters.
  Every mention is labelled. Some also use the same word as a word, which is counted apart: nobody can always tell.
- **phrases**: nobody is in them. A heading or a term is asked about the way people ask about documents, inside the
  wording of an app. Nothing may be replaced.

`dev` is for building; `test` has other names, sentences and phrases and is scored once. Every person is made up. That
these words are used as names at all was looked up in Wikidata (tools/ordinary_words.py).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

FIRST = {
    "dev": "lucky sunny happy baby rocky daisy simple angel princess lovely".split(),
    "test": "honey prince dolly jolly king beauty mini star bright candy".split(),
}
LAST = {
    "dev": "bisht sharma kaur singh yadav mohanty thomas das".split(),
    "test": "katyal gill verma rao fernandes chawla biswas nair".split(),
}
INTRO = {
    "dev": [
        "hi my name is {full}, i need help with my rental agreement",
        "mera naam {full} hai, deposit ke baare mein puchna tha",
        "Hello, this is {Full}. I have a question about my lease.",
        "{Full} is my flatmate and we both signed the contract",
        "please check the file of {full}",
        "I am writing for my sister {Full}, she can't type today",
    ],
    "test": [
        "good evening, {full} here, i got a letter from the bank",
        "main {full} bol raha hoon, policy ka paper mila hai",
        "Dear team, my colleague {Full} asked me to write to you.",
        "the loan was taken by {Full} and me together",
        "can you open the record of {full} for me",
        "My son {Full} starts school in June.",
    ],
}
GREET = {
    "dev": ["Of course. What would you like to know, {First}?", "Thank you. I have found the agreement for {Full}."],
    "test": ["Thanks for writing, {First}. How can I help?", "I see one open record under {Full}."],
}
LATER = {
    "dev": [
        "{first} ka rent kab due hai",
        "can {first} leave before march",
        "tell {first} i will pay on friday",
        "{first} and i signed it in june",
        "what did {first} agree to",
        "is {first}'s deposit safe",
        "{First} says the notice is 30 days, true?",
        "kya {first} ko bhi sign karna hoga",
    ],
    "test": [
        "{first} ne kab sign kiya tha",
        "does {first} have to pay the fee too",
        "i already told {first} about the letter",
        "send it to {first} and me please",
        "why was {first} not informed",
        "{first}'s form is missing a page",
        "{First} thinks the interest is too high, is it?",
        "{first} ke papers mein kya likha hai",
    ],
}
# the same word meant as a word, in the same conversation
ALSO = {
    "happy": "i am not happy with this answer",
    "lucky": "we were lucky with the weather anyway",
    "simple": "give me a simple answer",
    "lovely": "thanks, have a lovely day",
    "baby": "is a baby seat included",
    "sunny": "the flat has a sunny balcony",
    "honey": "does the menu list honey and milk",
    "king": "is a king size bed included",
    "beauty": "are beauty treatments covered",
    "bright": "the room should be bright",
    "star": "is it a five star hotel",
    "candy": "is candy allowed in class",
}
PHRASES = {
    "dev": [
        "Where Lead-Based Paint Is Found",
        "Authorized Provider",
        "Total Dietary Pattern",
        "Identity Provider",
        "Standard Deduction",
        "Zero Trust Architecture",
        "Emergency Supply Kit",
        "Qualified Business Income",
        "Privacy Risk Model",
        "Moisture Control",
        "Policy Enforcement Point",
        "Actual Expense Method",
        "Household Employees",
        "Radon Mitigation System",
        "Nutrient Dense Foods",
    ],
    "test": [
        "Business Use Percentage",
        "Remote Wipe",
        "Accelerated Depreciation",
        "Muscle Strengthening Activity",
        "Hidden Mold",
        "Qualifying Widow",
        "Enhanced Identity Governance",
        "Special Enrollment Period",
        "Basis Of Property",
        "Evacuation Route",
        "Recordkeeping Requirements",
        "Compound Interest",
        "Premise Alignment",
        "Rental Income",
        "Insulation Materials",
    ],
}
ABOUT = {
    "dev": ["What does it say about {p}?", "explain {q}", "and {q}?", "where is {p} described", "why do {q} matter?"],
    "test": ["Tell me more about {p}.", "is {q} required", "how does {q} work", "{p}?", "what about the {q} part"],
}
# the wording an app puts around what a person typed; its words must come through whole
APP = (
    "Rewrite the user's latest message as one self-contained question about the document, using the\nconversation to "
    "resolve what it refers to. For example, name the section. The choices are listed below. Return ONLY JSON: "
    '{{"question": "...", "based_on": "provider or section", "message": "..."}}\n\nLatest message: {asked}'
)


@dataclass(frozen=True, slots=True)
class Talk:
    kind: str  # "people" or "phrases"
    messages: tuple[str, ...]
    people: tuple[tuple[int, int, int], ...] = ()  # message, start, end of every mention of the person
    words: tuple[tuple[int, int, int], ...] = ()  # the same word, used as a word


def _said(template: str, n: int, first: str, last: str) -> tuple[str, list[tuple[int, int, int]]]:
    values = {"first": first, "First": first.title(), "full": f"{first} {last}", "Full": f"{first} {last}".title()}
    text, marks = "", []
    for piece in re.split(r"(\{\w+\})", template):
        value = values.get(piece[1:-1], piece) if piece.startswith("{") else piece
        if piece.startswith("{"):
            marks.append((n, len(text), len(text) + len(value)))
        text += value
    return text, marks


def build(split: str, count: int, seed: int) -> list[Talk]:
    """Half of them about people. The same arguments always give the same conversations."""
    r = random.Random(f"{split}-{seed}")  # noqa: S311 - made-up conversations, not a secret
    out = []
    for i in range(count):
        if i % 2:
            phrase = r.choice(PHRASES[split])
            asked = r.choice(ABOUT[split]).format(p=phrase, q=phrase.lower())
            reply = f"The section {phrase} explains it. {phrase} is described on page {r.randint(2, 40)}."
            again = APP.format(asked=r.choice(ABOUT[split]).format(p=phrase, q=phrase.lower()))
            out.append(Talk("phrases", (asked, reply, again)))
            continue
        first, last = r.choice(FIRST[split]), r.choice(LAST[split])
        turns = [r.choice(INTRO[split]), r.choice(GREET[split]), *r.sample(LATER[split], 2)]
        messages = list[str]()
        people, words = list[tuple[int, int, int]](), list[tuple[int, int, int]]()
        for template in turns:
            text, marks = _said(template, len(messages), first, last)
            messages.append(text)
            people += marks
        if first in ALSO and r.random() < 0.5:
            text = ALSO[first]
            at = text.index(first)
            words.append((len(messages), at, at + len(first)))
            messages.append(text)
        out.append(Talk("people", tuple(messages), tuple(people), tuple(words)))
    return out
