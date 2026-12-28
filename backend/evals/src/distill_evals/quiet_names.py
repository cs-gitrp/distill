"""People whose name is an ordinary word, written in small letters: the practice set for closing the gap of ADR-0015.

`word_names.py` found the gap (Star, Bright) and is used up. This one is for building only: 55 other names, each also
meant as the word it is, because hiding every "will" because somebody is called Will garbles the text. What closes the
gap is scored on a set that somebody else wrote.

A conversation introduces a person once with a family name and then says only the first name, in small letters. In two
of three conversations the same word is used as a word as well, before or after. Everybody here is made up.
"""

from __future__ import annotations

import random

from distill_evals.word_names import Talk, _said

LAST = "okafor moyo mehta reddy khan joseph dlamini parker iyer banda fernando pillai".split()
INTRO = [
    "hello, this is {Full}, i have a question about my policy",
    "my name is {full} and i need help with a form",
    "The tenant is {Full}. Can you find the lease?",
    "please look up the claim of {full}",
    "{Full} is my neighbour, we share the meter",
    "i write for {full}, who can't type today",
]
GREET = [
    "Good morning, {First}. What is it about?",
    "I have found one file under {Full}.",
    "Sure, I can help with that.",
]
PERSON = [
    "{first} says the landlord already has the keys",
    "did {first} get the refund",
    "ask {first} what the letter said",
    "i am waiting for {first} to send the form",
    "is this {first}'s policy or mine",
    "{first} and me are both on the lease",
    "call {first} first",
    "we never heard back from {first}",
    "what does page 4 say about {first}",
    "{first} wants to cancel",
    "the card belongs to {first}",
    "can you explain it to {first} in short",
    "{first} is 62 and retired",
    "was it {first} who paid",
    "hi {first}, did you see the letter",
    "i live with {first} since 2019",
    "how much did they charge {first}",
    "{first} ne form bhar diya kya",
    "{first} ko kab milega paisa",
    "kal {first} se baat hui thi",
    "{first} ji ka claim reject ho gaya",
    "aur {first} ke liye kya rule hai",
    "{first} bhi aayega kya",
    "{first} ka form kahan hai",
]
WORD = {
    "angel": ["is angel investing covered", "she was an angel about it"],
    "hope": ["i hope this helps", "there is still hope for a refund"],
    "grace": ["how long is the grace period", "do they give grace days"],
    "will": ["will it renew by itself", "when will the money come", "i will pay on monday"],
    "mark": ["mark the page for me", "tick the box or mark it with a cross"],
    "grant": ["does the bank grant loans to students", "who can apply for the grant"],
    "rose": ["the premium rose in june", "is rose water listed"],
    "joy": ["what a joy to read", "no joy with the hotline"],
    "faith": ["they acted in good faith", "does it mention faith schools"],
    "summer": ["is it closed in summer", "the summer rate is higher"],
    "dawn": ["the gate opens at dawn", "noise before dawn is not allowed"],
    "amber": ["what does amber light mean", "the lamp shows amber"],
    "autumn": ["the autumn term starts when", "is it due in autumn"],
    "ruby": ["is a ruby ring insured", "which ruby version does it need"],
    "pearl": ["are pearl earrings covered", "the colour is pearl white"],
    "sage": ["can i plant sage on the balcony", "add sage and salt"],
    "chase": ["do i have to chase the refund", "they chase late payers"],
    "rich": ["foods rich in iron", "only rich people pay that"],
    "frank": ["to be frank i don't get it", "a frank answer please"],
    "bill": ["the bill is too high", "why did the bill go up", "send me last month's bill"],
    "chance": ["is there any chance of a refund", "by chance i saw page 9"],
    "hunter": ["does a hunter need a licence", "what is a bargain hunter"],
    "cliff": ["what is the vesting cliff", "a house near a cliff"],
    "gift": ["is gift tax due", "can i return a gift"],
    "blessing": ["it was a blessing", "we have the bank's blessing"],
    "peace": ["peace of mind cover", "i just want peace and quiet"],
    "comfort": ["is comfort class refunded", "the chair is for comfort only"],
    "wisdom": ["wisdom teeth removal", "common wisdom says otherwise"],
    "praise": ["they praise the service", "it got a lot of praise"],
    "promise": ["is that a promise or a rule", "they promise a reply in 3 days"],
    "success": ["is the success fee capped", "without success so far"],
    "sky": ["is sky diving excluded", "the sky is the limit it seems"],
    "rain": ["damage by rain", "does it cover rain and hail"],
    "ocean": ["is ocean freight included", "a flat with ocean view"],
    "silver": ["the silver plan is cheaper", "are silver coins taxed"],
    "gold": ["how is gold taxed", "the gold card has a fee"],
    "dream": ["my dream is a small flat", "it was like a bad dream"],
    "melody": ["the hold melody is awful", "a melody can be protected"],
    "patience": ["thanks for your patience", "i am losing patience"],
    "justice": ["is that justice", "the department of justice letter"],
    "page": ["which page is it on", "go to page 12"],
    "cook": ["can i cook in the room", "do they cook on site"],
    "young": ["are young drivers excluded", "too young for that plan"],
    "best": ["which plan is best", "what is the best way to file"],
    "price": ["the price went up", "does the price include tax"],
    "may": ["may i pay in parts", "it may take a week"],
    "april": ["the term ends in april", "since april nothing came"],
    "trust": ["i don't trust that number", "is a family trust taxed"],
    "freedom": ["freedom of contract", "it limits my freedom"],
    "miracle": ["that would be a miracle", "no miracle cure is covered"],
    "heaven": ["heaven knows why", "like heaven on earth"],
    "champion": ["a champion of small firms", "the champion gets a cup"],
    "sweet": ["are sweet drinks taxed", "short and sweet please"],
    "magic": ["it isn't magic", "is there a magic number"],
    "story": ["a two story house", "long story short they refused"],
}  # fmt: skip


def build(count: int, seed: int) -> list[Talk]:
    """The same arguments always give the same conversations."""
    r = random.Random(f"quiet-{seed}")  # noqa: S311 - made-up conversations, not a secret
    out = []
    for _ in range(count):
        first, last = r.choice(sorted(WORD)), r.choice(LAST)
        turns = [(t, True) for t in (r.choice(INTRO), r.choice(GREET), *r.sample(PERSON, 3))]
        for word in r.sample(WORD[first], r.choice((0, 1, 2))):
            turns.insert(r.randint(2, len(turns)), (word, False))
        messages, people, words = list[str](), list[tuple[int, int, int]](), list[tuple[int, int, int]]()
        for n, (turn, somebody) in enumerate(turns):
            text, marks = _said(turn, n, first, last) if somebody else (turn, [])
            messages.append(text)
            people += marks
            if not somebody:
                at = text.index(first)
                words.append((n, at, at + len(first)))
        out.append(Talk("people", tuple(messages), tuple(people), tuple(words)))
    return out
