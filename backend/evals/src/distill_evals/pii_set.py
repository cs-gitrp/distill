"""The seeded set for the scrubber: made-up people in English, Hinglish and Devanagari, with every detail labelled.

`dev` is for building recognisers. `test` uses other sentences and other names and is scored once. No real person is in
here: ids are random with valid check digits, names are combined at random.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from distill_learning.pii_rules import luhn, verhoeff


@dataclass(frozen=True, slots=True)
class Snippet:
    text: str
    labels: tuple[tuple[int, int, str], ...]
    language: str


FIRST = {
    "dev": "Asha Rohan Priya Imran Lakshmi Gurpreet Ananya Joseph Meera Vikram Zoya Harish Kavita Dev Nasreen".split(),
    "test": "Sunita Arjun Farhan Divya Manpreet Tenzin Radhika Thomas Ishaan Pooja Salma Ganesh Nikita Yash Shabnam".split(),
}
LAST = {
    "dev": "Kulkarni Sharma Khan Iyer Singh Das Fernandes Patel Reddy Gill Bose Nair".split(),
    "test": "Deshmukh Verma Ansari Menon Sandhu Mukherjee DSouza Joshi Rao Bhutia Pillai Chauhan".split(),
}
NAGARI = {
    "dev": ["आशा कुलकर्णी", "रोहन शर्मा", "प्रिया दास", "इमरान खान", "मीरा पटेल", "विक्रम सिंह", "लक्ष्मी अय्यर"],
    "test": ["सुनीता देशमुख", "अर्जुन वर्मा", "फरहान अंसारी", "दिव्या मेनन", "राधिका जोशी", "गणेश राव", "पूजा चौहान"],
}
SENTENCES = {
    "dev": {
        "en": [
            "Hi, this is {name}. My number is {phone} and my email is {email}.",
            "Please update my Aadhaar {aadhaar} in the file.",
            "PAN {pan} belongs to {name}, not to me.",
            "Pay the rent to {upi} before the 5th.",
            "The card {card} was charged twice on order 482913.",
            "Transfer it to the account with IFSC {ifsc}, in the name of {name}.",
            "Our GSTIN is {gstin}; send the invoice to {email}.",
            "{name} drives {vehicle} to work.",
            "What does clause 14.2 of the 2024 agreement say about a 3 month notice?",
            "Invoice 100045678912 for Rs 1,25,000 is due on 12/03/2026.",
        ],
        "hinglish": [
            "Mera naam {name} hai, call karo {phone} pe.",
            "Bhai {upi} pe 500 bhej do, {name} ke naam se.",
            "Aadhaar number {aadhaar} hai, check kar lo.",
            "{name} ka PAN {pan} hai kya?",
            "card no {card} block karwa do please",
            "Mail bhejo {email} par, main dekh lungi.",
            "Section 80C mein 1.5 lakh tak ki chhoot milti hai kya?",
        ],
        "hi": [
            "मेरा नाम {name} है और मेरा फ़ोन नंबर {phone} है।",
            "आधार संख्या {aadhaar} है, कृपया जाँच करें।",
            "{name} का पैन {pan} है।",
            "पैसे {upi} पर भेज दीजिए।",
            "2025 की रिपोर्ट में कुल 45,000 मामले दर्ज हैं।",
        ],
    },
    "test": {
        "en": [
            "{name} called from {phone} about the refund.",
            "You can reach me at {email} or on {phone}, thanks, {name}",
            "KYC details: Aadhaar no. {aadhaar}, PAN {pan}.",
            "Why was {card} declined at the shop?",
            "The tenant, {name}, signed on 4 March 2025 and paid through {upi}.",
            "Beneficiary: {name}, bank code {ifsc}.",
            "Is {gstin} a valid registration for a shop in Pune?",
            "The FIR says vehicle {vehicle} was parked outside; the owner is {name}.",
            "Summarise the letter that {name} sent to the housing society.",
            "Order 7834512 shipped in 3 boxes of 24, total 1,299.00.",
            "Compare table 3 with the figures for 2019-2023.",
        ],
        "hinglish": [
            "Sir main {name} bol raha hoon, mera number {phone} hai",
            "{name} ne {upi} pe paise maange the, sahi hai kya?",
            "yeh {aadhaar} kiska aadhaar hai",
            "mujhe {email} se mail aaya, asli hai?",
            "PAN card {pan} kho gaya, ab kya karu",
            "{card} is card se payment nahi ho raha",
            "Kya {name} ka naam page 12 pe likha hai?",
            "GST 18 percent lagega ya 12, 40000 ke bill pe?",
        ],
        "hi": [
            "{name} ने {phone} से फ़ोन किया था।",
            "क्या {aadhaar} सही आधार नंबर है?",
            "यह पत्र {name} ने लिखा है, इसका सार बताइए।",
            "मेरा पैन {pan} खो गया है।",
            "भुगतान {upi} पर करें, धन्यवाद, {name}",
            "अनुच्छेद 21 में क्या लिखा है?",
        ],
    },
}
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KINDS = {"name": "PERSON"}


def _pick(r: random.Random, alphabet: str, n: int) -> str:
    return "".join(r.choice(alphabet) for _ in range(n))


def _digits(r: random.Random, n: int) -> str:
    return _pick(r, "0123456789", n)


def _value(kind: str, split: str, language: str, r: random.Random) -> str:
    first, last = r.choice(FIRST[split]), r.choice(LAST[split])
    if kind == "name":
        if language == "hi":
            return r.choice(NAGARI[split])
        shapes = [f"{first} {last}", first, f"{first} {last}", f"{first[0]}. {last}"]
        name = r.choice(shapes)
        return name.lower() if language == "hinglish" and r.random() < 0.4 else name
    if kind == "phone":
        d = r.choice("6789") + _digits(r, 9)
        text = r.choice(
            [d, f"{d[:5]} {d[5:]}", f"+91 {d[:5]} {d[5:]}", f"+91{d}", f"0{d}", f"{d[:3]}-{d[3:6]}-{d[6:]}"]
        )
    elif kind == "aadhaar":
        d = r.choice("23456789") + _digits(r, 10)
        d += next(c for c in "0123456789" if verhoeff(d + c) == 0)
        text = r.choice([d, f"{d[:4]} {d[4:8]} {d[8:]}", f"{d[:4]}-{d[4:8]}-{d[8:]}"])
    elif kind == "card":
        d = r.choice("456") + _digits(r, 14)
        d += next(c for c in "0123456789" if luhn(d + c) == 0)
        text = r.choice(
            [d, " ".join(d[i : i + 4] for i in range(0, 16, 4)), "-".join(d[i : i + 4] for i in range(0, 16, 4))]
        )
    elif kind == "pan":
        p = _pick(r, LETTERS, 3) + "P" + last[0] + _digits(r, 4) + r.choice(LETTERS)
        return p.lower() if r.random() < 0.2 else p
    elif kind == "upi":
        handle = r.choice(
            [f"{first.lower()}.{last.lower()}", f"{first.lower()}{r.randint(1, 99)}", r.choice("6789") + _digits(r, 9)]
        )
        return f"{handle}@{r.choice(['ybl', 'okaxis', 'oksbi', 'paytm', 'okhdfcbank', 'upi', 'ibl'])}"
    elif kind == "email":
        host = r.choice(["example.com", "example.org", "mail.example.in"])
        return f"{first.lower()}{r.choice(['.', '_', ''])}{last.lower()}{r.choice(['', str(r.randint(1, 99))])}@{host}"
    elif kind == "ifsc":
        return r.choice(["HDFC", "SBIN", "ICIC", "UTIB"]) + "0" + _digits(r, 6)
    elif kind == "gstin":
        return f"{r.randint(10, 37)}{_pick(r, LETTERS, 3)}P{r.choice(LETTERS)}{_digits(r, 4)}{r.choice(LETTERS)}1Z{r.choice(LETTERS)}"
    else:
        s = r.choice(["MH", "KA", "DL", "TN"])
        sep = r.choice(["", " ", "-"])
        return sep.join([s, f"{r.randint(1, 50):02d}", _pick(r, LETTERS, 2), _digits(r, 4)])
    if language == "hi" and r.random() < 0.5:
        text = "".join(chr(ord("०") + int(c)) if c.isdigit() else c for c in text)
    return text


def build(split: str, n: int, seed: int) -> list[Snippet]:
    r = random.Random(seed)
    out = []
    for i in range(n):
        language = ("en", "en", "hinglish", "hi")[i % 4]
        sentence = r.choice(SENTENCES[split][language])
        text, labels = "", []
        for part in re.split(r"(\{\w+\})", sentence):
            if part.startswith("{"):
                value = _value(part[1:-1], split, language, r)
                kind = KINDS.get(part[1:-1], part[1:-1].upper())
                labels.append((len(text), len(text) + len(value), kind))
                part = value
            text += part
        out.append(Snippet(text, tuple(labels), language))
    return out
