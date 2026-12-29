"""The shop's articles, and a small search by keywords."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

FEW = set("the and for you can how what when does is it my do to a i of in".split())


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    text: str


ARTICLES = [Article(**a) for a in json.loads((Path(__file__).parent / "articles.json").read_text(encoding="utf-8"))]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - FEW


def search(question: str, most: int = 3) -> list[Article]:
    """The articles that share the most words with the question. Always at least one."""
    asked = words(question)
    scored = [(len(asked & words(f"{a.title} {a.text}")), a) for a in ARTICLES]
    best = sorted(scored, key=lambda s: (-s[0], s[1].id))[:most]
    return [a for score, a in best if score] or [best[0][1]]
