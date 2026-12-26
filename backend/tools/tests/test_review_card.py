"""Found by a reviewer on 26 Dec 2026: a card that doesn't say who taught. The test says what should hold and fails
today."""

import importlib.util
from pathlib import Path

import pytest
from distill_evals.card import NotReady

spec = importlib.util.spec_from_file_location("cards_made", Path(__file__).with_name("test_make_card.py"))
cards = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cards)
folders, card = cards.folders, cards.card  # fixtures

FORBIDDEN = {"model": "claude-sonnet-5", "provider": "anthropic", "policy": "no", "calls": 1800}


@pytest.mark.parametrize("taught", [{}, {"teachers": []}, {"teachers": [FORBIDDEN]}], ids=["unsaid", "nobody", "no"])
@pytest.mark.xfail(strict=True, reason="`belongs` never looks at `teachers`, and the card only names a signed one")
def test_no_card_without_a_teacher_that_was_allowed(card, taught):
    with pytest.raises(NotReady):
        card(**{"dataset.json": taught})
