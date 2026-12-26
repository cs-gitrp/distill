"""Found by a reviewer on 26 Dec 2026: runs that become episodes, and training data, though they shouldn't. Each test
says what should hold and fails today."""

from pathlib import Path

import pytest
from distill_envs.episodes import dataset_row, read
from distill_evals import datasets
from distill_evals.contamination import Guard, Registered
from distill_evals.teachers import Refused, Teachers, load
from test_episodes import whole

TERMS = load(Path(__file__).resolve().parents[3] / "config" / "teachers.json")
GUARD = Guard([Registered.of("exam", "made up", ["How many bridges does the frozen exam say were painted?"])])


@pytest.mark.parametrize(
    ("provider", "allowed", "other", "really"),
    [
        ("self-hosted", "openai/gpt-oss-20b", "anthropic/claude-sonnet-5", {}),
        ("self-hosted", "openai/gpt-oss-20b", "google/gemini-3.5-flash", {}),
        ("self-hosted", "openai/gpt-oss-20b", "a-fallback", {"a-fallback": "claude-sonnet-5"}),
        ("mistral", "mistral-small-2506", "open-mixtral-8x22b", {}),
    ],
)
@pytest.mark.xfail(strict=True, reason="two names joined by ' and ' are read as one, of which only the end counts")
def test_a_run_that_a_forbidden_model_helped_with_is_refused(provider, allowed, other, really):
    """`dataset_row` counts on the joined name being in no table. `plain` cuts it at the last slash, and a pattern such
    as `mistral-*` takes whatever follows."""
    rows = whole(model=allowed).rows
    rows[1]["model"] = other
    (e,) = read(rows).episodes
    assert len(e.models) == 2
    with pytest.raises(Refused):
        datasets.build([dataset_row(e)], GUARD, Teachers(TERMS, "acme", provider, really))
