import json

import pytest
from score_miner import nmi, score

RULES = {
    "plan": "You prepare searches over one document to answer the question of a person who can read it",
    "check": "Say for every claim below whether the passages with these numbers really support it or not",
}


def row(n, task, text=None):
    prompt = f"{text or RULES[task]}\n{['blue', 'green', 'red', 'white', 'black'][n % 5]} thing"
    request = {"messages": [{"role": "user", "content": prompt}]}
    ids = {"request_id": f"{task}{n}", "run_id": f"r{n}", "user_code": f"p{n}"}
    return ids | {"task": task, "request": json.dumps(request)}


def test_jobs_with_wording_of_their_own_are_told_apart():
    out = score([row(n, t) for t in RULES for n in range(5)])
    assert (out["purity"], out["nmi"], out["in_no_slice"], len(out["slices"])) == (1.0, 1.0, 0, 2)
    assert out["for_comparison"]["everything in one slice"] == {"purity": 0.5, "nmi": 0.0}


def test_two_jobs_with_the_same_wording_are_one_slice_and_that_is_seen():
    out = score([row(n, t, RULES["plan"]) for t in RULES for n in range(5)])
    assert (out["purity"], len(out["slices"])) == (0.5, 1)


def test_a_call_in_no_slice_counts_against_it():
    out = score([row(n, "plan") for n in range(5)] + [row(9, "check")])
    assert out["in_no_slice"] == 1
    assert out["purity"] == round(5 / 6, 4)


@pytest.mark.parametrize(
    ("a", "b", "is_"), [("aabb", "xxyy", 1.0), ("aabb", "xyxy", 0.0), ("aaaa", "xxxx", 1.0), ("abcd", "xxyy", 2 / 3)]
)
def test_mutual_information(a, b, is_):
    assert nmi(a, b) == pytest.approx(is_)
