import json

import pytest
from distill_core.replies import check_reads, fits, read_object


@pytest.mark.parametrize(
    "text",
    [
        '{"question": "What is due?"}',
        'Sure!\n```json\n{"question": "What is due?"}\n```',
        '{"question": "What is due?"}}',  # gpt-oss does this at times
        '{"question": "What is due?"} I hope {this} helps',
    ],
)
def test_what_surrounds_the_object_does_not_matter(text):
    assert read_object(text) == {"question": "What is due?"}


@pytest.mark.parametrize("text", ["", "What is due?", "[1, 2]", '{"question": "What', "{question: 1}", "{" * 5_000])
def test_no_object_is_none(text):
    assert read_object(text) is None


READS = {"question": {"text": [3, 400]}, "asks_for_opinion": "yes_or_no"}


def test_a_reply_fits_when_the_app_finds_all_it_needs():
    assert fits('```json\n{"question": "who pays?", "asks_for_opinion": false, "more": 1}\n```', READS)
    for bad in (
        "",
        "[]",
        "{}",
        '{"question": "who pays?"}',
        '{"question": "who pays?", "asks_for_opinion": "no"}',
        '{"question": "  a ", "asks_for_opinion": true}',
        '{"question": 3, "asks_for_opinion": true}',
        json.dumps({"question": "x" * 401, "asks_for_opinion": True}),
    ):
        assert not fits(bad, READS), bad


@pytest.mark.parametrize("bad", [None, {}, [], {"q": "text"}, {"q": {"text": [3]}}, {"q": {"text": [5, 3]}}, {"q": {}}])
def test_a_mistake_in_what_is_read_is_refused(bad):
    assert check_reads(READS) == READS
    with pytest.raises(ValueError):
        check_reads(bad)
