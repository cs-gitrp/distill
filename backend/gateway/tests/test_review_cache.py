"""Found by a reviewer on 26 Dec 2026: ways in which the answer cache breaks what it promises. Each test says what
should hold and fails today."""

import pytest
from distill_gateway.wording import plain
from test_cached_calls import HEADERS, World, world  # noqa: F401 (a fixture)


@pytest.mark.xfail(strict=True, reason="unquote() makes U+FFFD of every byte that isn't UTF-8, so two names become one")
def test_two_people_whose_names_are_encoded_the_old_way_stay_two(world):  # noqa: F811
    """`escape("Müller")` in JavaScript, or a server that encodes in Latin-1, sends M%FCller. Möller is M%F6ller."""
    with world() as w:
        assert w.ask({"X-Distill-User": "M%FCller"}) == ("original", "Answer 1, ₹5")
        assert w.ask({"X-Distill-User": "M%F6ller"}) == ("original", "Answer 2, ₹5")


@pytest.mark.xfail(strict=True, reason="/v1/forget decodes the id as if it came in a header")
def test_a_file_with_a_percent_code_in_its_name_can_be_deleted(world):  # noqa: F811
    """A download is often called report%20final.pdf. In the header the app encodes that name, as the TRD says. In the
    JSON of a deletion there is nothing to encode, so it sends the name as it is."""
    with world() as w:
        source = {"X-Distill-Sources": "report%2520final.pdf"}
        assert w.ask(source)[0] == "original" and w.ask(source)[0] == "cache"
        assert w.forget("source", "report%20final.pdf").status_code == 200
        assert w.ask(source)[0] == "original"


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("How many zeros are in 100!", "How many zeros are in 100?"),  # 24 and 2
        ("How long is a 10-K?", "How long is a 10K?"),  # a yearly report, and a run
        ("How do I spend my money?", "How to spend my money?"),
        ("How can I be so tired?", "How to be so tired?"),
        ("What's my landlord paid?", "What is my landlord paid?"),  # has, and is
        ("In 2023, what was the forecast for sales?", "What was the forecast for sales in 2023?"),
    ],
)
@pytest.mark.xfail(strict=True, reason="the plain form drops what tells these two apart")
def test_two_questions_with_other_answers_have_other_plain_forms(one, other):
    assert plain(one) != plain(other)


BODY = '{"model": "big", %s"messages": [{"role": "user", "content": "\U0001f600"}]}'


@pytest.mark.parametrize(
    "body",
    [
        (BODY % "").encode("utf-16"),
        (BODY % "").encode().replace("\U0001f600".encode(), b"\xed\xa0\xbd\xed\xb8\x80"),  # not UTF-8
        (BODY % '"stream": 0, ').encode(),
    ],
    ids=["utf-16", "halves", "stream-0"],
)
@pytest.mark.xfail(strict=True, reason="json.loads() reads more than a provider does, and any falsy `stream` passes")
def test_a_request_the_provider_would_refuse_shares_no_answer(world, body):  # noqa: F811
    with world() as w:
        assert w.http.post("/v1/chat/completions", content=(BODY % "").encode(), headers=HEADERS).status_code == 200
        r = w.http.post("/v1/chat/completions", content=body, headers=HEADERS)
        assert r.headers["X-Distill-Route"] == "original"
