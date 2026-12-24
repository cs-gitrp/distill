import time

import pytest
from distill_learning.pii_rules import Span, find, luhn, verhoeff, without_overlaps


def kinds(text):
    return [(s.kind, text[s.start : s.end]) for s in find(text)]


def test_check_digits():
    assert verhoeff("2363") == 0 and verhoeff("2364") != 0  # the scheme's published example
    assert luhn("4111111111111111") == 0 and luhn("4111111111111112") != 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tel.9876543210, or (+91) 98765 43210.", ["PHONE", "PHONE"]),
        ("९८७६५४३२१० पर कॉल करें", ["PHONE"]),
        ("write to a.b+c@mail.example.co.in!", ["EMAIL"]),
        ("9876543210@ybl", ["UPI"]),
        ("GSTIN 27ABCPD1234E1Z5 and its PAN ABCPD1234E", ["GSTIN", "PAN"]),
        ("4111 1111 1111 1111", ["CARD"]),
        ("my passport number is K1234567", ["PASSPORT"]),
        ("mh12ab1234 is parked", ["VEHICLE"]),
        ("password: hunter2 and key sk-abcdefghijklmnopqrstuv", ["SECRET", "SECRET"]),
        ("mera otp hai 482913", ["SECRET"]),
    ],
)
def test_found(text, expected):
    assert [k for k, _ in kinds(text)] == expected


@pytest.mark.parametrize(
    "text",
    [
        "Order 482913, invoice 100045678912, Rs 1,25,000 on 12/03/2026",
        "Section 80C of the 1961 Act, clause 14.2.3, pages 100-250",
        "2000 1234 5678",  # Aadhaar-shaped, wrong check digit
        "4111 1111 1111 1112",  # card-shaped, wrong check digit
        "It scored 0.9876543210 on the test",
        "The pin was round and the secret garden bloomed",
        "ID 12345678901234567890123",
        "contact me @ybl on the forum",
    ],
)
def test_ordinary_text_is_left_alone(text):
    assert kinds(text) == []


def test_overlaps_are_trimmed_so_nothing_found_is_left_showing():
    assert without_overlaps([Span(5, 10, "A"), Span(0, 7, "B"), Span(8, 14, "C"), Span(6, 9, "D")]) == [
        Span(0, 5, "B"),
        Span(5, 10, "A"),
        Span(10, 14, "C"),
    ]


@pytest.mark.parametrize("piece", ["9 ", "a.", "1-", "sk-", "a@a.", "password is ", "AB12"])
def test_hostile_text_does_not_stall_it(piece):
    started = time.perf_counter()
    find(piece * (40_000 // len(piece)))
    assert time.perf_counter() - started < 2
