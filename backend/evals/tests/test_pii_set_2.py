import re
from collections import Counter

from distill_evals import pii_set
from distill_evals.pii_set_2 import (
    APART,
    DETAILS,
    FIRST_KINDS,
    KINDS,
    NAMED_EARLY,
    PEOPLE,
    PLAIN,
    aadhaar_ok,
    build,
    card_ok,
    gstin_ok,
    iban_ok,
)

SNIPPETS = build(1000, 7)  # not the seed that is scored: nobody needs to see that one before its day
DIGITS = "0123456789"
SHAPES = {
    "PERSON": r"[^\W\d]['. \w\u0900-\u0963]*(?<![ .'])",
    "EMAIL": r"[\w.+-]+@([\w-]+\.)?example\.(com|org|net)",
    "PHONE": r"[(+\d०-९][\d०-९ ()+.-]{8,}[\d०-९]",
    "PHONE_ABROAD": r"[(+\d][\d ()+.-]{8,}\d",
    "AADHAAR": r"([\d०-९]{4}[ -]?){2}[\d०-९]{4}",
    "PAN": r"(?i)[a-z]{3}p[a-z] ?\d{4} ?[a-z]",
    "PASSPORT": r"[A-Z] ?\d{7,8}|\d{9}",
    "VOTER_ID": r"[A-Z]{3} ?\d{7}",
    "LICENCE": r"[A-Z]{2}-?\d{2}[ -]?\d{11}",
    "ACCOUNT": r"[\d०-९][\d०-९ ]{9,18}[\d०-९]",
    "IFSC": r"(?i)[a-z]{4}0[a-z0-9]{6}",
    "UPI": r"[a-z0-9.-]+@[a-z]+",
    "GSTIN": r"\d{2}[A-Z]{5}\d{4}[A-Z]1Z[A-Z0-9]",
    "IBAN": r"[A-Z]{2}\d{2}[A-Z0-9 ]{18,}",
    "SSN": r"\d{3}[- ]?\d{2}[- ]?\d{4}",
    "CARD": r"\d[\d -]{13,17}\d",
    "VEHICLE": r"(?i)([a-z]{2}[ -]?\d{1,2}c?[ -]?[a-z]{1,2}[ -]?\d{4})|(\d{2}[ -]?bh[ -]?\d{4}[ -]?[a-z]{2})",
    "SECRET": r"\S{4,}|\d{3} \d{3}",
    "ADDRESS": r"(?s)\w.{10,}\w",
}


def details(kind):
    return [s.text[a:b] for s in SNIPPETS for a, b, k in s.labels if k == kind]


def compact(text):
    return re.sub(r"[^A-Z0-9]", "", text.translate(str.maketrans("०१२३४५६७८९", DIGITS)))


def words(text):
    return re.findall(r"[^\W\d_](?:[^\W\d_]|[\u0900-\u0963'])*", text.lower())


def test_every_label_covers_a_whole_detail_of_its_kind_and_nothing_more():
    for s in SNIPPETS:
        at = 0
        for a, b, kind in s.labels:
            detail = s.text[a:b]
            assert at <= a < b <= len(s.text)
            assert detail == detail.strip() and re.fullmatch(SHAPES[kind], detail), (kind, detail)
            at = b


def test_a_label_never_starts_or_stops_inside_a_word():
    for s in SNIPPETS:
        for a, b, _ in s.labels:
            assert not (s.text[a - 1 : a].isalnum() and s.text[a].isalnum())
            assert not (s.text[b : b + 1].isalnum() and s.text[b - 1].isalnum())


def test_the_check_digit_rules_accept_published_examples_and_refuse_a_wrong_digit():
    published = {aadhaar_ok: "2363", card_ok: "4111111111111111"}
    published |= {iban_ok: "GB82WEST12345698765432", gstin_ok: "27AAPFU0939F1ZV"}
    for ok, number in published.items():
        assert ok(number)
        assert not any(ok(number[:-1] + c) for c in DIGITS if c != number[-1])


def test_every_id_that_has_check_digits_carries_valid_ones():
    for kind, ok in (("AADHAAR", aadhaar_ok), ("CARD", card_ok), ("IBAN", iban_ok), ("GSTIN", gstin_ok)):
        assert all(ok(compact(d)) for d in details(kind)), kind


def test_no_name_is_shared_with_the_first_set_in_either_script():
    first = {n.lower() for part in (*pii_set.FIRST.values(), *pii_set.LAST.values()) for n in part}
    first |= {word for part in pii_set.NAGARI.values() for name in part for word in name.split()}
    mine = {w.lower() for _, *groups in PEOPLE for group in groups for pair in group for n in pair for w in n.split()}
    assert not first & mine
    for s in SNIPPETS:
        assert not first & set(words(s.text)), s.text


def test_no_sentence_shares_a_run_of_five_words_with_the_first_set():
    def runs(sentences):
        split = [words(re.sub(r"\{\w+\}", " slot ", sentence)) for sentence in sentences]
        return {tuple(w[i : i + 5]) for w in split for i in range(max(1, len(w) - 4))}

    first = [s for part in pii_set.SENTENCES.values() for sentences in part.values() for s in sentences]
    assert not runs(first) & runs(s for part in (DETAILS, PLAIN) for sentences in part.values() for s in sentences)


def test_the_same_seed_gives_the_same_set_and_another_seed_does_not():
    assert build(200, 7) == SNIPPETS[:200]
    assert build(200, 8) != SNIPPETS[:200]


def test_the_languages_come_in_the_same_shares_as_the_first_set():
    first = Counter(s.language for s in pii_set.build("dev", 1000, 7))
    assert Counter(s.language for s in SNIPPETS) == first


def test_about_one_snippet_in_four_holds_no_detail():
    assert 0.2 < sum(not s.labels for s in SNIPPETS) / len(SNIPPETS) < 0.3


def test_there_are_enough_sentences_and_about_a_third_run_to_two_four_sentences():
    for language, least in (("en", 60), ("hinglish", 35), ("hi", 30)):
        sentences = [*DETAILS[language], *PLAIN[language]]
        assert len(DETAILS[language]) >= least
        assert len(set(sentences)) == len(sentences)
        ends = [
            len(re.findall(r"[.!?।](?=\s|$)", re.sub(r"\b(Dr|Mr|Adv|Smt|Prof|No|no)\.|डॉ\.", "", s))) for s in sentences
        ]
        assert max(ends) <= 4
        assert 0.25 < sum(e > 1 for e in ends) / len(ends) < 0.4, language


def test_every_kind_turns_up_often_enough_to_be_worth_a_line():
    counts = Counter(kind for s in SNIPPETS for _, _, kind in s.labels)
    assert set(counts) == set(KINDS.values()) == set(SHAPES)
    assert min(counts.values()) >= 20, counts
    assert sum(counts[kind] for kind in ("AADHAAR", "PAN", "CARD")) >= 180  # so that one miss alone cannot fail 99%
    assert set(counts) > APART


def test_the_95_percent_bar_is_read_on_the_kinds_of_the_first_set_with_no_fewer_names():
    first = Counter(kind for s in pii_set.build("test", 1000, 7) for _, _, kind in s.labels)
    mine = Counter(kind for s in SNIPPETS for _, _, kind in s.labels if kind in FIRST_KINDS)
    assert set(first) == FIRST_KINDS == set(mine)
    assert mine["PERSON"] / mine.total() >= first["PERSON"] / first.total()


def test_the_spelling_that_was_given_away_is_in_the_set_and_can_be_counted():
    assert any(NAMED_EARLY.fullmatch(d) for d in details("PAN"))


def test_no_text_comes_twice():
    assert len({s.text for s in SNIPPETS}) == len(SNIPPETS)


def test_a_detail_is_labelled_everywhere_it_appears():
    for s in SNIPPETS:
        labelled = {i for a, b, _ in s.labels for i in range(a, b)}
        for a, b, _ in s.labels:
            for m in re.finditer(rf"(?<!\w){re.escape(s.text[a:b])}(?!\w)", s.text):
                assert set(range(*m.span())) <= labelled, s.text


def test_a_snippet_without_labels_holds_nothing_that_could_pass_for_an_id():
    names = {w.lower() for _, *groups in PEOPLE for group in groups for pair in group for n in pair for w in n.split()}
    for s in SNIPPETS:
        if not s.labels:
            assert "@" not in s.text and not names & set(words(s.text)), s.text
            for run in re.findall(r"\d[\d -]{8,}\d", s.text):
                number = compact(run)
                assert number[0] == "1" or len(number) < 10 or re.match(r"20\d\d-", run), s.text


def test_phones_use_the_ranges_kept_free_where_a_country_has_them():
    for number in map(compact, details("PHONE_ABROAD")):
        if re.fullmatch(r"1?(212|415|646|312|416|713)\d{7}", number):
            assert number[-7:-2] == "55501"
        if number.startswith("44"):
            assert re.fullmatch(r"44(7700900\d{3}|0?2079460\d{3})", number)


def test_indian_phones_and_number_plates_look_like_ones_people_write():
    for number in details("PHONE"):
        number = number.translate(str.maketrans("०१२३४५६७८९", DIGITS))
        assert not re.match(r"\+91\d+[ .-]|0\d\d[ .-]\d\d[ .-]", number), number
    for plate in details("VEHICLE"):
        assert not set("IO") & set(plate.upper()[2:]), plate  # past the state code, as Odisha's is OD
