import time

import pytest

from greek_pii_redactor.redact import redact, restore
from greek_pii_redactor.rules import Span, find_ids, whole_words


@pytest.mark.parametrize(
    "text, kind",
    [
        ("123456783", "AFM"),
        ("123 456 783", "AFM"),
        ("15038512347", "AMKA"),
        ("15038 512347", "AMKA"),
        ("29020005673", "AMKA"),
        ("GR16 0110 1250 0000 0001 2300 695", "IBAN"),
        ("GR1601101250000000012300695", "IBAN"),
        ("gr16-0110-1250-0000-0001-2300-695", "IBAN"),
        ("6912345678", "PHONE"),
        ("2101234567", "PHONE"),
        ("+30 691 234 5678", "PHONE"),
        ("0030-210-123-4567", "PHONE"),
        ("210 12 34 567", "PHONE"),
        ("(2310) 123456", "PHONE"),
        ("(22410) 12345", "PHONE"),
        ("(+30) 694.123.4567", "PHONE"),
        ("2310.688.111", "PHONE"),
        ("6 9 3 4 5 8 3 0 5 9", "PHONE"),
        ("maria.papa+work@example.gr", "EMAIL"),
        ("info[at]eg.gov.gr", "EMAIL"),
        ("info (AT) eg.gov.gr", "EMAIL"),
    ],
)
def test_finds_valid_id(text: str, kind: str) -> None:
    sentence = f"Στείλτε στο {text} σήμερα."
    start = sentence.index(text)
    assert find_ids(sentence) == [Span(start, start + len(text), kind)]


@pytest.mark.parametrize(
    "text",
    [
        "123456784",  # AFM check digit off by one
        "15038512346",  # AMKA Luhn digit wrong
        "31139912341",  # AMKA with an invalid month
        "GR16 0110 1250 0000 0001 2300 696",  # IBAN mod-97 fails
        "GR27 1013 8032 3411 1455 9335 347",  # bad IBAN whose first groups look like a phone
    ],
)
def test_rejects_failed_validation(text: str) -> None:
    assert find_ids(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "1234567830",  # valid AFM plus one digit
        "0123456783",
        "150385123470",
        "5 123 456 783",
        "123 456 783 5",
        "12-01-2024 118",  # date and number whose 11 digits pass the AMKA check
        "69123456789",  # mobile plus one digit
        "306912345678",  # no + before the country code
        "3.123456783",  # part of a number with a decimal mark
        "0,15038512347",
        "37.2101234567",
        "ποσό 123456783,50 €",
        "2101234567.5",
    ],
)
def test_ignores_digits_inside_longer_run(text: str) -> None:
    assert find_ids(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "2.345.678.901 €",
        "Physica A 388 (2009) 764-774",
        "Σύνολο (252) 7247385",
        "(2101) 234567",
        "(25000) 12345",
        "(22500) 12345",  # 2250 is not an area code
        "2420403001",  # nor is 2420
        "242.040.3001",
        "1 2 3 4 5 6 7 8 9 10",
        "6-9 10-12 13-15",  # age ranges
        "2310.688111",
    ],
)
def test_ignores_amounts_and_references_shaped_like_phones(text: str) -> None:
    assert find_ids(text) == []


def test_several_ids_in_one_sentence() -> None:
    text = (
        "Ο Γιώργος, ΑΦΜ 123456783, ΑΜΚΑ 15038512347, τηλ. 6912345678, "
        "email giorgos@example.gr, IBAN GR16 0110 1250 0000 0001 2300 695."
    )
    found = [(text[s.start : s.end], s.kind) for s in find_ids(text)]
    assert found == [
        ("123456783", "AFM"),
        ("15038512347", "AMKA"),
        ("6912345678", "PHONE"),
        ("giorgos@example.gr", "EMAIL"),
        ("GR16 0110 1250 0000 0001 2300 695", "IBAN"),
    ]


@pytest.mark.parametrize(
    "text, spans",
    [
        ("123456783 15038512347", [Span(0, 9, "AFM"), Span(10, 21, "AMKA")]),
        ("2101234567, 6912345678", [Span(0, 10, "PHONE"), Span(12, 22, "PHONE")]),
        ("2420 210 123 4567", [Span(5, 17, "PHONE")]),
    ],
)
def test_finds_ids_separated_by_one_space(text: str, spans: list[Span]) -> None:
    assert find_ids(text) == spans


def test_one_placeholder_for_an_iban_in_either_case() -> None:
    text = "IBAN gr16 0110 1250 0000 0001 2300 695 ή GR16-0110-1250-0000-0001-2300-695."
    redacted, placeholders = redact(text)
    assert redacted == "IBAN [IBAN_1] ή [IBAN_1]."
    assert restore("Το [IBAN_1].", placeholders) == "Το gr16 0110 1250 0000 0001 2300 695."


def test_long_run_without_an_email_is_fast() -> None:
    # Trying each start in the run against the rest of it takes seconds here; linear matching
    # takes milliseconds.
    started = time.perf_counter()
    assert find_ids("a" * 50_000) == []
    assert time.perf_counter() - started < 1


def test_finds_email_starting_where_the_one_before_ends() -> None:
    assert find_ids("a@b.gr-mary@c.gr") == [Span(0, 6, "EMAIL"), Span(6, 16, "EMAIL")]


def test_overlapping_matches_keep_highest_priority() -> None:
    assert find_ids("123456783@example.gr") == [Span(0, 20, "EMAIL")]
    assert find_ids("2101234567") == [Span(0, 10, "PHONE")]


@pytest.mark.parametrize("digits", ["０１２３４５６７８９", "٠١٢٣٤٥٦٧٨٩"])
def test_finds_ids_written_in_other_digits(digits: str) -> None:
    to_script = str.maketrans("0123456789", digits)
    ascii_ids = ("123456783", "15038512347", "GR16 0110 1250 0000 0001 2300 695", "6912345678")
    afm, amka, iban, phone = (number.translate(to_script) for number in ascii_ids)
    text = f"ΑΦΜ {afm}, ΑΜΚΑ {amka}, IBAN {iban}, τηλ. {phone}."
    found = [(text[s.start : s.end], s.kind) for s in find_ids(text)]
    assert found == [(afm, "AFM"), (amka, "AMKA"), (iban, "IBAN"), (phone, "PHONE")]
    redacted, placeholders = redact(text)
    assert restore(redacted, placeholders) == text


def test_finds_iban_with_fullwidth_letters() -> None:
    text = "IBAN ＧＲ16 0110 1250 0000 0001 2300 695."
    assert find_ids(text) == [Span(5, 38, "IBAN")]


@pytest.mark.parametrize(
    "text, tagged, words",
    [
        ("Του Γιώργη.", ["ώργ"], ["Γιώργη"]),
        ("Η Βεργινίτσα ήρθε.", ["Βερ", "ινίτσα"], ["Βεργινίτσα"]),
        ("Ο Νίκος Παππάς ήρθε.", ["Νίκος Παππάς"], ["Νίκος Παππάς"]),
        ("Χρήστης Νίκος2.", ["Νίκ"], ["Νίκος"]),
    ],
)
def test_widens_names_to_whole_words(text: str, tagged: list[str], words: list[str]) -> None:
    spans = [Span(text.index(part), text.index(part) + len(part), "PERSON") for part in tagged]
    assert [text[s.start : s.end] for s in whole_words(text, spans)] == words
