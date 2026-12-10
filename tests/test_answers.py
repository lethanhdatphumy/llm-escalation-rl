"""Stage 1 tests: answer extraction and matching."""
import pytest

from collect.answers import (LETTER, NUMERIC, extract_answer, extract_letter, extract_numeric,
                             is_correct, normalize_gold, normalize_number)


@pytest.mark.parametrize("raw, expected", [
    ("18.0", "18"), ("$1,200.50", "1200.5"), ("-$ 0.00", "0"), ("72.", "72"), ("abc", None),
])
def test_normalize_number(raw, expected):
    assert normalize_number(raw) == expected


@pytest.mark.parametrize("response, expected", [
    ("Add them up.\nFinal answer: 18", "18"),
    ("Final answer: $1,200.50", "1200.5"),
    ("Final answer: 5\nWait, redo it.\nFinal answer: 7", "7"),   # the last marker wins
    ("FINAL ANSWER - 9", "9"),                                   # case-insensitive
    ("Final answer: -4", "-4"),
    ("There are 12 apples and 30 pears.", "30"),                 # no marker: last number
    ("no digits at all", None),
])
def test_extract_numeric(response, expected):
    assert extract_numeric(response) == expected


@pytest.mark.parametrize("response, expected", [
    ("Final answer: B", "B"),
    ("Final answer: (C)", "C"),
    ("I think the answer is D.", "D"),
    ("some reasoning\nA", "A"),                                  # lone letter on the last line
    ("no idea", None),
])
def test_extract_letter(response, expected):
    assert extract_letter(response) == expected


def test_extract_answer_dispatches_on_kind_and_rejects_unknown_kinds():
    assert extract_answer("Final answer: 4", NUMERIC) == "4"
    assert extract_answer("Final answer: B", LETTER) == "B"
    with pytest.raises(ValueError):
        extract_answer("x", "essay")


def test_normalize_gold():
    assert normalize_gold("$1,200.50", NUMERIC) == "1200.5"
    assert normalize_gold(" b ", LETTER) == "B"
    with pytest.raises(ValueError):
        normalize_gold("not a number", NUMERIC)


def test_is_correct():
    assert is_correct("18", "18.0", NUMERIC)
    assert is_correct("1200.5", "$1,200.50", NUMERIC)
    assert is_correct("B", "b", LETTER)
    assert not is_correct("17", "18", NUMERIC)
    assert not is_correct(None, "18", NUMERIC)  # a missing answer is wrong
