"""Answer extraction and exact-match checking.

extract_answer() returns a normalized string (or None if nothing is found).
The same normalized string is later used for the consistency signal u_t,
so "18", "18.0" and "$18" must all collapse to the same string.
"""
from __future__ import annotations  # make type hints work, like None | str, without needing to import from typing

import re  # regular expressions
from decimal import Decimal, InvalidOperation

NUMERIC = "numeric"  # GSM8K
LETTER = "letter"  # ARC / MMLU

# The prompt asks the model to end with "Final answer: ..."; this finds that marker.
_MARKER = re.compile(r"final answer\s*[:\-]?", re.IGNORECASE)
_NUMBER = re.compile(r"-?\$?\s*\d[\d,]*(?:\.\d+)?|-?\.\d+")
_LETTER = re.compile(r"(?<![A-Za-z])\(?([A-E])\)?(?![A-Za-z])")
_ANSWER_IS = re.compile(r"answer\s*(?:is|=|:)\s*\(?([A-E])\b", re.IGNORECASE)


def normalize_number(text: str) -> str | None:
    """
    Remove commas, dollar signs, spaces, trailing periods; return normalized string or None if invalid.
    Ex: "18.0" -> "18", "$1,200.50" -> "1200.5", "-$ 0.00" -> "0" """
    cleaned = text.replace(",", "").replace("$", "").replace(" ", "").rstrip(".")
    try:
        d = Decimal(cleaned)
    except InvalidOperation:  # return None if the cleaned string is not a valid number
        return None
    if not d.is_finite():
        return None
    if d == 0:
        return "0"
    return format(d.normalize(), "f")


def _after_last_marker(response: str) -> str | None:
    """Text following the last 'Final answer': marker, or None if there is none.  """
    markers = list(_MARKER.finditer(response))
    return response[markers[-1].end():] if markers else None


def _last_number(text: str) -> str | None:
    """Last number in the text, normalized; or None if there is none."""
    matches = _NUMBER.findall(text)
    for m in reversed(matches):
        norm = normalize_number(m)
        if norm is not None:
            return norm
    return None


def extract_numeric(response: str) -> str | None:
    """Take the number after 'Final answer:'; else the last number in the text.
    1. Look after the last marker. `Final answer:`
    2. Prefer a number on the same line after the marker.
    3. Otherwise look in the full tail after the marker.
    4. If no marker exists, use the last number in the whole response."""
    tail = _after_last_marker(response)
    if tail is not None:
        found = _last_number(tail.split("\n")[0]) or _last_number(tail)
        if found is not None:
            return found
    return _last_number(response)


def extract_letter(response: str) -> str | None:
    """Letter after 'Final answer:'; else 'answer is X'; else lone letter on last line.

    1. Look for a letter after . `Final answer:`
    2. Look for patterns like `answer is B`, `answer = B`, or `answer: B`.
    """
    tail = _after_last_marker(response)
    if tail is not None:
        m = _LETTER.search(tail)
        if m:
            return m.group(1)
    is_matches = _ANSWER_IS.findall(response)
    if is_matches:
        return is_matches[-1].upper()
    last_line = response.strip().split("\n")[-1] if response.strip() else ""
    found = _LETTER.findall(last_line)
    return found[-1] if found else None


def extract_answer(response: str, kind: str) -> str | None:
    """Extract the answer from the model's response, normalized to a string."""
    if kind == NUMERIC:
        return extract_numeric(response)
    if kind == LETTER:
        return extract_letter(response)
    raise ValueError(f"unknown answer kind: {kind}")


def normalize_gold(gold: str, kind: str) -> str:
    """Put the dataset's gold label into the same form extract_answer produces."""
    # Ex: "18.0" -> "18", "$1,200.50" -> "1200.5", "A" -> "A"
    if kind == NUMERIC:
        norm = normalize_number(gold)
        if norm is None:
            raise ValueError(f"gold is not numeric: {gold!r}")
        return norm
    return gold.strip().upper()


def is_correct(pred: str | None, gold: str, kind: str) -> bool:
    """Exact match on normalized strings. A missing prediction is wrong.

    | `pred` | `gold` | `kind` | Output |
    | --- | --- | --- | --- |
    | `"18"` | `"18.0"` | `NUMERIC` | `True` |
    | `"1200.5"` | `"$1,200.50"` | `NUMERIC` | `True` |
    | `"B"` | `"b"` | `LETTER` | `True` |
    | `None` | `"18"` | `NUMERIC` | `False` |
    | `"17"` | `"18"` | `NUMERIC` | `False` |

    """
    if pred is None:
        return False
    return pred == normalize_gold(gold, kind)
