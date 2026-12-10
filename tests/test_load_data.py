"""Stage 1 tests: dataset row parsing, subset sampling, prompts (no downloads)."""
from collect.answers import LETTER, NUMERIC
from collect.load_data import (build_prompt, parse_arc_row, parse_gsm8k_row, parse_mmlu_row,
                               sample_indices)


def test_parse_gsm8k_row():
    q = parse_gsm8k_row(5, {"question": " How many? ", "answer": "work work\n#### 1,200"})
    assert (q.qid, q.source, q.kind, q.gold, q.choices) == ("gsm8k-5", "gsm8k", NUMERIC, "1200", None)
    assert q.text == "How many?"


def test_parse_arc_row_maps_labels_by_position():
    row = {"question": "Q", "answerKey": "C",
           "choices": {"text": ["a", "b", "c", "d"], "label": ["A", "B", "C", "D"]}}
    q = parse_arc_row(3, row)
    assert q.gold == "C" and q.kind == LETTER and q.choices == ("a", "b", "c", "d")
    numeric = {"question": "Q", "answerKey": "2",
               "choices": {"text": ["a", "b", "c", "d"], "label": ["1", "2", "3", "4"]}}
    assert parse_arc_row(4, numeric).gold == "B"  # labels 1-4 are mapped to letters


def test_parse_arc_row_skips_malformed_rows():
    row = {"question": "Q", "answerKey": "Z",
           "choices": {"text": ["a", "b"], "label": ["A", "B"]}}
    assert parse_arc_row(0, row) is None


def test_parse_mmlu_row():
    q = parse_mmlu_row(9, {"question": "Q", "choices": ["w", "x", "y", "z"], "answer": 2})
    assert (q.qid, q.gold, q.kind) == ("mmlu-9", "C", LETTER)


def test_sample_indices_is_deterministic_sorted_and_unique():
    a = sample_indices(1000, 50, seed=42)
    assert a == sample_indices(1000, 50, seed=42)
    assert a == sorted(set(a)) and len(a) == 50
    assert a != sample_indices(1000, 50, seed=43)
    assert len(sample_indices(10, 50, seed=0)) == 10  # asking for more than exist returns all


def test_prompts_end_with_the_format_the_extractor_expects():
    gsm = parse_gsm8k_row(0, {"question": "How many?", "answer": "#### 4"})
    assert build_prompt(gsm).endswith("'Final answer: <number>'.")
    mc = parse_mmlu_row(0, {"question": "Pick one", "choices": ["w", "x", "y", "z"], "answer": 0})
    prompt = build_prompt(mc)
    assert "A. w" in prompt and "D. z" in prompt
    assert prompt.endswith("'Final answer: <letter>'.")
