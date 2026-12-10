"""Load GSM8K, ARC-Challenge and MMLU into one simple Question record.

The parse_* functions are pure (no network), so they are easy to test.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from collect.answers import LETTER, NUMERIC, normalize_number

LETTERS = "ABCDE"


@dataclass(frozen=True)
class Question:
    qid: str  # e.g. "gsm8k-17"; stable across runs
    source: str  # gsm8k | arc | mmlu
    text: str  # question stem only
    choices: tuple[str, ...] | None  # None for GSM8K
    gold: str  # normalized number string, or a letter
    kind: str  # NUMERIC or LETTER


def parse_gsm8k_row(idx: int, row: dict) -> Question:
    # GSM8K answers end with "#### 72"; everything before it is the worked solution.
    final = row["answer"].split("####")[-1].strip()
    gold = normalize_number(final)
    if gold is None:
        raise ValueError(f"bad GSM8K answer in row {idx}: {final!r}")
    return Question(f"gsm8k-{idx}", "gsm8k", row["question"].strip(), None, gold, NUMERIC)


def parse_arc_row(idx: int, row: dict) -> Question | None:
    texts = tuple(row["choices"]["text"])
    labels = list(row["choices"]["label"])
    key = row["answerKey"].strip()
    # A few ARC rows label choices 1-4 instead of A-D, so map by position.
    if key not in labels or len(texts) > len(LETTERS):
        return None
    gold = LETTERS[labels.index(key)]
    return Question(f"arc-{idx}", "arc", row["question"].strip(), texts, gold, LETTER)


def parse_mmlu_row(idx: int, row: dict) -> Question:
    texts = tuple(row["choices"])
    return Question(f"mmlu-{idx}", "mmlu", row["question"].strip(), texts,
                    LETTERS[int(row["answer"])], LETTER)


def sample_indices(n_total: int, n: int, seed: int) -> list[int]:
    """Deterministic subset of range(n_total), returned sorted."""
    n = min(n, n_total)
    return sorted(random.Random(seed).sample(range(n_total), n))


def load_gsm8k(n: int, seed: int) -> list[Question]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [parse_gsm8k_row(i, ds[i]) for i in sample_indices(len(ds), n, seed)]


def load_arc(n: int, seed: int) -> list[Question]:
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    out = []
    for i in sample_indices(len(ds), n, seed):
        q = parse_arc_row(i, ds[i])
        if q is not None:  # skip the rare malformed row
            out.append(q)
    return out


def load_mmlu(n: int, seed: int) -> list[Question]:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    return [parse_mmlu_row(i, ds[i]) for i in sample_indices(len(ds), n, seed)]


def build_prompt(q: Question) -> str:
    """Prompt text. The last-line format is what answers.extract_answer expects."""
    if q.kind == NUMERIC:
        return (f"{q.text}\n\nSolve step by step. End your response with a last line "
                f"of the form 'Final answer: <number>'.")
    options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(q.choices))
    return (f"{q.text}\n\n{options}\n\nThink briefly. End your response with a last "
            f"line of the form 'Final answer: <letter>'.")