"""Stage 3c: cheap hand-made question features (length, number count, ...) -> data/hand_features.npy.
Rows follow data/embedding_ids.json. Question text only, never the gold answer."""
import json
import re

import numpy as np

from collect.config import ROOT, load_config
from collect.run_collect import load_questions

OUT_PATH = ROOT / "data" / "hand_features.npy"
IDS_PATH = ROOT / "data" / "embedding_ids.json"
NAMES = ["log_chars", "log_words", "log_numbers", "commas", "periods",
         "log_choice_chars", "log_longest_choice", "has_negation"]


def hand_features(text: str, choices: list[str] | None) -> list[float]:
    choices = choices or []
    numbers = re.findall(r"\d+\.?\d*", text)
    return [np.log1p(len(text)), np.log1p(len(text.split())), np.log1p(len(numbers)),
            float(text.count(",")), float(text.count(".")),
            np.log1p(sum(len(c) for c in choices)), np.log1p(max((len(c) for c in choices), default=0)),
            float(bool(re.search(r"\b(not|except|least|incorrect)\b", text, re.I)))]


def main() -> None:
    by_id = {q.qid: q for q in load_questions(load_config())}
    ids = json.loads(IDS_PATH.read_text())
    feats = np.array([hand_features(by_id[i].text, by_id[i].choices) for i in ids], dtype=np.float32)
    np.save(OUT_PATH, feats)
    print(feats.shape, "->", OUT_PATH)


if __name__ == "__main__":
    main()
