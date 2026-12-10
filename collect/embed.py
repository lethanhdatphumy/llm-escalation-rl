"""Stage 3b: embed every question once with MiniLM and save data/embeddings.npy."""
import json

import numpy as np
from sentence_transformers import SentenceTransformer

from collect.config import ROOT, load_config
from collect.run_collect import load_questions

EMB_PATH = ROOT / "data" / "embeddings.npy"
IDS_PATH = ROOT / "data" / "embedding_ids.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384-d


def question_text(q) -> str:
    """Question text only (plus choices for multiple choice). Never the gold answer."""
    if q.choices:
        return q.text + "\n" + "\n".join(f"{letter}. {c}" for letter, c in zip("ABCD", q.choices))
    return q.text


def main() -> None:
    cfg = load_config()
    questions = sorted(load_questions(cfg), key=lambda q: q.qid)  # fixed row order
    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode([question_text(q) for q in questions],
                           batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save(EMB_PATH, vectors.astype(np.float32))
    IDS_PATH.write_text(json.dumps([q.qid for q in questions]))
    print(vectors.shape, "->", EMB_PATH)


if __name__ == "__main__":
    main()