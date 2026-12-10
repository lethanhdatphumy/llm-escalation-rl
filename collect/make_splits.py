"""Stage 3a: split questions into train/val/test BY QUESTION and write data/splits.json."""
import json
import random

from collect.config import ROOT, Config, load_config
from collect.run_collect import load_questions

SPLITS_PATH = ROOT / "data" / "splits.json"


def split_ids(ids: list[str], fractions: tuple[float, ...], seed: int):
    """Shuffle ids with a fixed seed, then cut into train / val / test."""
    ids = sorted(ids)  # fixed starting order, so the shuffle is reproducible
    random.Random(seed).shuffle(ids)
    n_train = round(len(ids) * fractions[0])
    n_val = round(len(ids) * fractions[1])
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


def build_splits(cfg: Config) -> dict[str, list[str]]:
    """
    :param cfg: load the config to get the split fractions and seed
    :return: a dict with keys "train", "val", "test", "transfer" and values being lists of question IDs
    """
    questions = load_questions(cfg)
    splits = {"train": [], "val": [], "test": [], "transfer": []}
    for source in ("gsm8k", "arc"):  # split each dataset separately so all splits mix both
        ids = [q.qid for q in questions if q.source == source]
        train, val, test = split_ids(ids, cfg.split, cfg.seed)
        splits["train"] += train
        splits["val"] += val
        splits["test"] += test
    splits["transfer"] = [q.qid for q in questions if q.source == "mmlu"]  # never trained on
    return splits


def main() -> None:
    cfg = load_config()
    splits = build_splits(cfg)
    all_ids = [qid for ids in splits.values() for qid in ids]
    assert len(all_ids) == len(set(all_ids)), "a question landed in two splits"
    SPLITS_PATH.write_text(json.dumps(splits, indent=1))
    print({name: len(ids) for name, ids in splits.items()}, "->", SPLITS_PATH)


if __name__ == "__main__":
    main()