"""Everything the environment needs, loaded once: cached replies, embeddings, splits."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from collect.cache import CACHE_PATH
from collect.config import ROOT, Config, request_cost

DATA = ROOT / "data"


@dataclass(frozen=True)
class Sample:
    answer: str | None  # normalized answer, or None if none was found
    correct: bool       # only the terminal reward may read this
    cost: float         # dollars for this one call (proxy prices)


class ResponseTable:
    def __init__(self, cfg: Config, cache_path=CACHE_PATH, context: str = "embedding"):
        """context: "embedding" = the 384-d MiniLM vector; "compact" = 16 PCA components of it plus
        8 hand-made question features, both standardized with train-split statistics only."""
        self.cfg = cfg
        self.n_tiers = len(cfg.tiers)
        raw = defaultdict(list)
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cost = request_cost(cfg.tiers[r["tier"]], r["n_in"], r["n_out"])
                raw[(r["qid"], r["tier"])].append(
                    (r["sample_idx"], Sample(r["answer"], r["correct"], cost)))
        self.samples = {k: [s for _, s in sorted(v, key=lambda p: p[0])] for k, v in raw.items()}

        vectors = np.load(DATA / "embeddings.npy")
        ids = json.loads((DATA / "embedding_ids.json").read_text())
        self.embedding = {qid: vectors[i] for i, qid in enumerate(ids)}
        self.splits = json.loads((DATA / "splits.json").read_text())
        if context == "compact":
            self.embedding = self._compact_context(ids)
        self._check_complete()

    def _compact_context(self, ids: list[str], n_pca: int = 16) -> dict[str, np.ndarray]:
        emb = np.stack([self.embedding[q] for q in ids])
        hand = np.load(DATA / "hand_features.npy")
        train = np.array([i for i, q in enumerate(ids) if q in set(self.splits["train"])])
        mean = emb[train].mean(0)
        _, _, vt = np.linalg.svd(emb[train] - mean, full_matrices=False)  # PCA fitted on train only
        pcs = (emb - mean) @ vt[:n_pca].T
        both = np.concatenate([pcs, hand], axis=1)
        both = (both - both[train].mean(0)) / (both[train].std(0) + 1e-6)
        return {q: both[i].astype(np.float32) for i, q in enumerate(ids)}

    def _check_complete(self) -> None:
        need = 1 + self.cfg.max_retries_per_tier
        for ids in self.splits.values():
            for qid in ids:
                if qid not in self.embedding:
                    raise ValueError(f"no embedding for {qid}")
                for tier in range(self.n_tiers):
                    if len(self.samples.get((qid, tier), [])) < need:
                        raise ValueError(f"{qid} tier {tier}: fewer than {need} cached samples")

    def question_ids(self, split: str) -> list[str]:
        return list(self.splits[split])

    def draws(self, qid: str, tier: int) -> list[Sample]:
        return self.samples[(qid, tier)]

    def mean_cost(self, tier: int, split: str = "train") -> float:
        costs = [s.cost for qid in self.splits[split] for s in self.draws(qid, tier)]
        return sum(costs) / len(costs)