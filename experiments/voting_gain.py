"""How much does majority voting over 3 samples beat a single sample? (the 'RETRY adds little' number)
For each tier: mean single-sample accuracy vs majority-of-3, averaged over every ordered choice of 3 of the
4 cached samples (order only matters for ties). Uses the environment's own majority rule.
Usage: python -m experiments.voting_gain"""
from __future__ import annotations

from itertools import permutations
from statistics import fmean

from collect.config import load_config
from env.cascade_env import majority
from env.table import ResponseTable


def voting_gain(table: ResponseTable, qids: list[str], tier: int) -> tuple[float, float]:
    """(single-sample accuracy, majority-of-3 accuracy) for one tier over the given questions."""
    single = fmean(fmean(float(s.correct) for s in table.draws(q, tier)) for q in qids)
    voted = fmean(
        fmean(float(bool((m := majority([table.draws(q, tier)[i] for i in idx])) and m.correct))
              for idx in permutations(range(4), 3))
        for q in qids)
    return single, voted


def main() -> None:
    table = ResponseTable(load_config())
    groups = {"all 1800": [q for ids in table.splits.values() for q in ids],
              "test": table.splits["test"], "MMLU": table.splits["transfer"]}
    for name, qids in groups.items():
        print(name)
        for tier in range(table.n_tiers):
            single, voted = voting_gain(table, qids, tier)
            print(f"  tier {tier}: single {single:.3f}  majority-of-3 {voted:.3f}  gain {100 * (voted - single):+.1f} pts")


if __name__ == "__main__":
    main()
