"""Stage 5: the oracle, an upper bound that peeks at the labels. Not a real policy."""
from __future__ import annotations

from statistics import fmean

import numpy as np

from agents.baselines import N_TIERS, fixed
from env.table import ResponseTable
from experiments.evaluate import Policy


def oracle(table: ResponseTable, lam: float, climb: bool = True) -> Policy:
    """For each question, go to the tier with the best expected return, then STOP.
    Expected return of tier t = how often its cached samples are correct
    - lam * (mean cost of the calls needed to climb to it).
    With climb=False (free_start env) the climbing cost is dropped: it starts at the chosen tier.
    It reads the correctness labels, so no real agent can match it."""
    go_to = [fixed(t, 0) for t in range(N_TIERS)]
    best: dict[str, int] = {}

    def best_tier(qid: str) -> int:
        if qid not in best:
            values, climb_cost = [], 0.0
            for t in range(N_TIERS):
                samples = table.draws(qid, t)
                cost = fmean(s.cost for s in samples)
                climb_cost = climb_cost + cost if climb else cost
                values.append(fmean(float(s.correct) for s in samples) - lam * climb_cost)
            best[qid] = int(np.argmax(values))
        return best[qid]

    def policy(obs: np.ndarray, mask: np.ndarray, qid: str) -> int:
        return go_to[best_tier(qid)](obs, mask, qid)

    return policy