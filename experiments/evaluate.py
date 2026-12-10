"""Stage 5: run any policy through the environment and summarize accuracy, cost, return."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

from env.cascade_env import CascadeEnv

# policy(observation, action_mask, qid) -> action. Learned agents ignore qid.
Policy = Callable[[np.ndarray, np.ndarray, str], int]


@dataclass(frozen=True)
class Result:
    n: int                          # episodes
    accuracy: float
    cost: float                     # mean dollars per question
    ret: float                      # mean of 1[correct] - lam * cost
    tier_share: tuple[float, ...]   # fraction of episodes that ended at each tier


def run_episode(env: CascadeEnv, policy: Policy, qid: str, seed: int | None = None) -> dict:
    """Play one question to the end and return the final info (correct, cost, tier, qid)."""
    obs, info = env.reset(seed=seed, options={"qid": qid})
    while True:
        action = policy(obs, info["action_mask"], qid)
        obs, _, done, _, info = env.step(action)
        if done:
            return info


def summarize(episodes: list[dict], lam: float, n_tiers: int) -> Result:
    n = len(episodes)
    correct = sum(e["correct"] for e in episodes)
    cost = sum(e["cost"] for e in episodes)
    share = tuple(sum(e["tier"] == t for e in episodes) / n for t in range(n_tiers))
    return Result(n, correct / n, cost / n, (correct - lam * cost) / n, share)


def evaluate(env: CascadeEnv, policy: Policy, repeats: int = 5, seed: int = 0) -> dict[str, Result]:
    """Every question of env's split, `repeats` times (the sample order is reshuffled each pass).
    Returns results for all questions together and for each dataset separately."""
    episodes = []
    for r in range(repeats):
        for i, qid in enumerate(env.qids):
            episodes.append(run_episode(env, policy, qid, seed=seed + r if i == 0 else None))
    by_source = defaultdict(list)
    for e in episodes:
        by_source[e["qid"].split("-")[0]].append(e)
    n_tiers = env.top + 1
    results = {"all": summarize(episodes, env.lam, n_tiers)}
    for source, eps in sorted(by_source.items()):
        results[source] = summarize(eps, env.lam, n_tiers)
    return results