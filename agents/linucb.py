"""Stage 5: LinUCB. A contextual bandit that picks a tier plan once per question."""
from __future__ import annotations

import random

import numpy as np

from agents.baselines import N_TIERS, decode, fixed
from env.cascade_env import CascadeEnv
from experiments.evaluate import Policy


class LinUCB:
    """One ridge-regression model per arm, plus an optimism bonus for arms it is unsure about."""

    def __init__(self, dim: int, n_arms: int, alpha: float, reg: float = 1.0):
        self.alpha = alpha
        self.A_inv = np.stack([np.eye(dim) / reg for _ in range(n_arms)])  # inverse of (reg*I + sum x x^T)
        self.b = np.zeros((n_arms, dim))                                    # sum of reward * x

    def scores(self, x: np.ndarray, explore: bool) -> np.ndarray:
        theta = np.einsum("aij,aj->ai", self.A_inv, self.b)
        score = theta @ x
        if explore:
            score = score + self.alpha * np.sqrt(np.einsum("i,aij,j->a", x, self.A_inv, x))
        return score

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        Ax = self.A_inv[arm] @ x
        self.A_inv[arm] -= np.outer(Ax, Ax) / (1.0 + x @ Ax)  # Sherman-Morrison rank-1 update
        self.b[arm] += reward * x


def train_linucb(env: CascadeEnv, alpha: float, epochs: int = 10, reg: float = 1.0,
                 seed: int = 0) -> LinUCB:
    """Each round: see a question, pick a tier plan with the optimistic score, play it out,
    and learn from the return of that plan only (bandit feedback)."""
    model = LinUCB(env.observation_space.shape[0], N_TIERS, alpha, reg)
    plans = [fixed(t, 0) for t in range(N_TIERS)]
    rng = random.Random(seed)
    qids = list(env.qids)
    for _ in range(epochs):
        rng.shuffle(qids)
        for qid in qids:
            x, info = env.reset(options={"qid": qid})
            arm = int(np.argmax(model.scores(x.astype(np.float64), explore=True)))
            obs, total, done = x, 0.0, False
            while not done:
                obs, reward, done, _, info = env.step(plans[arm](obs, info["action_mask"], qid))
                total += reward
            model.update(arm, x.astype(np.float64), total)
    return model


def linucb_policy(model: LinUCB) -> Policy:
    """Greedy use of the trained model: choose the plan at the first step, then follow it."""
    plans = [fixed(t, 0) for t in range(N_TIERS)]
    chosen = [0]

    def policy(obs: np.ndarray, mask: np.ndarray, qid: str) -> int:
        v = decode(obs)
        first = v.n_drawn == 0 if len(mask) > 3 else (v.tier == 0 and v.n_drawn == 1)  # free_start or not
        if first:  # the first state of an episode
            chosen[0] = int(np.argmax(model.scores(obs.astype(np.float64), explore=False)))
        return plans[chosen[0]](obs, mask, qid)

    return policy
