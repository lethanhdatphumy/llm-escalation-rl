"""Stage 4: Gymnasium environment for the LLM cascade. Replays cached replies; no API calls."""
from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.table import ResponseTable, Sample

STOP, RETRY, ESCALATE = 0, 1, 2
START = 3  # free_start only: action START + t begins the episode at tier t
N_EXTRA = 5  # retries used, agreement, samples drawn, last answer missing, cost so far


def majority(drawn: list[Sample]) -> Sample | None:
    """Sample holding the most common answer. Ties go to the earliest. None never votes."""
    answers = [s.answer for s in drawn if s.answer is not None]
    if not answers:
        return None
    best = max(dict.fromkeys(answers), key=answers.count)  # dict keeps order: first wins ties
    return next(s for s in drawn if s.answer == best)


class CascadeEnv(gym.Env):
    def __init__(self, table: ResponseTable, split: str, lam: float, seed: int = 0,
                 free_start: bool = False):
        """free_start=False: every episode begins with a small-tier call.
        free_start=True: the episode begins before any call and the agent picks the first tier
        (actions START+0..START+top), so skipping cheap tiers costs nothing extra."""
        super().__init__()
        self.free_start = free_start
        self.table = table
        self.qids = table.question_ids(split)
        self.lam = lam
        self.K = table.cfg.max_retries_per_tier
        self.top = table.n_tiers - 1
        self.cost_scale = table.mean_cost(self.top)  # train-set cost of one top-tier call
        self.rng = random.Random(seed)
        emb_dim = len(next(iter(table.embedding.values())))
        self.action_space = spaces.Discrete(3 + (table.n_tiers if free_start else 0))
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(emb_dim + table.n_tiers + N_EXTRA,), dtype=np.float32)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = random.Random(seed)
        self.qid = (options or {}).get("qid") or self.rng.choice(self.qids)
        self.total_cost = 0.0
        self.paid = 0.0  # part of total_cost already given to the agent as reward
        if self.free_start:
            self.tier, self.retries, self.drawn = -1, 0, []  # waiting for the first-tier choice
        else:
            self._start_tier(0)
        return self._obs(), {"action_mask": self.action_masks()}

    def _start_tier(self, tier: int) -> None:
        """Move to a tier: fresh shuffled sample order, retries reset, first sample drawn."""
        self.tier = tier
        self.retries = 0
        self.order = list(range(len(self.table.draws(self.qid, tier))))
        self.rng.shuffle(self.order)  # retries pull from this order, so no sample repeats
        self.drawn: list[Sample] = []
        self._draw()

    def _draw(self) -> None:
        sample = self.table.draws(self.qid, self.tier)[self.order[len(self.drawn)]]
        self.drawn.append(sample)
        self.total_cost += sample.cost

    def action_masks(self) -> np.ndarray:
        """[STOP, RETRY, ESCALATE, (START tiers)] -> which are legal right now."""
        if self.tier < 0:  # before the first call: only choosing a starting tier is legal
            return np.array([False] * 3 + [True] * self.table.n_tiers)
        mask = [True, self.retries < self.K, self.tier < self.top]
        return np.array(mask + [False] * (self.table.n_tiers if self.free_start else 0))

    def step(self, action: int):
        if not self.action_masks()[action]:
            raise ValueError(f"illegal action {action} at tier {self.tier}, retries {self.retries}")
        terminated = action == STOP
        if action == RETRY:
            self.retries += 1
            self._draw()
        elif action == ESCALATE:
            self._start_tier(self.tier + 1)
        elif action >= START:
            self._start_tier(action - START)
        if self.tier == self.top and self.retries == self.K:
            terminated = True  # only STOP is left, so end the episode automatically

        reward = -self.lam * (self.total_cost - self.paid)
        self.paid = self.total_cost
        info = {"action_mask": self.action_masks()}
        if terminated:
            final = majority(self.drawn)
            correct = final is not None and final.correct  # the only place the label is read
            reward += float(correct)
            info.update(correct=correct, cost=self.total_cost, tier=self.tier, qid=self.qid)
        return self._obs(), reward, terminated, False, info

    def _obs(self) -> np.ndarray:
        answers = [s.answer for s in self.drawn if s.answer is not None]
        top_count = max((answers.count(a) for a in answers), default=0)
        tier_onehot = np.zeros(self.table.n_tiers)  # all zeros before the first call
        if self.tier >= 0:
            tier_onehot[self.tier] = 1.0
        extra = [self.retries / self.K,
                 top_count / max(len(self.drawn), 1),          # agreement (missing answers never agree)
                 len(self.drawn) / (1 + self.K),
                 float(bool(self.drawn) and self.drawn[-1].answer is None),
                 self.total_cost / self.cost_scale]
        return np.concatenate([self.table.embedding[self.qid], tier_onehot, extra]).astype(np.float32)