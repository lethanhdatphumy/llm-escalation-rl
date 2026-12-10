"""Stage 5: rule-based policies. Each factory returns a policy(obs, mask, qid) -> action."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from collect.config import load_config
from env.cascade_env import ESCALATE, N_EXTRA, RETRY, START, STOP
from experiments.evaluate import Policy

_CFG = load_config()
N_TIERS = len(_CFG.tiers)
K = _CFG.max_retries_per_tier


@dataclass(frozen=True)
class View:
    tier: int
    retries: int       # retries used at this tier
    agreement: float   # share of this tier's samples that match the most common answer
    n_drawn: int       # samples drawn at this tier


def decode(obs: np.ndarray) -> View:
    """Read the parts of the observation the rules need.
    Layout: embedding, tier one-hot, then [retries/K, agreement, drawn/(1+K), missing, cost]."""
    extra = obs[-N_EXTRA:]
    tier = int(np.argmax(obs[-N_EXTRA - N_TIERS:-N_EXTRA]))
    return View(tier, round(float(extra[0]) * K), float(extra[1]), round(float(extra[2]) * (1 + K)))


def fixed(tier: int, k: int) -> Policy:
    """Climb to `tier`, RETRY k times there, then STOP.
    fixed(0, 0) is always-cheapest; fixed(top, 0) is always-strongest."""
    assert 0 <= tier < N_TIERS and 0 <= k <= K

    def policy(obs: np.ndarray, mask: np.ndarray, qid: str) -> int:
        v = decode(obs)
        if v.n_drawn == 0:  # free_start: nothing drawn yet, begin directly at the target tier
            return START + tier
        if v.tier < tier:
            return ESCALATE
        return RETRY if v.retries < k else STOP

    return policy


def threshold(tau: float, n_vote: int) -> Policy:
    """At each tier draw n_vote samples; STOP if their agreement is at least tau, else ESCALATE.
    At the top tier there is nothing to escalate to, so it stops at once."""
    assert 1 <= n_vote <= 1 + K

    def policy(obs: np.ndarray, mask: np.ndarray, qid: str) -> int:
        v = decode(obs)
        if v.n_drawn == 0:  # free_start: a cascade begins at the cheapest tier
            return START
        if not mask[ESCALATE]:
            return STOP
        if v.n_drawn < n_vote:
            return RETRY
        return STOP if v.agreement >= tau else ESCALATE

    return policy


def threshold_by_dataset(taus: dict[str, float], default_tau: float, n_vote: int) -> Policy:
    """Threshold cascade with its own tau per dataset (read from the qid prefix).
    Datasets without an entry (MMLU) use default_tau."""
    per_source = {source: threshold(tau, n_vote) for source, tau in taus.items()}
    fallback = threshold(default_tau, n_vote)

    def policy(obs: np.ndarray, mask: np.ndarray, qid: str) -> int:
        return per_source.get(qid.split("-")[0], fallback)(obs, mask, qid)

    return policy