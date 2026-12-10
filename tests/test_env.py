"""Stage 4 tests: the cascade environment on a tiny fake table with round numbers."""
from types import SimpleNamespace

import numpy as np
import pytest

from env.cascade_env import ESCALATE, RETRY, STOP, CascadeEnv, majority
from env.table import Sample

COSTS = [0.001, 0.01, 0.1]  # dollars per call at tiers 0, 1, 2
EMB_DIM = 4
EXTRA = EMB_DIM + 3  # index where the five extra features start: [retries, agree, drawn, missing, cost]


class FakeTable:
    """Same interface the environment uses from ResponseTable, with hand-made samples."""

    def __init__(self, answers, correct):
        self.cfg = SimpleNamespace(max_retries_per_tier=2)
        self.n_tiers = 3
        self.samples = {("q", t): [Sample(a, c, COSTS[t]) for a, c in zip(answers[t], correct[t])]
                        for t in range(3)}
        self.embedding = {"q": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)}

    def question_ids(self, split):
        return ["q"]

    def draws(self, qid, tier):
        return self.samples[(qid, tier)]

    def mean_cost(self, tier, split="train"):
        return COSTS[tier]


def make_table(answers=None, correct=None):
    answers = answers or [["w"] * 4, ["r"] * 4, ["r"] * 4]
    correct = correct or [[False] * 4, [True] * 4, [True] * 4]
    return FakeTable(answers, correct)


def make_env(table=None, lam=10.0):
    env = CascadeEnv(table or make_table(), "train", lam=lam)
    env.reset(seed=0)
    return env


def test_majority_most_common_wins_and_ties_go_to_earliest():
    drawn = [Sample("a", True, 0), Sample("b", False, 0), Sample("b", False, 0)]
    assert majority(drawn).answer == "b"
    tie = [Sample("a", True, 0), Sample("b", False, 0)]
    assert majority(tie).answer == "a"


def test_majority_ignores_missing_answers():
    assert majority([Sample(None, False, 0), Sample("a", True, 0)]).answer == "a"
    assert majority([Sample(None, False, 0)]) is None


def test_reset_observation_shape_and_first_sample_cost():
    env = make_env()
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (EMB_DIM + 3 + 5,)
    assert obs.dtype == np.float32
    assert env.tier == 0 and len(env.drawn) == 1
    assert env.total_cost == pytest.approx(COSTS[0])
    assert list(info["action_mask"]) == [True, True, True]


def test_masks_retry_runs_out_and_top_tier_cannot_escalate():
    env = make_env()
    env.step(RETRY)
    env.step(RETRY)
    assert list(env.action_masks()) == [True, False, True]  # K=2 retries used at tier 0
    env.step(ESCALATE)
    assert list(env.action_masks()) == [True, True, True]   # retries reset on the new tier
    env.step(ESCALATE)
    assert list(env.action_masks()) == [True, True, False]  # top tier: no ESCALATE


def test_illegal_actions_raise():
    env = make_env()
    env.step(RETRY)
    env.step(RETRY)
    with pytest.raises(ValueError):
        env.step(RETRY)
    env.step(ESCALATE)
    env.step(ESCALATE)
    with pytest.raises(ValueError):
        env.step(ESCALATE)


def test_auto_terminates_at_top_tier_when_retries_are_used_up():
    env = make_env()
    env.step(ESCALATE)
    env.step(ESCALATE)
    assert env.step(RETRY)[2] is False
    _, _, terminated, _, info = env.step(RETRY)
    assert terminated is True
    assert info["tier"] == 2 and "correct" in info


def test_stop_reward_is_correctness_minus_lambda_times_cost():
    _, r, terminated, _, info = make_env(lam=10.0).step(STOP)  # tier 0 answers are wrong
    assert terminated and info["correct"] is False
    assert r == pytest.approx(0.0 - 10.0 * COSTS[0])
    env = make_env(lam=10.0)
    _, r1, *_ = env.step(ESCALATE)  # tier 1 answers are right; the costs are paid here
    _, r2, _, _, info = env.step(STOP)
    assert info["correct"] is True
    assert r2 == pytest.approx(1.0)  # STOP itself costs nothing
    assert r1 + r2 == pytest.approx(1.0 - 10.0 * (COSTS[0] + COSTS[1]))


def test_rewards_sum_to_correct_minus_lambda_times_total_cost():
    env = make_env(lam=10.0)
    total = 0.0
    for action in (RETRY, ESCALATE, STOP):
        _, r, _, _, info = env.step(action)
        total += r
    cost = COSTS[0] + COSTS[0] + COSTS[1]  # first call + retry at tier 0 + one call at tier 1
    assert info["cost"] == pytest.approx(cost)
    assert total == pytest.approx(1.0 - 10.0 * cost)


def test_retries_draw_without_replacement():
    table = make_table(answers=[["a", "b", "c", "d"]] * 3)
    env = make_env(table)
    env.step(RETRY)
    env.step(RETRY)
    assert sorted(s.answer for s in env.drawn) == sorted({s.answer for s in env.drawn})
    assert len({s.answer for s in env.drawn}) == 3


def test_escalate_starts_a_fresh_tier():
    env = make_env()
    env.step(RETRY)
    env.step(ESCALATE)
    assert env.tier == 1 and env.retries == 0 and len(env.drawn) == 1


def test_agreement_and_missing_flags_in_observation():
    all_missing = make_env(make_table(answers=[[None] * 4] * 3))
    obs = all_missing._obs()
    assert obs[EXTRA + 3] == 1.0 and obs[EXTRA + 1] == 0.0
    disagree = make_env(make_table(answers=[["a", "b", "c", "d"]] * 3))
    obs, *_ = disagree.step(RETRY)
    assert obs[EXTRA + 1] == pytest.approx(0.5)  # two different answers: 1 of 2 agree
    assert obs[EXTRA + 3] == 0.0


def test_observation_never_depends_on_correctness_labels():
    answers = [["a", "b", "a", "c"]] * 3
    right = make_table(answers, [[True] * 4] * 3)
    wrong = make_table(answers, [[False] * 4] * 3)
    env_a, env_b = CascadeEnv(right, "train", 10.0), CascadeEnv(wrong, "train", 10.0)
    obs_a, _ = env_a.reset(seed=3)
    obs_b, _ = env_b.reset(seed=3)
    assert np.array_equal(obs_a, obs_b)
    for action in (RETRY, ESCALATE, RETRY):
        obs_a, *_ = env_a.step(action)
        obs_b, *_ = env_b.step(action)
        assert np.array_equal(obs_a, obs_b)


def test_same_seed_gives_same_episode():
    table = make_table(answers=[["a", "b", "c", "d"]] * 3)
    runs = []
    for _ in range(2):
        env = CascadeEnv(table, "train", 10.0)
        env.reset(seed=7)
        runs.append([env.step(a)[0].tolist() for a in (RETRY, ESCALATE, RETRY)])
    assert runs[0] == runs[1]


# ---- free_start: the agent picks the first tier, before any call ----
from env.cascade_env import START  # noqa: E402


def make_free_env(lam=10.0):
    env = CascadeEnv(make_table(), "train", lam=lam, free_start=True)
    env.reset(seed=0)
    return env


def test_free_start_space_and_initial_state():
    env = make_free_env()
    assert env.action_space.n == 6
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert not obs[EMB_DIM:EMB_DIM + 3].any()                    # no tier yet
    assert info["action_mask"].tolist() == [False] * 3 + [True] * 3


def test_free_start_pays_only_for_the_chosen_tier():
    env = make_free_env(lam=10.0)
    _, r, done, _, _ = env.step(START + 2)                       # begin at the large tier
    assert not done and r == pytest.approx(-10.0 * COSTS[2])
    _, r, done, _, info = env.step(STOP)
    assert done and info["tier"] == 2 and info["cost"] == pytest.approx(COSTS[2])
    assert r == pytest.approx(1.0)                               # correct, nothing more to pay


def test_free_start_masks_after_the_first_call():
    env = make_free_env()
    _, _, _, _, info = env.step(START + 1)
    assert info["action_mask"].tolist() == [True, True, True, False, False, False]
    with pytest.raises(ValueError):
        env.step(START)                                          # cannot restart mid-episode


def test_free_start_illegal_before_first_call():
    env = make_free_env()
    for action in (STOP, RETRY, ESCALATE):
        with pytest.raises(ValueError):
            env.step(action)


def test_default_env_is_unchanged():
    env = make_env()
    assert env.action_space.n == 3 and len(env.action_masks()) == 3
