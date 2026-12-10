"""Stage 5-7 tests: baselines, oracle, evaluation, LinUCB, DQN pieces, PPO pieces."""
import numpy as np
import pytest
import torch

from agents.baselines import decode, fixed, threshold, threshold_by_dataset
from agents.ddqn import make_net, td_target, train_step
from agents.linucb import LinUCB
from agents.oracle import oracle
from agents.ppo import ActorCritic, gae, ppo_loss
from env.cascade_env import ESCALATE, RETRY, STOP, CascadeEnv
from experiments.evaluate import evaluate, run_episode
from experiments.sweep import direct_tier
from tests.test_env import COSTS, make_table


def play(policy, table=None, lam=10.0):
    """Run one episode of `policy` on the fake question and return the final info."""
    env = CascadeEnv(table or make_table(), "train", lam)
    return run_episode(env, policy, "q", seed=0)


def test_decode_matches_environment_state():
    env = CascadeEnv(make_table(), "train", 10.0)
    obs, _ = env.reset(seed=0)
    for action in (RETRY, ESCALATE, RETRY):
        obs, *_ = env.step(action)
        v = decode(obs)
        assert (v.tier, v.retries, v.n_drawn) == (env.tier, env.retries, len(env.drawn))


def test_fixed_climbs_retries_then_stops():
    info = play(fixed(1, 1))  # tier 1, one retry: three calls in total
    assert info["tier"] == 1
    assert info["cost"] == pytest.approx(COSTS[0] + 2 * COSTS[1])


def test_fixed_zero_zero_is_always_cheapest():
    info = play(fixed(0, 0))
    assert info["tier"] == 0 and info["cost"] == pytest.approx(COSTS[0])


def test_threshold_stops_when_samples_agree_and_escalates_when_they_do_not():
    agree = make_table(answers=[["a"] * 4] * 3)
    assert play(threshold(0.8, 2), agree)["tier"] == 0
    disagree = make_table(answers=[["a", "b", "c", "d"]] * 3)
    assert play(threshold(0.8, 2), disagree)["tier"] == 2  # never agrees, so it climbs to the top
    assert play(threshold(0.4, 2), disagree)["tier"] == 0  # 0.5 agreement is enough for tau=0.4


def test_threshold_does_not_retry_at_the_top_tier():
    disagree = make_table(answers=[["a", "b", "c", "d"]] * 3)
    info = play(threshold(0.8, 2), disagree)
    assert info["cost"] == pytest.approx(2 * COSTS[0] + 2 * COSTS[1] + COSTS[2])  # one call at tier 2


def test_threshold_by_dataset_reads_the_qid_prefix():
    disagree = make_table(answers=[["a", "b", "c", "d"]] * 3)
    strict_for_q = threshold_by_dataset({"q": 0.8}, default_tau=0.4, n_vote=2)
    lenient_default = threshold_by_dataset({"other": 0.8}, default_tau=0.4, n_vote=2)
    assert play(strict_for_q, disagree)["tier"] == 2
    assert play(lenient_default, disagree)["tier"] == 0


def test_oracle_goes_to_the_best_tier():
    table = make_table()  # tier 0 wrong, tiers 1 and 2 right; tier 1 is the cheapest right one
    info = play(oracle(table, lam=10.0), table)
    assert info["tier"] == 1 and info["correct"] is True
    info = play(oracle(table, lam=1000.0), table)  # climbing is not worth it: stay at tier 0
    assert info["tier"] == 0


def test_evaluate_summarizes_accuracy_cost_and_return():
    env = CascadeEnv(make_table(), "train", 10.0)
    res = evaluate(env, fixed(0, 0), repeats=2)["all"]
    assert res.n == 2 and res.accuracy == 0.0
    assert res.cost == pytest.approx(COSTS[0]) and res.ret == pytest.approx(-10.0 * COSTS[0])
    res = evaluate(env, fixed(1, 0), repeats=2)["all"]
    assert res.accuracy == 1.0 and res.tier_share == (0.0, 1.0, 0.0)


def test_direct_tier_charges_only_that_tier():
    row = direct_tier(make_table(), "train", 1, lam=10.0)
    assert row["accuracy"] == 1.0 and row["cost"] == pytest.approx(COSTS[1])
    assert row["ret"] == pytest.approx(1.0 - 10.0 * COSTS[1])


def test_linucb_inverse_and_learning():
    rng = np.random.default_rng(0)
    model = LinUCB(dim=3, n_arms=2, alpha=0.0, reg=0.5)
    xs = rng.normal(size=(20, 3))
    for x in xs:
        model.update(1, x, reward=float(x[0]))  # arm 1's reward is the first feature
    assert np.allclose(model.A_inv[1], np.linalg.inv(0.5 * np.eye(3) + xs.T @ xs))
    probe = np.array([1.0, 0.0, 0.0])
    assert model.scores(probe, explore=False)[1] > 0.9  # learned reward ~ 1 for this input
    assert model.scores(probe, explore=False)[0] == 0.0  # untouched arm predicts 0


def test_linucb_exploration_bonus_is_larger_for_unseen_inputs():
    model = LinUCB(dim=2, n_arms=1, alpha=1.0)
    for _ in range(50):
        model.update(0, np.array([1.0, 0.0]), 0.0)
    seen = model.scores(np.array([1.0, 0.0]), explore=True)[0]
    unseen = model.scores(np.array([0.0, 1.0]), explore=True)[0]
    assert unseen > seen


def test_double_dqn_target_online_picks_target_scores_and_masks_illegal():
    reward = torch.tensor([1.0, 0.5, 0.0])
    online = torch.tensor([[1.0, 9.0, 3.0], [2.0, 5.0, 4.0], [0.0, 1.0, 0.0]])
    target = torch.tensor([[7.0, 8.0, 6.0], [1.0, 2.0, 3.0], [5.0, 4.0, 3.0]])
    mask = torch.tensor([[True, False, True], [True, True, True], [True, True, True]])
    done = torch.tensor([0.0, 1.0, 0.0])
    out = td_target(reward, online, target, mask, done, gamma=1.0)
    # row 0: online's best LEGAL action is 2 (action 1 is masked) -> target value 6, so 1 + 6
    # row 1: done, reward only. row 2: online picks action 1 -> target value 4 (plain DQN would use 5)
    assert out.tolist() == pytest.approx([7.0, 0.5, 4.0])


def test_ddqn_train_step_fits_a_fixed_batch():
    torch.manual_seed(0)
    q_net, target_net = make_net(4, 3), make_net(4, 3)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=1e-2)
    obs = torch.randn(8, 4)
    batch = (obs, torch.randint(0, 3, (8,)), torch.randn(8), obs, torch.ones(8, 3, dtype=torch.bool),
             torch.ones(8))  # done everywhere: the target is just the reward
    first = train_step(q_net, target_net, optimizer, batch)
    for _ in range(300):
        last = train_step(q_net, target_net, optimizer, batch)
    assert last < first * 0.1


def test_gae_with_lambda_one_gives_the_monte_carlo_return():
    adv, ret = gae([0.0, 0.0, 1.0], [0.5, 0.5, 0.5], gamma=1.0, lam=1.0)
    assert ret.tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert adv.tolist() == pytest.approx([0.5, 0.5, 0.5])


def test_policy_gives_illegal_actions_zero_probability():
    torch.manual_seed(0)
    model = ActorCritic(5, 3)
    logits, _ = model(torch.randn(4, 5), torch.tensor([[True, False, True]] * 4))
    probs = torch.softmax(logits, dim=1)
    assert probs[:, 1].max().item() < 1e-6


def test_ppo_loss_equals_negative_mean_advantage_when_policy_is_unchanged():
    torch.manual_seed(0)
    model = ActorCritic(5, 3)
    obs, mask = torch.randn(6, 5), torch.ones(6, 3, dtype=torch.bool)
    action, adv, ret = torch.randint(0, 3, (6,)), torch.randn(6), torch.randn(6)
    with torch.no_grad():
        old_logp = torch.distributions.Categorical(logits=model(obs, mask)[0]).log_prob(action)
    loss = ppo_loss(model, obs, mask, action, old_logp, adv, ret, vf_coef=0.0, ent_coef=0.0)
    assert loss.item() == pytest.approx(-adv.mean().item(), abs=1e-5)


def test_ppo_loss_clips_a_large_ratio_for_positive_advantage():
    torch.manual_seed(0)
    model = ActorCritic(5, 3)
    obs, mask = torch.randn(6, 5), torch.ones(6, 3, dtype=torch.bool)
    action, adv, ret = torch.randint(0, 3, (6,)), torch.ones(6), torch.zeros(6)
    with torch.no_grad():
        logp = torch.distributions.Categorical(logits=model(obs, mask)[0]).log_prob(action)
    loss = ppo_loss(model, obs, mask, action, logp - 1.0, adv, ret, clip=0.2, vf_coef=0.0, ent_coef=0.0)
    assert loss.item() == pytest.approx(-1.2, abs=1e-5)  # ratio is e (about 2.7), clipped to 1.2


# ---- free_start: rules and oracle begin at the right tier ----
def test_fixed_and_threshold_start_correctly_under_free_start():
    from tests.test_env import make_table
    from env.cascade_env import START, CascadeEnv
    from agents.baselines import fixed, threshold
    env = CascadeEnv(make_table(), "train", lam=10.0, free_start=True)
    for tier in range(3):
        info = run_episode(env, fixed(tier, 0), "q")
        assert info["tier"] == tier and info["cost"] == pytest.approx(env.table.mean_cost(tier))
    obs, info = env.reset(options={"qid": "q"})
    assert threshold(0.8, 2)(obs, info["action_mask"], "q") == START


def test_hand_features_and_compact_context():
    from collect.make_features import NAMES, hand_features
    f = hand_features("A shop sells 3 apples, then 12 more. Which is not true?", ["a", "bb"])
    assert len(f) == len(NAMES) and f[2] == pytest.approx(np.log1p(2)) and f[7] == 1.0
    from collect.config import load_config
    from env.table import ResponseTable
    table = ResponseTable(load_config(), context="compact")
    vec = next(iter(table.embedding.values()))
    assert vec.shape == (16 + len(NAMES),)
    train = np.stack([table.embedding[q] for q in table.question_ids("train")])
    assert np.abs(train.mean(0)).max() < 1e-4                   # standardized on train only


def test_aggregate_mean_and_sample_std_over_seeds():
    from experiments.plot_pareto import aggregate
    rows = [{"method": "ppo", "lam": 1.0, "split": "test", "seed": s, "ret": r, "accuracy": 0.5, "cost": 0.1}
            for s, r in enumerate([0.8, 0.9, 1.0])]
    rows.append({"method": "oracle", "lam": 1.0, "split": "test", "seed": None, "ret": 0.95, "accuracy": 1.0, "cost": 0.0})
    agg = aggregate(rows)
    assert agg[("ppo", 1.0, "test")]["ret"] == pytest.approx(0.9)
    assert agg[("ppo", 1.0, "test")]["ret_std"] == pytest.approx(0.1)   # sample std (ddof=1)
    assert agg[("ppo", 1.0, "test")]["n"] == 3
    assert agg[("oracle", 1.0, "test")]["ret_std"] == 0.0 and agg[("oracle", 1.0, "test")]["n"] == 1
