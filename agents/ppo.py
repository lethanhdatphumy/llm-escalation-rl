"""Stage 7: PPO with action masking, trained on the cached environment."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.cascade_env import CascadeEnv
from experiments.evaluate import Policy, evaluate

NEG = -1e9  # logit given to illegal actions


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Action logits (illegal actions pushed to -1e9) and the state value."""
        h = self.body(obs)
        return self.pi(h).masked_fill(~mask, NEG), self.v(h).squeeze(-1)


def gae(rewards: list[float], values: list[float], gamma: float = 1.0,
        lam: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and return targets for ONE finished episode (no value after the last step)."""
    n = len(rewards)
    adv = np.zeros(n)
    running = 0.0
    for t in reversed(range(n)):
        next_value = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
    return adv, adv + np.array(values)


def ppo_loss(model: ActorCritic, obs: torch.Tensor, mask: torch.Tensor, action: torch.Tensor,
             old_logp: torch.Tensor, adv: torch.Tensor, ret: torch.Tensor, clip: float = 0.2,
             vf_coef: float = 0.5, ent_coef: float = 0.01) -> torch.Tensor:
    """Clipped surrogate + value loss - entropy bonus."""
    logits, value = model(obs, mask)
    dist = torch.distributions.Categorical(logits=logits)
    ratio = torch.exp(dist.log_prob(action) - old_logp)             # new policy / old policy
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    policy_loss = -torch.min(unclipped, clipped).mean()             # pessimistic of the two
    value_loss = F.mse_loss(value, ret)
    return policy_loss + vf_coef * value_loss - ent_coef * dist.entropy().mean()


def collect(env: CascadeEnv, model: ActorCritic, n_episodes: int, rng: random.Random,
            gamma: float, lam: float) -> dict[str, torch.Tensor]:
    """Play n_episodes with the current policy and return one flat batch."""
    keys = ("obs", "mask", "action", "logp", "adv", "ret")
    out: dict[str, list] = {k: [] for k in keys}
    for _ in range(n_episodes):
        obs, info = env.reset(options={"qid": rng.choice(env.qids)})
        ep = {k: [] for k in ("obs", "mask", "action", "logp", "value", "reward")}
        done = False
        while not done:
            mask = info["action_mask"]
            with torch.no_grad():
                logits, value = model(torch.as_tensor(obs, dtype=torch.float32)[None],
                                      torch.as_tensor(mask)[None])
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            next_obs, reward, done, _, info = env.step(int(action.item()))
            ep["obs"].append(obs)
            ep["mask"].append(mask)
            ep["action"].append(int(action.item()))
            ep["logp"].append(float(dist.log_prob(action).item()))
            ep["value"].append(float(value.item()))
            ep["reward"].append(reward)
            obs = next_obs
        adv, ret = gae(ep["reward"], ep["value"], gamma, lam)
        for k in ("obs", "mask", "action", "logp"):
            out[k] += ep[k]
        out["adv"] += adv.tolist()
        out["ret"] += ret.tolist()
    return {
        "obs": torch.as_tensor(np.array(out["obs"]), dtype=torch.float32),
        "mask": torch.as_tensor(np.array(out["mask"]), dtype=torch.bool),
        "action": torch.as_tensor(out["action"], dtype=torch.int64),
        "logp": torch.as_tensor(out["logp"], dtype=torch.float32),
        "adv": torch.as_tensor(out["adv"], dtype=torch.float32),
        "ret": torch.as_tensor(out["ret"], dtype=torch.float32),
    }


def ppo_policy(model: ActorCritic) -> Policy:
    """Greedy: the most likely legal action."""
    def policy(obs: np.ndarray, mask: np.ndarray, qid: str) -> int:
        with torch.no_grad():
            logits, _ = model(torch.as_tensor(obs, dtype=torch.float32)[None],
                              torch.as_tensor(mask)[None])
        return int(torch.argmax(logits, dim=1).item())
    return policy


def train_ppo(env: CascadeEnv, val_env: CascadeEnv, iterations: int = 150,
              episodes_per_iter: int = 64, epochs: int = 4, minibatch: int = 128,
              lr: float = 3e-4, gamma: float = 1.0, gae_lambda: float = 0.95,
              eval_every: int = 10, seed: int = 0, hidden: int = 128) -> ActorCritic:
    """The copy with the best validation return is kept."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = ActorCritic(env.observation_space.shape[0], env.action_space.n, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_ret, best_state = -float("inf"), copy.deepcopy(model.state_dict())
    for it in range(1, iterations + 1):
        batch = collect(env, model, episodes_per_iter, rng, gamma, gae_lambda)
        adv = batch["adv"]
        batch["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(adv)
        for _ in range(epochs):
            order = torch.randperm(n)
            for start in range(0, n, minibatch):
                idx = order[start:start + minibatch]
                loss = ppo_loss(model, batch["obs"][idx], batch["mask"][idx], batch["action"][idx],
                                batch["logp"][idx], batch["adv"][idx], batch["ret"][idx])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        if it % eval_every == 0:
            ret = evaluate(val_env, ppo_policy(model), repeats=2)["all"].ret
            if ret > best_ret:
                best_ret, best_state = ret, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model
