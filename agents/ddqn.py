"""Stage 6: Double DQN with action masking, trained on the cached environment."""
from __future__ import annotations

import copy
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.cascade_env import CascadeEnv
from experiments.evaluate import Policy, evaluate


def make_net(obs_dim: int, n_actions: int, hidden: int = 128) -> nn.Module:
    return nn.Sequential(
        nn.Linear(obs_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, n_actions),
    )


def td_target(reward: torch.Tensor, next_q_online: torch.Tensor, next_q_target: torch.Tensor,
              next_mask: torch.Tensor, done: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Double DQN target: the ONLINE net picks the best legal next action, the TARGET net scores it.
    (Plain DQN takes the max of the target net, which overestimates under noisy rewards.)
    Just the reward when the episode ended. next_*: (B, A); next_mask: (B, A) bool. Every row
    has a legal action after the first call, so the argmax is over finite values."""
    best_action = next_q_online.masked_fill(~next_mask, float("-inf")).argmax(dim=1, keepdim=True)
    best_next = next_q_target.gather(1, best_action).squeeze(1)
    return reward + gamma * (1.0 - done) * best_next


def train_step(q_net: nn.Module, target_net: nn.Module, optimizer: torch.optim.Optimizer,
               batch: tuple[torch.Tensor, ...], gamma: float = 1.0) -> float:
    """One gradient step on a replay batch. Returns the loss."""
    obs, action, reward, next_obs, next_mask, done = batch
    q_taken = q_net(obs).gather(1, action[:, None]).squeeze(1)  # Q(s, a) of the action actually taken
    with torch.no_grad():
        target = td_target(reward, q_net(next_obs), target_net(next_obs), next_mask, done, gamma)
    loss = F.smooth_l1_loss(q_taken, target)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
    optimizer.step()
    return float(loss.item())


class Replay:
    def __init__(self, capacity: int, rng: random.Random):
        self.items: deque = deque(maxlen=capacity)
        self.rng = rng

    def __len__(self) -> int:
        return len(self.items)

    def add(self, obs, action, reward, next_obs, next_mask, done) -> None:
        self.items.append((obs, action, reward, next_obs, next_mask, done))

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        rows = self.rng.sample(list(self.items), batch_size)
        obs, action, reward, next_obs, next_mask, done = zip(*rows)
        return (torch.as_tensor(np.array(obs), dtype=torch.float32),
                torch.as_tensor(action, dtype=torch.int64),
                torch.as_tensor(reward, dtype=torch.float32),
                torch.as_tensor(np.array(next_obs), dtype=torch.float32),
                torch.as_tensor(np.array(next_mask), dtype=torch.bool),
                torch.as_tensor(done, dtype=torch.float32))


def greedy_action(q_net: nn.Module, obs: np.ndarray, mask: np.ndarray) -> int:
    with torch.no_grad():
        q = q_net(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy().copy()
    q[~mask] = -np.inf
    return int(np.argmax(q))


def ddqn_policy(q_net: nn.Module) -> Policy:
    def policy(obs: np.ndarray, mask: np.ndarray, qid: str) -> int:
        return greedy_action(q_net, obs, mask)
    return policy


def train_ddqn(env: CascadeEnv, val_env: CascadeEnv, episodes: int = 4000, lr: float = 1e-3,
              gamma: float = 1.0, batch_size: int = 64, buffer: int = 50_000, warmup: int = 500,
              sync_every: int = 200, eval_every: int = 400, seed: int = 0,
              hidden: int = 128) -> nn.Module:
    """Epsilon-greedy over legal actions; the copy with the best validation return is kept."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n
    q_net, target_net = make_net(obs_dim, n_actions, hidden), make_net(obs_dim, n_actions, hidden)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    replay = Replay(buffer, rng)
    best_ret, best_state, steps = -float("inf"), copy.deepcopy(q_net.state_dict()), 0
    for ep in range(1, episodes + 1):
        eps = max(0.05, 1.0 - ep / (0.6 * episodes))  # explore a lot early, then mostly exploit
        obs, info = env.reset(options={"qid": rng.choice(env.qids)})
        done = False
        while not done:
            mask = info["action_mask"]
            if rng.random() < eps:
                legal = np.flatnonzero(mask)
                action = int(legal[rng.randrange(len(legal))])
            else:
                action = greedy_action(q_net, obs, mask)
            next_obs, reward, done, _, info = env.step(action)
            replay.add(obs, action, reward, next_obs, info["action_mask"], float(done))
            obs = next_obs
            steps += 1
            if len(replay) >= warmup:
                train_step(q_net, target_net, optimizer, replay.sample(batch_size), gamma)
            if steps % sync_every == 0:
                target_net.load_state_dict(q_net.state_dict())
        if ep % eval_every == 0:
            ret = evaluate(val_env, ddqn_policy(q_net), repeats=2)["all"].ret
            if ret > best_ret:
                best_ret, best_state = ret, copy.deepcopy(q_net.state_dict())
    q_net.load_state_dict(best_state)
    return q_net
