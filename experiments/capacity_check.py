"""Does a bigger network and longer training help? Compares the sweep's DQN/PPO (hidden 128, 8000 episodes /
300 iterations) with hidden 512 and 3x the training, at a few lambdas. Tuned on val, reported on test.
Usage: python -m experiments.capacity_check   (writes results/capacity_check.json)"""
from __future__ import annotations

import json
import time

from agents.ddqn import ddqn_policy, train_ddqn
from agents.ppo import ppo_policy, train_ppo
from collect.config import ROOT, load_config
from env.cascade_env import CascadeEnv
from env.table import ResponseTable
from experiments.evaluate import evaluate

LAMBDAS = [100.0, 3000.0]
SEEDS = [0, 1, 2]
HIDDEN, SCALE = 512, 3


def main() -> None:
    table = ResponseTable(load_config())
    out = []
    for lam in LAMBDAS:
        envs = {s: CascadeEnv(table, s, lam, free_start=True) for s in ("train", "val", "test", "transfer")}
        for algo in ("ddqn", "ppo"):
            t0 = time.time()
            for seed in SEEDS:
                if algo == "ddqn":
                    model = train_ddqn(envs["train"], envs["val"], episodes=8000 * SCALE, eval_every=400 * SCALE,
                                      seed=seed, hidden=HIDDEN)
                    pol = ddqn_policy(model)
                else:
                    model = train_ppo(envs["train"], envs["val"], iterations=300 * SCALE, eval_every=10 * SCALE,
                                      seed=seed, hidden=HIDDEN)
                    pol = ppo_policy(model)
                row = {"algo": algo, "lam": lam, "seed": seed,
                       **{f"{s}_ret": evaluate(envs[s], pol, repeats=10)["all"].ret for s in ("val", "test", "transfer")}}
                out.append(row)
                print(row, flush=True)
            print(f"  {algo} lambda={lam} done in {time.time() - t0:.0f}s", flush=True)
            (ROOT / "results" / "capacity_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
