"""Stage 5: for each lambda, tune the rule-based methods on val, train every learned method on several
seeds, and report test and transfer. Learned methods are NOT filtered by seed: every seed is reported
and the plots/tables show mean +- std over seeds (see plot_pareto.aggregate).

Results go to results/results.json (rewritten after every lambda, so a stop loses little).
Usage: python -m experiments.sweep [--lambdas 10 100 1000] [--seeds 5] [--skip ddqn ppo] [--out file.json]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from statistics import fmean

from agents.baselines import N_TIERS, fixed, threshold, threshold_by_dataset
from agents.ddqn import ddqn_policy, train_ddqn
from agents.linucb import linucb_policy, train_linucb
from agents.oracle import oracle
from agents.ppo import ppo_policy, train_ppo
from collect.config import ROOT, load_config
from env.cascade_env import CascadeEnv
from env.table import ResponseTable
from experiments.evaluate import Policy, evaluate

LAMBDAS = [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
TAUS = [0.4, 0.6, 0.8, 1.0]
N_SEEDS = 5
TIER_NAMES = ["small", "medium", "large"]
OUT_DIR = ROOT / "results"
FINAL_SPLITS = ("test", "transfer")
CONTEXT = "embedding"  # "compact" = 16 PCA + 8 hand features (tried: no clear gain, see results/compact_context)
FREE_START = True  # the agent picks the first tier; False reproduces the forced small-tier start


def best_on_val(candidates: dict[str, Policy], val_env: CascadeEnv) -> tuple[str, Policy]:
    """Pick the candidate with the highest validation return."""
    scored = {name: evaluate(val_env, pol)["all"].ret for name, pol in candidates.items()}
    name = max(scored, key=scored.get)
    return name, candidates[name]


def direct_tier(table: ResponseTable, split: str, tier: int, lam: float) -> dict:
    """Ask only this tier, once, with no climb: the fair 'always use this model' baseline.
    Computed straight from the cache (expected values over the cached samples)."""
    by_src: dict[str, list[tuple[float, float]]] = {}
    for qid in table.question_ids(split):
        samples = table.draws(qid, tier)
        by_src.setdefault(qid.split("-")[0], []).append(
            (fmean(float(s.correct) for s in samples), fmean(s.cost for s in samples)))
    rows = [r for v in by_src.values() for r in v]
    acc, cost = fmean(r[0] for r in rows), fmean(r[1] for r in rows)
    share = tuple(1.0 if t == tier else 0.0 for t in range(N_TIERS))
    return {"n": len(rows), "accuracy": acc, "cost": cost, "ret": acc - lam * cost,
            "tier_share": share, "by_dataset": {s: fmean(r[0] for r in v) for s, v in by_src.items()}}


def report(env: CascadeEnv, policy: Policy, repeats: int = 10) -> dict:
    res = evaluate(env, policy, repeats=repeats)
    out = asdict(res["all"])
    out["by_dataset"] = {k: v.accuracy for k, v in res.items() if k != "all"}
    return out


def run_lambda(table: ResponseTable, lam: float, skip: set[str], n_seeds: int) -> list[dict]:
    envs = {s: CascadeEnv(table, s, lam, free_start=FREE_START) for s in ("train", "val", *FINAL_SPLITS)}
    val_env, train_env = envs["val"], envs["train"]
    rows: list[dict] = []

    def add(method: str, setting: str, seed: int | None, pol: Policy) -> None:
        for split in FINAL_SPLITS:
            rows.append({"method": method, "lam": lam, "split": split, "seed": seed, "setting": setting,
                         **report(envs[split], pol)})

    # Rules tuned on val (deterministic: no seed).
    thr = {f"tau={tau},n={n}": threshold(tau, n) for n in (2, 3) for tau in TAUS}
    name, pol = best_on_val(thr, val_env)
    add("threshold", name, None, pol)
    tau_g, n_g = float(name.split(",")[0][4:]), int(name.split("n=")[1])
    per_ds = {f"gsm8k={tg},arc={ta},n={n_g}": threshold_by_dataset({"gsm8k": tg, "arc": ta}, tau_g, n_g)
              for tg in TAUS for ta in TAUS}
    name, pol = best_on_val(per_ds, val_env)
    add("threshold_by_dataset", name, None, pol)
    add("oracle", "reads labels", None, oracle(table, lam, climb=not FREE_START))
    for tier in range(N_TIERS):  # evaluated exactly like the agents (same env, same sampling), so comparable
        add(f"always_{TIER_NAMES[tier]}", "fixed(tier, 0), start there", None, fixed(tier, 0))

    # Learned methods: one run per seed, all reported. (Each run keeps its own best-on-val checkpoint.)
    for seed in range(n_seeds):
        t0 = time.time()
        bandits = {f"alpha={a},reg={r}": linucb_policy(train_linucb(train_env, a, epochs=10, reg=r, seed=seed))
                   for a in (0.05, 0.3) for r in (0.1, 1.0)}
        name, pol = best_on_val(bandits, val_env)
        add("linucb", name, seed, pol)
        if "ddqn" not in skip:
            add("ddqn", "episodes=8000", seed, ddqn_policy(train_ddqn(train_env, val_env, episodes=8000, seed=seed)))
        if "ppo" not in skip:
            add("ppo", "iterations=300", seed, ppo_policy(train_ppo(train_env, val_env, iterations=300, seed=seed)))
        print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambdas", type=float, nargs="+", default=LAMBDAS)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--skip", nargs="*", default=[], choices=["ddqn", "ppo"])
    ap.add_argument("--out", default="results.json", help="file name inside results/ (parallel runs write parts)")
    args = ap.parse_args()
    table = ResponseTable(load_config(), context=CONTEXT)
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / args.out
    rows: list[dict] = []
    for lam in args.lambdas:
        t0 = time.time()
        rows += run_lambda(table, lam, set(args.skip), args.seeds)
        path.write_text(json.dumps(rows, indent=1))
        print(f"lambda={lam}: done in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
