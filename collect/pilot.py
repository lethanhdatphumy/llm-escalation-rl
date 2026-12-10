"""Pilot: a small mixed question set x every tier x 1 sample. Prints accuracy and cost per tier."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from collect.config import ROOT, Config, load_config, request_cost
from collect.load_data import load_arc, load_gsm8k
from collect.run_collect import collect

PILOT_PATH = ROOT / "data" / "pilot.jsonl"  # separate from the real cache


def read_records(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def report(cfg: Config, records: list[dict]) -> None:
    by_tier = defaultdict(list)
    for r in records:
        by_tier[r["tier"]].append(r)

    print(f"\n{'tier':8}{'n':>4}{'acc':>7}{'no-ans':>8}{'cut-off':>9}"
          f"{'avg_in':>8}{'avg_out':>9}{'$/call':>11}")
    for ti, tier in enumerate(cfg.tiers):
        rs = by_tier.get(ti, [])
        if not rs:
            print(f"{tier.name:8} no data yet")
            continue
        n = len(rs)
        acc = sum(r["correct"] for r in rs) / n
        no_ans = sum(r["answer"] is None for r in rs) / n
        cut = sum(r["n_out"] >= cfg.max_output_tokens for r in rs) / n
        avg_in = sum(r["n_in"] for r in rs) / n
        avg_out = sum(r["n_out"] for r in rs) / n
        cost = sum(request_cost(tier, r["n_in"], r["n_out"]) for r in rs) / n
        print(f"{tier.name:8}{n:>4}{acc:>7.0%}{no_ans:>8.0%}{cut:>9.0%}"
              f"{avg_in:>8.0f}{avg_out:>9.0f}{cost:>11.6f}")

    # Does escalating actually help? Compare consecutive tiers on the same questions.
    ok = {(r["qid"], r["tier"]): r["correct"] for r in records}
    qids = {r["qid"] for r in records}
    print()
    for ti in range(len(cfg.tiers) - 1):
        both = [q for q in qids if (q, ti) in ok and (q, ti + 1) in ok]
        if not both:
            continue
        fixed = sum(1 for q in both if not ok[(q, ti)] and ok[(q, ti + 1)])
        broke = sum(1 for q in both if ok[(q, ti)] and not ok[(q, ti + 1)])
        print(f"{cfg.tiers[ti].name} -> {cfg.tiers[ti + 1].name}: escalating fixes {fixed}, "
              f"breaks {broke}, out of {len(both)} questions")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the pilot and print the report.")
    parser.add_argument("--tiers", type=int, nargs="+", help="tier indices (default: all)")
    parser.add_argument("--per-dataset", type=int, default=25, help="questions from each of GSM8K, ARC")
    args = parser.parse_args()

    cfg = load_config()
    tiers = args.tiers if args.tiers else list(range(len(cfg.tiers)))
    questions = load_gsm8k(args.per_dataset, cfg.seed) + load_arc(args.per_dataset, cfg.seed)
    collect(cfg, questions, tiers, 1, path=PILOT_PATH)
    if PILOT_PATH.exists():
        report(cfg, read_records(PILOT_PATH))


if __name__ == "__main__":
    main()