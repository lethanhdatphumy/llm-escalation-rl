"""Stage 5: Pareto plots (accuracy vs cost) and return-vs-lambda plots from results/results.json."""
from __future__ import annotations

import json
from statistics import fmean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.sweep import FINAL_SPLITS, OUT_DIR

ORDER = ["always_small", "always_medium", "always_large", "threshold", "threshold_by_dataset",
         "linucb", "ddqn", "ppo", "oracle"]
FIXED = {"always_small", "always_medium", "always_large"}


def load() -> list[dict]:
    return json.loads((OUT_DIR / "results.json").read_text())


def aggregate(rows: list[dict]) -> dict[tuple[str, float, str], dict]:
    """(method, lam, split) -> mean and sample std (ddof=1) over seeds of ret/accuracy/cost.
    Methods without seeds (rules, oracle, direct tiers) have one row, so std is 0 and n is 1."""
    groups: dict[tuple[str, float, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["method"], r["lam"], r["split"]), []).append(r)
    out = {}
    for key, rs in groups.items():
        agg = {"n": len(rs)}
        for field in ("ret", "accuracy", "cost"):
            vals = [r[field] for r in rs]
            agg[field] = fmean(vals)
            agg[field + "_std"] = stdev(vals) if len(vals) > 1 else 0.0
        out[key] = agg
    return out


def points(agg: dict, split: str, method: str) -> list[tuple[float, dict]]:
    """[(lam, aggregate)] for one method on one split, sorted by lambda."""
    return sorted((lam, v) for (m, lam, sp), v in agg.items() if m == method and sp == split)


def pareto(agg: dict, split: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors = plt.get_cmap("tab10")
    for i, method in enumerate(ORDER):
        pts = points(agg, split, method)
        if not pts:
            continue
        xs, ys = [v["cost"] for _, v in pts], [v["accuracy"] for _, v in pts]
        if method in FIXED:  # one point per tier (the lambda does not change them)
            ax.scatter(xs[:1], ys[:1], s=90, marker="s", color=colors(i), label=method, zorder=3)
        else:
            style = "--" if method == "oracle" else "-"
            ax.plot(xs, ys, style, marker="o", ms=4, color=colors(i), label=method)
    ax.set_xscale("log")
    ax.set_xlabel("mean cost per question (USD, proxy prices, log scale)")
    ax.set_ylabel("accuracy (mean over seeds)")
    ax.set_title(f"Accuracy vs cost ({split}); each curve sweeps lambda")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"pareto_{split}.png", dpi=150)
    plt.close(fig)


def return_vs_lambda(agg: dict, split: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors = plt.get_cmap("tab10")
    for i, method in enumerate(ORDER):
        pts = points(agg, split, method)
        if not pts:
            continue
        xs = [lam for lam, _ in pts]
        mean, std = [v["ret"] for _, v in pts], [v["ret_std"] for _, v in pts]
        ax.plot(xs, mean, "--" if method == "oracle" else "-", marker="o", ms=4, color=colors(i), label=method)
        ax.fill_between(xs, [m - s for m, s in zip(mean, std)], [m + s for m, s in zip(mean, std)],
                        color=colors(i), alpha=0.18, linewidth=0)
    ax.set_xscale("log")
    ax.set_ylim(-0.1, 1.02)  # always_large falls far below this at high lambda (see results.json)
    ax.set_xlabel("lambda (cost weight)")
    ax.set_ylabel("mean return  (accuracy - lambda * cost)")
    ax.set_title(f"Return vs lambda ({split}; mean +- std over seeds; axis cut at -0.1)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"return_{split}.png", dpi=150)
    plt.close(fig)


def print_table(agg: dict, split: str) -> None:
    lams = sorted({lam for (_, lam, sp) in agg if sp == split})
    print(f"\nmean return on {split} (mean +- std over seeds; rules and oracle have one run)")
    print(f"{'method':22}" + "".join(f"{lam:>15g}" for lam in lams))
    for method in ORDER:
        cells = []
        for lam in lams:
            v = agg.get((method, lam, split))
            cells.append("" if v is None else f"{v['ret']:.3f}" + (f" ± {v['ret_std']:.3f}" if v["n"] > 1 else ""))
        if any(cells):
            print(f"{method:22}" + "".join(f"{c:>15}" for c in cells))


def main() -> None:
    agg = aggregate(load())
    for split in FINAL_SPLITS:
        pareto(agg, split)
        return_vs_lambda(agg, split)
        print_table(agg, split)
    print(f"\nplots saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
