"""Poster figures and results table, generated from results/results.json (mean +- std over seeds).
Usage (from the project root): PYTHONPATH=. python poster/make_figs.py
Writes poster/fig_pareto.png, poster/fig_transfer.png and refreshes the table inside poster/poster.html."""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.plot_pareto import aggregate, load, points

HERE = Path(__file__).parent
AGG = aggregate(load())
N_SEEDS = max(v["n"] for v in AGG.values())

# method -> (label, color, linestyle, linewidth)
STYLE = {
    "always_small": ("Always small", "#9aa0a6", "-", 2),
    "always_medium": ("Always medium", "#6b7280", "-", 2),
    "always_large": ("Always large", "#374151", "-", 2),
    "threshold": ("Threshold", "#d4a017", "-", 2.5),
    "linucb": ("LinUCB", "#1b9e8f", "-", 3),
    "ddqn": ("DDQN", "#e67e22", "-", 3),
    "ppo": ("PPO", "#c8102e", "-", 4.5),
    "oracle": ("Oracle", "#1a2a5e", "--", 3),
}
plt.rcParams.update({"font.family": "serif", "font.size": 22, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1.5})


def pareto(split="test"):
    fig, ax = plt.subplots(figsize=(10, 7.4))
    for m, (label, color, ls, lw) in STYLE.items():
        pts = points(AGG, split, m)
        xs, ys = [v["cost"] for _, v in pts], [v["accuracy"] for _, v in pts]
        if m.startswith("always"):
            ax.scatter(xs[0], ys[0], s=380, marker="s", color=color, label=label, zorder=4, edgecolor="white")
        else:
            ax.plot(xs, ys, ls, marker="o", ms=9, color=color, lw=lw, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Mean cost per question (USD, log scale)")
    ax.set_ylabel("Accuracy (mean over seeds)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=16, loc="lower right", ncol=2, frameon=True, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(HERE / "fig_pareto.png", dpi=200)
    plt.close(fig)


def transfer(split="transfer"):
    fig, ax = plt.subplots(figsize=(10, 6.4))
    for m, (label, color, ls, lw) in STYLE.items():
        pts = points(AGG, split, m)
        xs, mean, std = [l for l, _ in pts], [v["ret"] for _, v in pts], [v["ret_std"] for _, v in pts]
        ax.plot(xs, mean, ls, marker="o", ms=8, color=color, lw=lw, label=label)
        ax.fill_between(xs, [a - b for a, b in zip(mean, std)], [a + b for a, b in zip(mean, std)],
                        color=color, alpha=0.2, linewidth=0)
    ax.set_xscale("log")
    ax.set_ylim(-0.3, 1.0)
    ax.set_xlabel(r"Cost weight $\lambda$ (log scale)")
    ax.set_ylabel("Mean return (mean $\\pm$ std)")
    ax.grid(alpha=0.25)
    ax.text(0.02, 0.04, "Always large drops below the axis\nat large $\\lambda$", transform=ax.transAxes,
            fontsize=16, color="#374151")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=18, frameon=False,
              columnspacing=1.2, handletextpad=0.5)  # below the plot so no line is covered
    fig.tight_layout()
    fig.savefig(HERE / "fig_transfer.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def table_html(split="test", lams=(10.0, 100.0, 1000.0, 3000.0)) -> str:
    rows = [("Always small", "always_small"), ("Always medium", "always_medium"), ("Always large", "always_large"),
            ("Threshold", "threshold"), ("LinUCB", "linucb"), ("DDQN", "ddqn"), ("PPO", "ppo"), ("Oracle", "oracle")]
    head = "<tr><th>Method</th>" + "".join(f"<th>&lambda;={l:g}</th>" if i == 0 else f"<th>{l:g}</th>"
                                           for i, l in enumerate(lams)) + "</tr>"
    body = []
    for label, m in rows:
        cells = []
        for l in lams:
            v = AGG[(m, l, split)]
            text = f"{v['ret']:.3f}".replace("-", "&minus;")
            if v["n"] > 1:
                text += f"<small> &plusmn; {v['ret_std']:.3f}</small>"
            cells.append(f"<td>{text}</td>")
        body.append(f'<tr class="best"><td>{label}</td>' if m == "ppo" else f"<tr><td>{label}</td>")
        body[-1] += "".join(cells) + "</tr>"
    cap = (f"<caption><b>Table 1.</b> Average score on the test questions. Learned agents: mean &plusmn; std "
           f"over {N_SEEDS} runs.</caption>")
    return head + "\n          " + "\n          ".join(body) + "\n          " + cap


def refresh_table() -> None:
    path = HERE / "poster.html"
    html = path.read_text()
    new = f"<!--TABLE-->\n          {table_html()}\n          <!--/TABLE-->"
    if "<!--TABLE-->" in html:
        html = re.sub(r"<!--TABLE-->.*?<!--/TABLE-->", lambda _: new, html, flags=re.S)
    else:  # first run: replace the hand-written table rows
        html = re.sub(r"(<table>\n).*?(\n        </table>)", lambda m: m.group(1) + "          " + new + m.group(2),
                      html, count=1, flags=re.S)
    path.write_text(html)


if __name__ == "__main__":
    pareto()
    transfer()
    refresh_table()
