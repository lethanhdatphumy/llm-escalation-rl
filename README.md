# Learning When to Escalate: RL for Cost-Aware LLM Cascades

Thanh Dat Le, Khoury College of Computer Sciences, Northeastern University · le.thanhd@northeastern.edu

Repository: https://github.com/lethanhdatphumy/llm-escalation-rl

Course project (Reinforcement Learning, Khoury College, Northeastern University).

An agent answers each question with a three-tier cascade of Gemma models and decides, step by step, whether to
**STOP** (return the majority answer so far), **RETRY** (sample the same model again, at most 2 times) or
**ESCALATE** (move to the next model). In the free-start setting it also picks the first tier.
Reward per episode: `1[final answer correct] - λ · cost`.

| Tier | Model | Proxy price (USD / 1M tokens, in / out) |
|---|---|---|
| small | Gemma 3 1B (Ollama) | 0.05 / 0.20 |
| medium | Gemma 3 4B (Ollama) | 0.20 / 0.80 |
| large | Gemma 4 26B-A4B (Ollama on Colab) | 1.30 / 5.20 |

Prices are proxies set by total parameter count, not a real bill.

## Data

- 750 GSM8K + 750 ARC-Challenge questions, split by question into train 1,050 / val 224 / test 226.
- 300 MMLU questions, held out for transfer only.
- `data/cache.jsonl`: 4 cached responses per (question, tier) = 21,600 responses. Training replays this cache, so no
  model calls are needed after collection.
- `data/embeddings.npy`: one frozen `all-MiniLM-L6-v2` vector (384-d) per question.

## Results (test, mean return; learned methods: mean ± std over 5 seeds)

| Method | λ=10 | λ=100 | λ=1000 | λ=3000 |
|---|---|---|---|---|
| Always small | .447 | .443 | .411 | .340 |
| Always medium | .804 | .789 | .637 | .299 |
| Always large | .951 | .812 | −.574 | −3.654 |
| Threshold | .683 | .627 | .377 | .230 |
| LinUCB | .913 ± .018 | .787 ± .012 | .608 ± .025 | .346 ± .010 |
| Double DQN | .929 ± .012 | .783 ± .021 | .594 ± .017 | .334 ± .018 |
| PPO | .948 ± .002 | .811 ± .015 | .637 ± .000 | .390 ± .012 |
| Oracle (reads labels) | .976 | .933 | .736 | .549 |

The report is `report/report.pdf` and the poster is `poster/poster.pdf`.

## Layout

```
collect/      data loading, answer parsing, model clients, response collection, splits, embeddings, features
env/          ResponseTable (cache + embeddings) and the Gymnasium CascadeEnv
agents/       baselines (fixed, threshold), oracle, LinUCB, Double DQN, PPO
experiments/  evaluation, λ sweep, plots, capacity check, voting gain, embedding probe
tests/        pytest suite
colab/        notebook used to collect the large-tier responses
results/      sweep outputs (results.json) and earlier runs kept for comparison
poster/       poster.pdf and the script that draws its figures
report/       report.pdf
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. pytest -q
PYTHONPATH=. python -m experiments.sweep --seeds 5        # writes results/results.json
PYTHONPATH=. python -m experiments.plot_pareto            # tables and plots
PYTHONPATH=. python -m experiments.voting_gain            # gain from majority-of-3 (RETRY)
PYTHONPATH=. python -m experiments.embedding_probe        # how well the embedding predicts correctness
```

Collecting new responses needs Ollama with the models in `config.toml` (see `collect/run_collect.py` and the Colab
notebook); the cache in `data/` makes this step optional.

## LLM usage

See `LLM_USAGE.md` for which parts of the code were generated with Claude Code.
