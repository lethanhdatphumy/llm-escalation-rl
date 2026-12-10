"""Collect model replies into data/cache.jsonl. Resumable: safe to stop and rerun."""
from __future__ import annotations

import argparse
from pathlib import Path

from collect.answers import extract_answer, is_correct
from collect.cache import CACHE_PATH, Record, append_record, load_done_keys
from collect.clients import Reply, generate_gemini, generate_ollama
from collect.config import Config, Tier, load_config
from collect.limits import DailyLimitReached, GaveUp, RateLimiter, call_with_backoff
from collect.load_data import Question, build_prompt, load_arc, load_gsm8k, load_mmlu


def load_questions(cfg: Config) -> list[Question]:
    return (load_gsm8k(cfg.gsm8k_n, cfg.seed)
            + load_arc(cfg.arc_n, cfg.seed)
            + load_mmlu(cfg.mmlu_n, cfg.seed))


def generate(tier: Tier, prompt: str, cfg: Config) -> Reply:
    fn = generate_ollama if tier.backend == "ollama" else generate_gemini
    return fn(tier.model, prompt, cfg.temperature, cfg.max_output_tokens)


def make_record(q: Question, tier_idx: int, tier: Tier, sample_idx: int,
                reply: Reply, cfg: Config) -> Record:
    answer = extract_answer(reply.text, q.kind)
    return Record(q.qid, tier_idx, sample_idx, reply.text, answer,
                  is_correct(answer, q.gold, q.kind),
                  reply.n_in, reply.n_out, tier.model, cfg.temperature)


def collect(cfg: Config, questions: list[Question], tier_indices: list[int],
            n_samples: int, path: Path = CACHE_PATH, max_fails: int = 5) -> None:
    done = load_done_keys(path)
    limiters = {ti: RateLimiter(cfg.tiers[ti].rpm, cfg.tiers[ti].rpd) for ti in tier_indices}
    fails = {ti: 0 for ti in tier_indices}
    stopped: set[int] = set()
    n_new = 0
    for s in range(n_samples):          # sample-major: every question gets sample 0 first
        for ti in tier_indices:
            tier = cfg.tiers[ti]
            for q in questions:
                if ti in stopped:
                    break
                if (q.qid, ti, s) in done:
                    continue
                try:
                    reply = call_with_backoff(generate, tier, build_prompt(q), cfg,
                                              limiter=limiters[ti])
                except DailyLimitReached as err:
                    print(f"[{tier.name}] daily limit reached: {err}")
                    stopped.add(ti)
                    continue
                except GaveUp as err:
                    fails[ti] += 1
                    print(f"[{tier.name}] gave up on {q.qid} sample {s}: {err}")
                    if fails[ti] >= max_fails:
                        print(f"[{tier.name}] too many failures; skipping this tier for now")
                        stopped.add(ti)
                    continue
                fails[ti] = 0
                append_record(make_record(q, ti, tier, s, reply, cfg), path)
                done.add((q.qid, ti, s))
                n_new += 1
                if n_new % 25 == 0:
                    print(f"{n_new} new samples saved (last: {tier.name} {q.qid} sample {s})")
    print(f"done: {n_new} new samples saved")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect cached model replies.")
    parser.add_argument("--tiers", type=int, nargs="+", help="tier indices, e.g. 0 1 (default: all)")
    parser.add_argument("--samples", type=int, help="samples per pair (default: from config)")
    args = parser.parse_args()
    cfg = load_config()
    tiers = args.tiers if args.tiers else list(range(len(cfg.tiers)))
    n_samples = args.samples if args.samples else cfg.samples_per_pair
    collect(cfg, load_questions(cfg), tiers, n_samples)


if __name__ == "__main__":
    main()