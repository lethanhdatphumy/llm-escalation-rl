"""Append-only JSONL cache of model replies. One line per sample; resumable by key."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from collect.config import ROOT

CACHE_PATH = ROOT / "data" / "cache.jsonl"


@dataclass(frozen=True)
class Record:
    qid: str                 # e.g. "gsm8k-17"
    tier: int                # index into cfg.tiers
    sample_idx: int          # 0 .. samples_per_pair-1
    response: str            # raw model text (so answers can be re-extracted later)
    answer: str | None       # normalized extracted answer, or None
    correct: bool            # used only for the terminal reward, never in observations
    n_in: int                # input tokens
    n_out: int               # output tokens (thinking tokens included, if any)
    model: str               # model name that produced it
    temperature: float


def load_done_keys(path: Path = CACHE_PATH) -> set[tuple[str, int, int]]:
    """Keys (qid, tier, sample_idx) already saved, so a restart skips them."""
    done: set[tuple[str, int, int]] = set()
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a half-written line from a crash
            done.add((r["qid"], r["tier"], r["sample_idx"]))
    return done


def append_record(rec: Record, path: Path = CACHE_PATH) -> None:
    """Write one record as one line and force it to disk before returning."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())