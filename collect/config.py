import tomllib
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parent.parent  # make sure it's the root of project structure
DEFAULT_CONFIG = ROOT / "config.toml"


def load_raw(path: Path | str = DEFAULT_CONFIG) -> dict:
    """
    :param path: Path to the config file, or a string representing the path. Defaults to DEFAULT_CONFIG.
    :return: A dictionary containing the parsed configuration from the TOML file. Using dict allows for easy access
     to configuration values using keys.
    """
    with open(path, "rb") as f:
        return tomllib.load(f)


@dataclass(frozen=True)  # make the dataclass immutable, locking the values after initialization
class Tier:
    """
    Represents a tier its associated attributes.
    """
    name: str
    model: str
    backend: str               # "ollama" (local) or "gemini" (API)
    price_in: float            # USD per 1M input tokens (proxy price)
    price_out: float           # USD per 1M output tokens (proxy price)
    rpm: int | None = None     # requests/minute limit; None = no limit
    tpm: int | None = None     # tokens/minute limit; None = no limit
    rpd: int | None = None     # requests/day limit; None = no limit


@dataclass(frozen=True)
class Config:
    seed: int
    max_retries_per_tier: int  # K
    samples_per_pair: int
    gsm8k_n: int
    arc_n: int
    mmlu_n: int
    split: tuple[float, float, float]  # train / val / test
    tiers: tuple[Tier, ...]  # tuple of Tier instances representing different tiers in the configuration
    temperature: float
    max_output_tokens: int


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    raw = load_raw(path)
    cfg = Config(
        seed=raw["seed"],
        max_retries_per_tier=raw["retry"]["max_retries_per_tier"],
        samples_per_pair=raw["retry"]["samples_per_pair"],
        gsm8k_n=raw["data"]["gsm8k_n"],
        arc_n=raw["data"]["arc_n"],
        mmlu_n=raw["data"]["mmlu_n"],
        split=tuple(raw["data"]["split"]),
        tiers=tuple(Tier(**t) for t in raw["tiers"]),
        temperature=raw["generation"]["temperature"],
        max_output_tokens=raw["generation"]["max_output_tokens"],
    )
    validate(cfg)
    return cfg


def request_cost(tier: Tier, n_in: int, n_out: int) -> float:
    """Dollar cost of one request: (N_in * P_in + N_out * P_out) / 1e6."""
    return (n_in * tier.price_in + n_out * tier.price_out) / 1e6


def validate(cfg: Config) -> None:
    """Fail early on config mistakes that would break the cache or the env."""
    if len(cfg.tiers) < 2:
        raise ValueError("need at least 2 tiers to have anything to escalate to")
    if cfg.samples_per_pair < 1 + cfg.max_retries_per_tier:
        raise ValueError("samples_per_pair must be >= 1 + max_retries_per_tier")
    if abs(sum(cfg.split) - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    for t in cfg.tiers:
        if t.backend not in ("ollama", "gemini"):
            raise ValueError(f"unknown backend for tier {t.name}: {t.backend}")
        if t.backend == "gemini" and (t.rpm is None or t.rpd is None):
            raise ValueError(f"tier {t.name} needs rpm and rpd for rate limiting")
    prices = [t.price_out for t in cfg.tiers]
    if prices != sorted(prices):
        raise ValueError("tiers must be ordered cheapest -> strongest")
