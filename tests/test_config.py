"""Stage 1 tests: config loading, cost formula, validation."""
from dataclasses import replace

import pytest

from collect.config import Tier, load_config, request_cost, validate


def test_load_config_reads_the_project_file():
    cfg = load_config()
    assert cfg.seed == 42 and len(cfg.tiers) == 3
    assert abs(sum(cfg.split) - 1.0) < 1e-9
    assert cfg.samples_per_pair >= 1 + cfg.max_retries_per_tier
    prices = [t.price_out for t in cfg.tiers]
    assert prices == sorted(prices)


def test_request_cost_formula():
    tier = Tier("t", "m", "ollama", price_in=1.0, price_out=2.0)
    assert request_cost(tier, 1_000_000, 500_000) == pytest.approx(2.0)  # 1.0 + 1.0
    assert request_cost(tier, 0, 0) == 0.0


@pytest.mark.parametrize("change", [
    lambda c: replace(c, samples_per_pair=c.max_retries_per_tier),   # too few samples for the retries
    lambda c: replace(c, split=(0.5, 0.5, 0.5)),                     # fractions do not sum to 1
    lambda c: replace(c, tiers=c.tiers[:1]),                         # nothing to escalate to
    lambda c: replace(c, tiers=tuple(reversed(c.tiers))),            # not ordered cheapest first
    lambda c: replace(c, tiers=(replace(c.tiers[0], backend="carrier-pigeon"),) + c.tiers[1:]),
    lambda c: replace(c, tiers=c.tiers[:2] + (replace(c.tiers[2], rpm=None),)),  # gemini needs rpm
])
def test_validate_rejects_bad_configs(change):
    with pytest.raises(ValueError):
        validate(change(load_config()))
