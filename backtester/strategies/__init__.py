"""Strategy registry."""

from __future__ import annotations

from backtester.strategies.base import Strategy
from backtester.strategies.chandelier_exit import ChandelierExitStrategy
from backtester.strategies.sma_crossover import SMACrossoverStrategy

STRATEGY_REGISTRY: dict[str, Strategy] = {
    "chandelier": ChandelierExitStrategy(),
    "sma_crossover": SMACrossoverStrategy(),
}


def get_strategy(strategy_id: str) -> Strategy:
    """Retrieve a registered strategy by ID."""
    key = strategy_id.lower().strip()
    if key not in STRATEGY_REGISTRY:
        available = ", ".join(sorted(STRATEGY_REGISTRY))
        raise ValueError(f"Unknown strategy '{strategy_id}'. Available: {available}")
    return STRATEGY_REGISTRY[key]
