"""Simple Moving Average (SMA) Crossover strategy for multi-strategy demonstration."""

from __future__ import annotations

from typing import Any

import pandas as pd

from backtester.models import ParamSpec, StrategyPreset
from backtester.strategies.base import Strategy, risk_param_specs


class SMACrossoverStrategy(Strategy):
    """Trend-following strategy comparing a fast and slow Simple Moving Average."""

    @property
    def id(self) -> str:
        return "sma_crossover"

    @property
    def name(self) -> str:
        return "SMA Crossover"

    @property
    def description(self) -> str:
        return (
            "Buys when the fast moving average crosses above the slow moving average, "
            "and exits (or shorts) when it crosses below."
        )

    def param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="fast_period",
                label="Fast SMA Period",
                type="int",
                default=20,
                min_val=3,
                max_val=100,
                step=1,
                tooltip="Short-term moving average window.",
            ),
            ParamSpec(
                name="slow_period",
                label="Slow SMA Period",
                type="int",
                default=50,
                min_val=10,
                max_val=300,
                step=5,
                tooltip="Long-term moving average window.",
            ),
            ParamSpec(
                name="mode",
                label="Trade Direction",
                type="select",
                default="Long Only",
                options=["Long Only", "Long / Short"],
                tooltip="Long Only buys golden crosses. Long / Short also shorts death crosses.",
            ),
            *risk_param_specs(),
        ]

    def presets(self) -> list[StrategyPreset]:
        return [
            StrategyPreset(
                name="Swing (20 / 50)",
                description="Standard medium-term trend crossover.",
                params={"fast_period": 20, "slow_period": 50, "mode": "Long Only"},
            ),
            StrategyPreset(
                name="Golden Cross (50 / 200)",
                description="Classic long-term bull/bear regime filter.",
                params={"fast_period": 50, "slow_period": 200, "mode": "Long Only"},
            ),
        ]

    def overlay_columns(self) -> list[str]:
        return ["sma_fast", "sma_slow"]

    def generate_signals(self, df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
        cfg = {**self.default_params(), **(params or {})}
        fast = int(cfg["fast_period"])
        slow = int(cfg["slow_period"])
        mode = str(cfg["mode"])

        out = df.copy()
        out["sma_fast"] = out["close"].rolling(window=fast, min_periods=fast).mean()
        out["sma_slow"] = out["close"].rolling(window=slow, min_periods=slow).mean()

        valid = out["sma_fast"].notna() & out["sma_slow"].notna()
        bullish = valid & (out["sma_fast"] > out["sma_slow"])
        bearish = valid & (out["sma_fast"] <= out["sma_slow"])

        out["signal"] = 0
        out.loc[bullish, "signal"] = 1
        if mode == "Long / Short":
            out.loc[bearish, "signal"] = -1
        return out
