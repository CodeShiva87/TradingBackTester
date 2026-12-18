"""Chandelier Exit trend-following strategy."""

from __future__ import annotations

from typing import Any

import pandas as pd

from backtester.indicators.volatility import compute_chandelier_exit
from backtester.models import ParamSpec, StrategyPreset
from backtester.strategies.base import Strategy, risk_param_specs


class ChandelierExitStrategy(Strategy):
    """ATR-based trailing stop strategy that rides trends and exits on volatility reversals."""

    @property
    def id(self) -> str:
        return "chandelier"

    @property
    def name(self) -> str:
        return "Chandelier Exit"

    @property
    def description(self) -> str:
        return (
            "Follows strong trends using an ATR trailing stop hung from the recent high/low. "
            "Stays in winning trends longer and exits when price reverses beyond the volatility band."
        )

    def param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="atr_period",
                label="ATR Lookback Period",
                type="int",
                default=22,
                min_val=5,
                max_val=100,
                step=1,
                tooltip="Number of bars used to measure recent highs/lows and average volatility (ATR).",
            ),
            ParamSpec(
                name="atr_multiplier",
                label="ATR Multiplier",
                type="float",
                default=3.0,
                min_val=0.5,
                max_val=8.0,
                step=0.25,
                tooltip="Higher values place the trailing stop farther away (fewer false exits, larger pullbacks).",
            ),
            ParamSpec(
                name="mode",
                label="Trade Direction",
                type="select",
                default="Long Only",
                options=["Long Only", "Long / Short"],
                tooltip="Long Only buys uptrends and goes to cash on exits. Long / Short also shorts downtrends.",
            ),
            *risk_param_specs(),
        ]

    def presets(self) -> list[StrategyPreset]:
        return [
            StrategyPreset(
                name="Conservative",
                description="Wider stop (22, 4.0) to avoid whipsaws in choppy markets.",
                params={"atr_period": 22, "atr_multiplier": 4.0, "mode": "Long Only"},
            ),
            StrategyPreset(
                name="Balanced (Default)",
                description="Classic Chuck LeBeau settings (22, 3.0).",
                params={"atr_period": 22, "atr_multiplier": 3.0, "mode": "Long Only"},
            ),
            StrategyPreset(
                name="Aggressive",
                description="Faster reaction (14, 2.0) with Long & Short reversals.",
                params={"atr_period": 14, "atr_multiplier": 2.0, "mode": "Long / Short"},
            ),
        ]

    def overlay_columns(self) -> list[str]:
        return ["long_stop", "short_stop"]

    def generate_signals(self, df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
        cfg = {**self.default_params(), **(params or {})}
        atr_period = int(cfg["atr_period"])
        atr_multiplier = float(cfg["atr_multiplier"])
        mode = str(cfg["mode"])

        out = df.copy()
        ce = compute_chandelier_exit(out, atr_period=atr_period, atr_multiplier=atr_multiplier)
        out["atr"] = ce["atr"]
        out["long_stop"] = ce["long_stop"]
        out["short_stop"] = ce["short_stop"]
        out["direction"] = ce["direction"]

        if mode == "Long Only":
            out["signal"] = out["direction"].apply(lambda d: 1 if d == 1 else 0)
        else:
            out["signal"] = out["direction"]
        return out
