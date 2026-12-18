"""Abstract Strategy interface with declarative parameter schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from backtester.models import ParamSpec, StrategyPreset


def risk_param_specs() -> list[ParamSpec]:
    """Standard risk-management parameters available to any strategy."""
    return [
        ParamSpec(
            name="stop_loss_pct",
            label="Stop Loss %",
            type="float",
            default=0.0,
            min_val=0.0,
            max_val=50.0,
            step=0.5,
            tooltip="Hard stop loss % from entry price (0 = disabled).",
        ),
        ParamSpec(
            name="tp1_pct",
            label="TP1 % (50% Exit)",
            type="float",
            default=0.0,
            min_val=0.0,
            max_val=100.0,
            step=0.5,
            tooltip="Take Profit 1 % from entry price; closes 50% of the position (0 = disabled).",
        ),
        ParamSpec(
            name="tp2_pct",
            label="TP2 % (50% Exit)",
            type="float",
            default=0.0,
            min_val=0.0,
            max_val=200.0,
            step=0.5,
            tooltip="Take Profit 2 % from entry price; closes the remaining position (0 = disabled).",
        ),
        ParamSpec(
            name="trailing_stop_pct",
            label="Trailing Stop %",
            type="float",
            default=0.0,
            min_val=0.0,
            max_val=50.0,
            step=0.5,
            tooltip="Percentage trailing stop from the best price since entry (0 = disabled).",
        ),
    ]


class Strategy(ABC):
    """Base class for all trading strategies."""

    @property
    @abstractmethod
    def id(self) -> str:
        """Unique short identifier (e.g., 'chandelier')."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-friendly display name."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Plain-English summary for non-technical users."""

    @abstractmethod
    def param_specs(self) -> list[ParamSpec]:
        """Return parameter specifications for dynamic UI & validation."""

    def presets(self) -> list[StrategyPreset]:
        """Optional named presets for quick exploration."""
        return []

    def default_params(self) -> dict[str, Any]:
        """Return dictionary of default parameter values."""
        return {spec.name: spec.default for spec in self.param_specs()}

    def overlay_columns(self) -> list[str]:
        """Columns produced by generate_signals to plot on the price chart."""
        return []

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
        """Return a copy of df with indicator columns and a 'signal' column (1, 0, -1)."""
