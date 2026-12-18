"""Core data models for the backtesting platform."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class AssetClass(str, Enum):
    STOCK = "stock"
    CRYPTO = "crypto"
    COMMODITY = "commodity"
    INDEX = "index"
    OPTION = "option"


@dataclass(frozen=True)
class AssetConfig:
    """Execution rules and metadata for a tradable asset."""

    symbol: str
    asset_class: AssetClass = AssetClass.STOCK
    lot_size: float = 1.0
    allow_fractional: bool = False
    commission_pct: float = 0.001  # 0.1% per side
    slippage_bps: float = 5.0  # 5 bps = 0.05%
    currency: str = "USD"

    @classmethod
    def for_symbol(cls, symbol: str, asset_class: AssetClass | None = None) -> AssetConfig:
        """Infer sensible defaults from a symbol when no explicit config is given."""
        upper = symbol.upper()
        if asset_class is None:
            if "/" in upper or upper.endswith("-USD"):
                asset_class = AssetClass.CRYPTO
            elif upper in {"GC=F", "SI=F", "CL=F", "NG=F", "GLD", "SLV"} or "BEES" in upper:
                asset_class = AssetClass.COMMODITY
            elif upper.startswith("^"):
                asset_class = AssetClass.INDEX
            else:
                asset_class = AssetClass.STOCK

        currency = "INR" if upper.endswith((".NS", ".BO")) or upper.startswith("^NSE") else "USD"
        allow_fractional = asset_class == AssetClass.CRYPTO
        return cls(
            symbol=symbol,
            asset_class=asset_class,
            lot_size=1.0,
            allow_fractional=allow_fractional,
            commission_pct=0.001,
            slippage_bps=5.0,
            currency=currency,
        )


@dataclass(frozen=True)
class ParamSpec:
    """Declarative parameter schema for auto-generating UI controls."""

    name: str
    label: str
    type: str  # "int", "float", "bool", "select"
    default: Any
    min_val: float | int | None = None
    max_val: float | int | None = None
    step: float | int | None = None
    options: list[Any] | None = None
    tooltip: str = ""


@dataclass(frozen=True)
class StrategyPreset:
    """Named parameter preset for non-technical users."""

    name: str
    description: str
    params: dict[str, Any]


@dataclass
class Trade:
    """Completed round-trip trade record."""

    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: str  # "LONG" or "SHORT"
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float
    return_pct: float
    commission: float
    exit_reason: str = "signal"


@dataclass
class BacktestResult:
    """Complete output of a backtest run."""

    symbol: str
    strategy_name: str
    params: dict[str, Any]
    asset_config: AssetConfig
    df: pd.DataFrame
    equity_curve: pd.Series
    drawdown_curve: pd.Series
    trades: list[Trade] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
