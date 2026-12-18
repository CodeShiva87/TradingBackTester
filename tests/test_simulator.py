"""Tests for execution simulator, zero-lookahead guarantee, CSV provider, and optimizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from backtester.data.csv_provider import CSVProvider
from backtester.engine.optimizer import run_parameter_grid
from backtester.engine.simulator import run_backtest
from backtester.models import AssetClass, AssetConfig, ParamSpec
from backtester.strategies import get_strategy
from backtester.strategies.base import Strategy


class _DummySignalStrategy(Strategy):
    @property
    def id(self) -> str:
        return "dummy"

    @property
    def name(self) -> str:
        return "Dummy"

    @property
    def description(self) -> str:
        return "Deterministic signal test strategy."

    def param_specs(self) -> list[ParamSpec]:
        return []

    def generate_signals(self, df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
        out = df.copy()
        # Signal 1 on bar 1, 0 on bar 3 -> must enter on bar 2 open, exit on bar 4 open
        out["signal"] = [0, 1, 1, 0, 0]
        return out


def test_next_bar_open_execution_no_lookahead() -> None:
    dates = pd.date_range("2025-01-01", periods=5, freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 105.0, 110.0, 120.0],
            "high": [102.0, 103.0, 108.0, 115.0, 122.0],
            "low": [99.0, 99.0, 104.0, 109.0, 118.0],
            "close": [100.0, 101.0, 107.0, 112.0, 121.0],
            "volume": [100.0] * 5,
        },
        index=dates,
    )
    cfg = AssetConfig(
        symbol="TEST",
        asset_class=AssetClass.STOCK,
        lot_size=1.0,
        allow_fractional=False,
        commission_pct=0.0,
        slippage_bps=0.0,
    )
    res = run_backtest(df, _DummySignalStrategy(), asset_config=cfg, initial_capital=10_500.0)
    assert len(res.trades) == 1
    trade = res.trades[0]
    assert trade.entry_time == dates[2]
    assert trade.entry_price == 105.0
    assert trade.exit_time == dates[4]
    assert trade.exit_price == 120.0
    assert trade.quantity == 100.0
    assert trade.pnl == 1500.0
    assert res.metrics["final_equity"] == 12_000.0


def test_csv_provider_and_optimizer(tmp_path: Path) -> None:
    dates = pd.date_range("2025-01-01", periods=40, freq="D", tz="UTC")
    prices = [100.0 + i * 0.8 for i in range(40)]
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(
        {
            "Date": dates.astype(str),
            "Open": prices,
            "High": [p + 1.0 for p in prices],
            "Low": [p - 1.0 for p in prices],
            "Close": [p + 0.5 for p in prices],
            "Volume": [500.0] * 40,
        }
    ).to_csv(csv_path, index=False)

    provider = CSVProvider(cache_dir=tmp_path / "cache")
    df = provider.fetch_ohlcv(str(csv_path))
    assert len(df) == 40
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]

    strat = get_strategy("chandelier")
    pivot = run_parameter_grid(
        df=df,
        strategy=strat,
        param_x="atr_period",
        values_x=[5, 10],
        param_y="atr_multiplier",
        values_y=[2.0, 3.0],
        initial_capital=10_000.0,
    )
    assert pivot.shape == (2, 2)


def test_tp1_tp2_partial_exits_and_stop_loss() -> None:
    dates = pd.date_range("2025-01-01", periods=6, freq="D", tz="UTC")
    # Enter at bar 2 open = 100.0
    # Bar 3 high = 106 -> hits TP1 (+5% = 105.0, closes 50%)
    # Bar 4 high = 112 -> hits TP2 (+10% = 110.0, closes remaining 50%)
    df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 102.0, 106.0, 111.0],
            "high": [101.0, 101.0, 102.0, 106.0, 112.0, 112.0],
            "low": [99.0, 99.0, 99.5, 101.0, 105.0, 110.0],
            "close": [100.0, 100.0, 101.0, 105.0, 111.0, 111.0],
            "volume": [100.0] * 6,
        },
        index=dates,
    )

    class _AlwaysLongAfterBar1(_DummySignalStrategy):
        def generate_signals(self, df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
            out = df.copy()
            out["signal"] = [0, 1, 1, 1, 1, 1]
            return out

    cfg = AssetConfig(
        symbol="TEST",
        asset_class=AssetClass.STOCK,
        lot_size=1.0,
        allow_fractional=False,
        commission_pct=0.0,
        slippage_bps=0.0,
    )
    res = run_backtest(
        df,
        _AlwaysLongAfterBar1(),
        params={"tp1_pct": 5.0, "tp2_pct": 10.0},
        asset_config=cfg,
        initial_capital=10_000.0,
    )
    assert len(res.trades) == 2
    assert res.trades[0].exit_reason == "tp1_50pct"
    assert res.trades[0].quantity == 50.0
    assert res.trades[0].exit_price == 105.0
    assert res.trades[1].exit_reason == "tp2_50pct"
    assert res.trades[1].quantity == 50.0
    assert res.trades[1].exit_price == 110.0
    assert res.metrics["final_equity"] == 10_750.0


def test_trailing_stop_exit() -> None:
    dates = pd.date_range("2025-01-01", periods=6, freq="D", tz="UTC")
    # Enter bar 2 open = 100.0 -> bar 3 high = 120.0 (peak=120)
    # -> bar 4 low = 107.0 triggers 10% trailing stop (120 * 0.9 = 108.0)
    df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 105.0, 115.0, 106.0],
            "high": [101.0, 101.0, 104.0, 120.0, 116.0, 107.0],
            "low": [99.0, 99.0, 99.5, 104.0, 107.0, 105.0],
            "close": [100.0, 100.0, 103.0, 118.0, 108.0, 106.0],
            "volume": [100.0] * 6,
        },
        index=dates,
    )

    class _AlwaysLongAfterBar1(_DummySignalStrategy):
        def generate_signals(self, df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
            out = df.copy()
            out["signal"] = [0, 1, 1, 1, 1, 1]
            return out

    cfg = AssetConfig(
        symbol="TEST",
        asset_class=AssetClass.STOCK,
        lot_size=1.0,
        allow_fractional=False,
        commission_pct=0.0,
        slippage_bps=0.0,
    )
    res = run_backtest(
        df,
        _AlwaysLongAfterBar1(),
        params={"trailing_stop_pct": 10.0},
        asset_config=cfg,
        initial_capital=10_000.0,
    )
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "trailing_stop"
    assert res.trades[0].exit_price == 108.0
    assert res.metrics["final_equity"] == 10_800.0
