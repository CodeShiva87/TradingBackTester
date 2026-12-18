"""Tests for NSE F&O Bhavcopy normalization and daily options strategy simulator."""

from __future__ import annotations

import pandas as pd

from backtester.data.nse_fo_bhavcopy import normalize_fo_bhavcopy
from backtester.engine.options_simulator import run_options_backtest
from backtester.strategies import get_strategy


def _make_synthetic_fo_df() -> pd.DataFrame:
    dates = pd.date_range("2026-12-01", periods=4, freq="D", tz="UTC")
    expiry = pd.Timestamp("2026-12-08", tz="UTC")
    rows = []
    # Day 0: spot 25000, ATM CE=200, PE=200 (total sold = 400 * 25 = 10,000)
    # Day 1: CE=100, PE=100 -> combined profit = (200-100)*25*2 = +5000 = 50% of 10,000 -> take_profit!
    # Day 2: re-enter ATM CE=180, PE=180 (total sold = 360 * 25 = 9,000)
    # Day 3: CE=360, PE=180 -> combined loss = -180*25 = -4500 = -50% -> stop_loss (at 30%)!
    prices = [
        (200.0, 200.0, 80.0, 80.0),
        (100.0, 100.0, 40.0, 40.0),
        (180.0, 180.0, 70.0, 70.0),
        (360.0, 180.0, 200.0, 60.0),
    ]
    for d, (ce_atm, pe_atm, ce_otm, pe_otm) in zip(dates, prices):
        for strike, opt_type, px in [
            (25000.0, "CE", ce_atm),
            (25000.0, "PE", pe_atm),
            (25500.0, "CE", ce_otm),
            (24500.0, "PE", pe_otm),
        ]:
            rows.append(
                {
                    "date": d,
                    "symbol": "NIFTY",
                    "instrument_type": "IDO",
                    "expiry": expiry,
                    "strike": strike,
                    "option_type": opt_type,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "settle": px,
                    "underlying": 25000.0,
                    "oi": 10000.0,
                    "change_in_oi": 0.0,
                    "volume": 500.0,
                    "lot_size": 25.0,
                }
            )
    return pd.DataFrame(rows)


def test_normalize_fo_bhavcopy_filters_options() -> None:
    raw = pd.DataFrame(
        [
            {
                "TradDt": "2026-12-18",
                "FinInstrmTp": "IDO",
                "TckrSymb": "NIFTY",
                "XpryDt": "2026-12-22",
                "StrkPric": 25700,
                "OptnTp": "CE",
                "OpnPric": 100,
                "HghPric": 120,
                "LwPric": 90,
                "ClsPric": 110,
                "SttlmPric": 110,
                "UndrlygPric": 25728.55,
                "OpnIntrst": 50000,
                "ChngInOpnIntrst": 1000,
                "TtlTradgVol": 2000,
                "NewBrdLotQty": 75,
            },
            {
                "TradDt": "2026-12-18",
                "FinInstrmTp": "IDF",
                "TckrSymb": "NIFTY",
                "XpryDt": "2026-12-29",
                "StrkPric": 0,
                "OptnTp": "",
                "OpnPric": 25800,
                "HghPric": 25900,
                "LwPric": 25700,
                "ClsPric": 25820,
                "SttlmPric": 25820,
                "UndrlygPric": 25728.55,
                "OpnIntrst": 10000,
                "ChngInOpnIntrst": 0,
                "TtlTradgVol": 100,
                "NewBrdLotQty": 75,
            },
        ]
    )
    norm = normalize_fo_bhavcopy(raw)
    assert len(norm) == 1
    assert norm.iloc[0]["symbol"] == "NIFTY"
    assert norm.iloc[0]["lot_size"] == 75.0


def test_short_straddle_tp_and_sl() -> None:
    fo_df = _make_synthetic_fo_df()
    res = run_options_backtest(
        fo_df,
        params={
            "entry_mode": "DTE-Based (Always In)",
            "strategy_type": "Short Straddle",
            "dte_entry": 1,
            "exit_dte": 0,
            "lots": 1,
            "stop_loss_pct": 30.0,
            "take_profit_pct": 50.0,
        },
        initial_capital=500_000.0,
        commission_per_lot=0.0,
    )
    assert len(res["trades"]) == 2
    assert res["trades"][0].exit_reason == "take_profit"
    assert res["trades"][0].pnl == 5000.0
    assert res["trades"][1].exit_reason == "stop_loss"
    assert res["trades"][1].pnl == -4500.0
    assert res["metrics"]["final_equity"] == 500_500.0


def test_signal_driven_options_with_chandelier() -> None:
    dates = pd.date_range("2026-11-01", periods=15, freq="D", tz="UTC")
    expiry = pd.Timestamp("2026-11-30", tz="UTC")
    # Uptrend for 10 days, then sharp drop for 5 days so Chandelier Exit flips from 1 to 0
    spots = [25000 + i * 100 for i in range(10)] + [25800, 25400, 25000, 24600, 24200]
    rows = []
    for d, spot in zip(dates, spots):
        ce_px = max(50.0, (spot - 25000) * 0.6 + 200.0)
        pe_px = max(50.0, (25000 - spot) * 0.6 + 200.0)
        for opt_type, px in [("CE", ce_px), ("PE", pe_px)]:
            rows.append(
                {
                    "date": d,
                    "symbol": "NIFTY",
                    "instrument_type": "IDO",
                    "expiry": expiry,
                    "strike": 25000.0,
                    "option_type": opt_type,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "settle": px,
                    "underlying": float(spot),
                    "oi": 10000.0,
                    "change_in_oi": 0.0,
                    "volume": 500.0,
                    "lot_size": 25.0,
                }
            )
    fo_df = pd.DataFrame(rows)
    strat = get_strategy("chandelier")
    res = run_options_backtest(
        fo_df,
        params={
            "entry_mode": "Signal-Driven (Sidebar Strategy)",
            "signal_expression": "Buy ATM Option (CE/PE)",
            "dte_entry": 1,
            "exit_dte": 0,
            "lots": 1,
            "stop_loss_pct": 0.0,
            "take_profit_pct": 0.0,
        },
        initial_capital=500_000.0,
        commission_per_lot=0.0,
        signal_strategy=strat,
        strategy_params={"atr_period": 5, "atr_multiplier": 1.5, "mode": "Long Only"},
    )
    assert len(res["trades"]) >= 1
    assert "Chandelier Exit" in res["trades"][0].direction
    assert res["trades"][0].exit_reason == "signal"
