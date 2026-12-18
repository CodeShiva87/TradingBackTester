"""Daily options strategy simulator powered by NSE F&O Bhavcopy archives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from backtester.metrics.performance import compute_drawdown, compute_metrics
from backtester.models import ParamSpec, Trade
from backtester.strategies.base import Strategy


@dataclass
class OptionLeg:
    option_type: str  # "CE" or "PE"
    strike: float
    side: int  # +1 = Buy, -1 = Sell
    entry_price: float
    qty: float


def option_strategy_param_specs() -> list[ParamSpec]:
    """Declarative parameter schema for daily options strategies."""
    return [
        ParamSpec(
            name="entry_mode",
            label="Entry Mode",
            type="select",
            default="Signal-Driven (Sidebar Strategy)",
            options=["Signal-Driven (Sidebar Strategy)", "DTE-Based (Always In)"],
            tooltip="Signal-Driven uses your selected sidebar strategy (e.g. Chandelier Exit) on the underlying. DTE-Based enters continuously.",
        ),
        ParamSpec(
            name="signal_expression",
            label="Signal Option Play",
            type="select",
            default="Buy ATM Option (CE/PE)",
            options=["Buy ATM Option (CE/PE)", "Sell ATM Option (PE/CE)"],
            tooltip="How Signal-Driven mode expresses +1 (Bullish) and -1 (Bearish) signals.",
        ),
        ParamSpec(
            name="strategy_type",
            label="DTE-Based Strategy",
            type="select",
            default="Short Straddle",
            options=[
                "Short Straddle",
                "Short Strangle",
                "Long Straddle",
                "ATM Call Buy",
                "ATM Put Buy",
            ],
            tooltip="Used when Entry Mode is DTE-Based (Always In).",
        ),
        ParamSpec(
            name="otm_offset_pct",
            label="OTM Wing Offset %",
            type="float",
            default=2.0,
            min_val=0.0,
            max_val=10.0,
            step=0.5,
            tooltip="Strike distance from spot (%) for Short Strangle wings.",
        ),
        ParamSpec(
            name="dte_entry",
            label="Min Days to Expiry (DTE)",
            type="int",
            default=3,
            min_val=0,
            max_val=30,
            step=1,
            tooltip="Selects the nearest expiry with at least this many days remaining.",
        ),
        ParamSpec(
            name="exit_dte",
            label="Exit Before Expiry (DTE)",
            type="int",
            default=0,
            min_val=0,
            max_val=15,
            step=1,
            tooltip="Closes the trade when DTE drops to or below this value (0 = hold to expiry).",
        ),
        ParamSpec(
            name="lots",
            label="Number of Lots",
            type="int",
            default=1,
            min_val=1,
            max_val=20,
            step=1,
            tooltip="Position size in NSE contract lots (multiplied by the contract's lot size).",
        ),
        ParamSpec(
            name="stop_loss_pct",
            label="Stop Loss % (on Premium)",
            type="float",
            default=30.0,
            min_val=0.0,
            max_val=200.0,
            step=5.0,
            tooltip="Exit if combined option loss exceeds this % of initial premium (0 = disabled).",
        ),
        ParamSpec(
            name="take_profit_pct",
            label="Take Profit % (on Premium)",
            type="float",
            default=50.0,
            min_val=0.0,
            max_val=95.0,
            step=5.0,
            tooltip="Exit if combined option profit reaches this % of initial premium (0 = disabled).",
        ),
    ]


def _pick_nearest_strike(day_exp_df: pd.DataFrame, target_price: float, opt_type: str) -> float | None:
    sub = day_exp_df[day_exp_df["option_type"] == opt_type]
    if sub.empty:
        return None
    strikes = sub["strike"].unique()
    return float(min(strikes, key=lambda s: abs(float(s) - target_price)))


def _lookup_price(day_exp_df: pd.DataFrame, strike: float, opt_type: str) -> float | None:
    row = day_exp_df[(day_exp_df["strike"] == strike) & (day_exp_df["option_type"] == opt_type)]
    if row.empty:
        return None
    price = float(row["close"].iloc[0])
    if price <= 0 and "settle" in row.columns:
        price = float(row["settle"].iloc[0])
    return price


def run_options_backtest(
    fo_df: pd.DataFrame,
    params: dict[str, Any] | None = None,
    initial_capital: float = 500_000.0,
    commission_per_lot: float = 40.0,
    signal_strategy: Strategy | None = None,
    strategy_params: dict[str, Any] | None = None,
    underlying_ohlcv: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run a daily EOD options strategy over normalized NSE F&O Bhavcopy data."""
    if fo_df.empty:
        raise ValueError("No F&O Bhavcopy option chain rows available for the selected range.")

    defaults = {s.name: s.default for s in option_strategy_param_specs()}
    cfg = {**defaults, **(params or {})}

    entry_mode = str(cfg["entry_mode"])
    signal_expression = str(cfg["signal_expression"])
    strategy_type = str(cfg["strategy_type"])
    otm_offset_pct = float(cfg["otm_offset_pct"])
    dte_entry = int(cfg["dte_entry"])
    exit_dte = int(cfg["exit_dte"])
    lots = int(cfg["lots"])
    stop_loss_pct = float(cfg["stop_loss_pct"])
    take_profit_pct = float(cfg["take_profit_pct"])

    use_signal_mode = entry_mode == "Signal-Driven (Sidebar Strategy)" and signal_strategy is not None
    signals_by_date: dict[pd.Timestamp, int] = {}
    if use_signal_mode and signal_strategy is not None:
        if underlying_ohlcv is not None and not underlying_ohlcv.empty:
            spot_df = underlying_ohlcv
        else:
            spot_series = fo_df.groupby("date")["underlying"].first().sort_index()
            spot_df = pd.DataFrame(
                {
                    "open": spot_series,
                    "high": spot_series,
                    "low": spot_series,
                    "close": spot_series,
                    "volume": 0.0,
                },
                index=pd.DatetimeIndex(spot_series.index),
            )
        sig_out = signal_strategy.generate_signals(spot_df, strategy_params)
        signals_by_date = {
            pd.Timestamp(ts).normalize(): int(val)
            for ts, val in zip(sig_out.index, sig_out["signal"])
        }

    dates = sorted(fo_df["date"].unique())
    cash = float(initial_capital)
    open_legs: list[OptionLeg] = []
    open_expiry: pd.Timestamp | None = None
    open_entry_date: pd.Timestamp | None = None
    open_entry_comm = 0.0
    open_signal_dir = 0
    last_acted_signal = 0
    initial_premium_abs = 0.0

    trades: list[Trade] = []
    equity_points: list[tuple[pd.Timestamp, float]] = []

    for cur_date in dates:
        day_df = fo_df[fo_df["date"] == cur_date]
        if day_df.empty:
            continue

        desired_sig = signals_by_date.get(pd.Timestamp(cur_date).normalize(), 0) if use_signal_mode else 0

        # 1. Mark-to-market & check exits if position is open
        if open_legs and open_expiry is not None:
            exp_df = day_df[day_df["expiry"] == open_expiry]
            cur_pnl = 0.0
            exit_prices: list[float] = []
            for leg in open_legs:
                px = _lookup_price(exp_df, leg.strike, leg.option_type) if not exp_df.empty else None
                if px is None:
                    px = leg.entry_price
                exit_prices.append(px)
                cur_pnl += (px - leg.entry_price) * leg.side * leg.qty

            dte = int((open_expiry - cur_date).days)
            loss_limit = -(initial_premium_abs * (stop_loss_pct / 100.0)) if stop_loss_pct > 0 else float("-inf")
            profit_target = (initial_premium_abs * (take_profit_pct / 100.0)) if take_profit_pct > 0 else float("inf")

            exit_reason: str | None = None
            if cur_pnl <= loss_limit:
                exit_reason = "stop_loss"
            elif cur_pnl >= profit_target:
                exit_reason = "take_profit"
            elif use_signal_mode and desired_sig != open_signal_dir:
                exit_reason = "signal"
            elif dte <= exit_dte or cur_date >= open_expiry:
                exit_reason = "expiry" if cur_date >= open_expiry else "exit_dte"

            if exit_reason is not None:
                exit_comm = len(open_legs) * lots * commission_per_lot
                net_pnl = cur_pnl - open_entry_comm - exit_comm
                cash += net_pnl
                ret_pct = (net_pnl / max(initial_premium_abs, 1.0)) * 100.0
                desc = " + ".join(
                    f"{'B' if l.side > 0 else 'S'} {int(l.strike)}{l.option_type}" for l in open_legs
                )
                label = signal_strategy.name if (use_signal_mode and signal_strategy is not None) else strategy_type
                trades.append(
                    Trade(
                        entry_time=open_entry_date or cur_date,
                        exit_time=cur_date,
                        direction=f"{label} ({desc})",
                        entry_price=round(initial_premium_abs / max(open_legs[0].qty, 1.0), 2),
                        exit_price=round(
                            sum(p * l.side for p, l in zip(exit_prices, open_legs)),
                            2,
                        ),
                        quantity=open_legs[0].qty,
                        pnl=round(net_pnl, 2),
                        return_pct=round(ret_pct, 2),
                        commission=round(open_entry_comm + exit_comm, 2),
                        exit_reason=exit_reason,
                    )
                )
                open_legs = []
                open_expiry = None
                open_entry_date = None
                open_entry_comm = 0.0
                open_signal_dir = 0
                initial_premium_abs = 0.0
                if not use_signal_mode or desired_sig == 0:
                    equity_points.append((cur_date, cash))
                    if desired_sig == 0:
                        last_acted_signal = 0
                    continue
            else:
                equity_points.append((cur_date, cash + cur_pnl - open_entry_comm))
                continue

        # 2. No open position -> check entry conditions
        if use_signal_mode:
            if desired_sig == 0:
                last_acted_signal = 0
                equity_points.append((cur_date, cash))
                continue
            if desired_sig == last_acted_signal:
                equity_points.append((cur_date, cash))
                continue

        valid_expiries = sorted(
            e for e in day_df["expiry"].unique() if int((e - cur_date).days) >= max(dte_entry, exit_dte + 1)
        )
        if not valid_expiries:
            equity_points.append((cur_date, cash))
            continue

        chosen_exp = valid_expiries[0]
        exp_df = day_df[day_df["expiry"] == chosen_exp]
        spot = float(exp_df["underlying"].dropna().iloc[0]) if not exp_df["underlying"].dropna().empty else 0.0
        if spot <= 0:
            equity_points.append((cur_date, cash))
            continue

        lot_size = float(exp_df["lot_size"].iloc[0]) if "lot_size" in exp_df.columns else 1.0
        qty = lots * lot_size

        legs_spec: list[tuple[str, float, int]] = []
        if use_signal_mode:
            if signal_expression == "Buy ATM Option (CE/PE)":
                legs_spec = [("CE", spot, 1)] if desired_sig > 0 else [("PE", spot, 1)]
            else:
                legs_spec = [("PE", spot, -1)] if desired_sig > 0 else [("CE", spot, -1)]
        elif strategy_type == "Short Straddle":
            legs_spec = [("CE", spot, -1), ("PE", spot, -1)]
        elif strategy_type == "Long Straddle":
            legs_spec = [("CE", spot, 1), ("PE", spot, 1)]
        elif strategy_type == "Short Strangle":
            legs_spec = [
                ("CE", spot * (1.0 + otm_offset_pct / 100.0), -1),
                ("PE", spot * (1.0 - otm_offset_pct / 100.0), -1),
            ]
        elif strategy_type == "ATM Call Buy":
            legs_spec = [("CE", spot, 1)]
        elif strategy_type == "ATM Put Buy":
            legs_spec = [("PE", spot, 1)]

        built_legs: list[OptionLeg] = []
        for opt_type, target_px, side in legs_spec:
            strike = _pick_nearest_strike(exp_df, target_px, opt_type)
            if strike is None:
                continue
            px = _lookup_price(exp_df, strike, opt_type)
            if px is None or px <= 0:
                continue
            built_legs.append(OptionLeg(option_type=opt_type, strike=strike, side=side, entry_price=px, qty=qty))

        if len(built_legs) == len(legs_spec) and built_legs:
            open_legs = built_legs
            open_expiry = chosen_exp
            open_entry_date = cur_date
            open_entry_comm = len(built_legs) * lots * commission_per_lot
            open_signal_dir = desired_sig if use_signal_mode else 0
            if use_signal_mode:
                last_acted_signal = desired_sig
            initial_premium_abs = sum(l.entry_price * l.qty for l in built_legs)

        equity_points.append((cur_date, cash))

    if not equity_points:
        equity_curve = pd.Series(dtype=float)
    else:
        idx, vals = zip(*equity_points)
        equity_curve = pd.Series(vals, index=pd.DatetimeIndex(idx), name="equity")

    drawdown_curve = compute_drawdown(equity_curve)
    metrics = compute_metrics(
        equity_curve=equity_curve,
        trades=trades,
        initial_capital=initial_capital,
        periods_per_year=252.0,
    )
    return {
        "equity_curve": equity_curve,
        "drawdown_curve": drawdown_curve,
        "trades": trades,
        "metrics": metrics,
    }
