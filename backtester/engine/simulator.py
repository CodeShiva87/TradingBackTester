"""Asset-class-aware portfolio and execution simulator (no lookahead bias)."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from backtester.metrics.performance import compute_drawdown, compute_metrics
from backtester.models import AssetClass, AssetConfig, BacktestResult, Trade
from backtester.strategies.base import Strategy


def infer_periods_per_year(timeframe: str, asset_class: AssetClass) -> float:
    """Estimate annualization factor from bar timeframe and asset class."""
    tf = timeframe.lower().strip()
    trading_days = 365.0 if asset_class == AssetClass.CRYPTO else 252.0
    hours_per_day = 24.0 if asset_class == AssetClass.CRYPTO else 6.5

    if tf in {"1d", "d", "day"}:
        return trading_days
    if tf in {"1wk", "1w", "w"}:
        return 52.0
    if tf in {"1mo", "1m_mo"}:
        return 12.0
    if tf.endswith("h"):
        hrs = float(tf[:-1])
        return trading_days * (hours_per_day / max(hrs, 1.0))
    if tf.endswith("m"):
        mins = float(tf[:-1])
        return trading_days * (hours_per_day * 60.0 / max(mins, 1.0))
    return trading_days


def _round_qty(raw_qty: float, asset_config: AssetConfig) -> float:
    if raw_qty <= 0:
        return 0.0
    if asset_config.allow_fractional:
        return round(raw_qty, 6)
    lot = max(asset_config.lot_size, 1.0)
    return math.floor(raw_qty / lot) * lot


def run_backtest(
    df: pd.DataFrame,
    strategy: Strategy,
    params: dict[str, Any] | None = None,
    asset_config: AssetConfig | None = None,
    initial_capital: float = 100_000.0,
    timeframe: str = "1d",
) -> BacktestResult:
    """Run a strategy over OHLCV data with next-bar-open execution."""
    if df.empty:
        raise ValueError("Cannot run backtest on an empty OHLCV DataFrame.")

    cfg = asset_config or AssetConfig.for_symbol("UNKNOWN")
    used_params = {**strategy.default_params(), **(params or {})}
    sig_df = strategy.generate_signals(df, used_params)

    slip = cfg.slippage_bps / 10_000.0
    comm_rate = cfg.commission_pct

    stop_loss_pct = float(used_params.get("stop_loss_pct", 0.0) or 0.0)
    tp1_pct = float(used_params.get("tp1_pct", 0.0) or 0.0)
    tp2_pct = float(used_params.get("tp2_pct", 0.0) or 0.0)
    trailing_stop_pct = float(used_params.get("trailing_stop_pct", 0.0) or 0.0)

    cash = float(initial_capital)
    pos_qty = 0.0  # >0 for LONG, <0 for SHORT
    entry_price = 0.0
    entry_time: pd.Timestamp | None = None
    entry_comm = 0.0
    peak_price = 0.0
    trough_price = 0.0
    tp1_hit = False
    last_acted_signal = 0

    trades: list[Trade] = []
    equity_values: list[float] = []

    signals = sig_df["signal"].to_numpy(dtype=int)
    opens = sig_df["open"].to_numpy(dtype=float)
    highs = sig_df["high"].to_numpy(dtype=float)
    lows = sig_df["low"].to_numpy(dtype=float)
    closes = sig_df["close"].to_numpy(dtype=float)
    timestamps = sig_df.index

    def _close_position(idx: int, price: float, reason: str, fraction: float = 1.0, apply_slip: bool = True) -> None:
        nonlocal cash, pos_qty, entry_price, entry_time, entry_comm, peak_price, trough_price, tp1_hit
        if pos_qty == 0.0:
            return
        abs_total = abs(pos_qty)
        if fraction >= 1.0:
            close_qty = abs_total
        else:
            close_qty = _round_qty(abs_total * fraction, cfg)
            if close_qty <= 0 or close_qty >= abs_total:
                close_qty = abs_total

        comm_share = entry_comm * (close_qty / abs_total)
        entry_comm -= comm_share

        if pos_qty > 0:
            fill = price * (1.0 - slip) if apply_slip else price
            exit_comm = close_qty * fill * comm_rate
            cash += close_qty * fill - exit_comm
            pnl = (fill - entry_price) * close_qty - (comm_share + exit_comm)
            ret_pct = ((fill / entry_price) - 1.0) * 100.0
            direction = "LONG"
            pos_qty -= close_qty
        else:
            fill = price * (1.0 + slip) if apply_slip else price
            exit_comm = close_qty * fill * comm_rate
            cash -= close_qty * fill + exit_comm
            pnl = (entry_price - fill) * close_qty - (comm_share + exit_comm)
            ret_pct = ((entry_price / fill) - 1.0) * 100.0
            direction = "SHORT"
            pos_qty += close_qty

        trades.append(
            Trade(
                entry_time=entry_time if entry_time is not None else timestamps[idx],
                exit_time=timestamps[idx],
                direction=direction,
                entry_price=round(entry_price, 6),
                exit_price=round(fill, 6),
                quantity=close_qty,
                pnl=round(pnl, 2),
                return_pct=round(ret_pct, 2),
                commission=round(comm_share + exit_comm, 2),
                exit_reason=reason,
            )
        )
        if abs(pos_qty) < 1e-9:
            pos_qty = 0.0
            entry_price = 0.0
            entry_time = None
            entry_comm = 0.0
            peak_price = 0.0
            trough_price = 0.0
            tp1_hit = False

    def _open_position(idx: int, target_dir: int, price: float) -> None:
        nonlocal cash, pos_qty, entry_price, entry_time, entry_comm, peak_price, trough_price, tp1_hit
        if target_dir == 0 or cash <= 0:
            return
        fill = price * (1.0 + slip) if target_dir > 0 else price * (1.0 - slip)
        if fill <= 0:
            return

        # Size position leaving room for entry commission
        max_notional = cash / (1.0 + comm_rate)
        qty = _round_qty(max_notional / fill, cfg)
        if qty <= 0:
            return

        comm = qty * fill * comm_rate
        if target_dir > 0:
            cash -= qty * fill + comm
            pos_qty = qty
        else:
            cash += qty * fill - comm
            pos_qty = -qty

        entry_price = fill
        entry_time = timestamps[idx]
        entry_comm = comm
        peak_price = fill
        trough_price = fill
        tp1_hit = False

    n = len(sig_df)
    for i in range(n):
        # Execute signal generated at bar i-1 on bar i's open (zero lookahead bias)
        desired = int(signals[i - 1]) if i > 0 else 0
        current_dir = 1 if pos_qty > 0 else (-1 if pos_qty < 0 else 0)

        if desired != current_dir:
            if current_dir != 0 and desired != current_dir:
                _close_position(i, opens[i], reason="signal")
            if desired != 0 and desired != last_acted_signal:
                _open_position(i, desired, opens[i])
                last_acted_signal = desired
            elif desired == 0:
                last_acted_signal = 0

        # Intrabar Risk Management: Stop Loss, Trailing Stop, TP1 (50%), TP2 (remaining 50%)
        if pos_qty > 0:
            sl_level = entry_price * (1.0 - stop_loss_pct / 100.0) if stop_loss_pct > 0 else -1.0
            trail_level = peak_price * (1.0 - trailing_stop_pct / 100.0) if trailing_stop_pct > 0 else -1.0
            eff_stop = max(sl_level, trail_level)
            if eff_stop > 0 and lows[i] <= eff_stop:
                reason = "trailing_stop" if trail_level >= sl_level and trailing_stop_pct > 0 else "stop_loss"
                _close_position(i, min(opens[i], eff_stop), reason=reason)
            else:
                if tp1_pct > 0 and not tp1_hit:
                    tp1_level = entry_price * (1.0 + tp1_pct / 100.0)
                    if highs[i] >= tp1_level:
                        _close_position(i, max(opens[i], tp1_level), reason="tp1_50pct", fraction=0.5)
                        tp1_hit = True
                if pos_qty > 0 and tp2_pct > 0:
                    tp2_level = entry_price * (1.0 + tp2_pct / 100.0)
                    if highs[i] >= tp2_level:
                        _close_position(i, max(opens[i], tp2_level), reason="tp2_50pct", fraction=1.0)
                if pos_qty > 0:
                    peak_price = max(peak_price, highs[i])

        elif pos_qty < 0:
            sl_level = entry_price * (1.0 + stop_loss_pct / 100.0) if stop_loss_pct > 0 else float("inf")
            trail_level = trough_price * (1.0 + trailing_stop_pct / 100.0) if trailing_stop_pct > 0 else float("inf")
            eff_stop = min(sl_level, trail_level)
            if eff_stop < float("inf") and highs[i] >= eff_stop:
                reason = "trailing_stop" if trail_level <= sl_level and trailing_stop_pct > 0 else "stop_loss"
                _close_position(i, max(opens[i], eff_stop), reason=reason)
            else:
                if tp1_pct > 0 and not tp1_hit:
                    tp1_level = entry_price * (1.0 - tp1_pct / 100.0)
                    if lows[i] <= tp1_level:
                        _close_position(i, min(opens[i], tp1_level), reason="tp1_50pct", fraction=0.5)
                        tp1_hit = True
                if pos_qty < 0 and tp2_pct > 0:
                    tp2_level = entry_price * (1.0 - tp2_pct / 100.0)
                    if lows[i] <= tp2_level:
                        _close_position(i, min(opens[i], tp2_level), reason="tp2_50pct", fraction=1.0)
                if pos_qty < 0:
                    trough_price = min(trough_price, lows[i])

        # Mark-to-market at bar close
        equity_values.append(cash + pos_qty * closes[i])

    # Close any open position at final bar close so trade log reconciles with final equity
    if pos_qty != 0.0:
        _close_position(n - 1, closes[-1], reason="end_of_data")
        equity_values[-1] = cash

    equity_curve = pd.Series(equity_values, index=timestamps, name="equity")
    drawdown_curve = compute_drawdown(equity_curve)
    periods_per_year = infer_periods_per_year(timeframe, cfg.asset_class)
    metrics = compute_metrics(
        equity_curve=equity_curve,
        trades=trades,
        initial_capital=initial_capital,
        periods_per_year=periods_per_year,
    )

    return BacktestResult(
        symbol=cfg.symbol,
        strategy_name=strategy.name,
        params=used_params,
        asset_config=cfg,
        df=sig_df,
        equity_curve=equity_curve,
        drawdown_curve=drawdown_curve,
        trades=trades,
        metrics=metrics,
    )
