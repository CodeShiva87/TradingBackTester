"""Local browser UI (Streamlit) for non-technical strategy & parameter exploration."""

from __future__ import annotations

from pathlib import Path
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from backtester.data.base import normalize_ohlcv
from backtester.data.nse_fo_bhavcopy import fetch_fo_bhavcopy_range
from backtester.data.nse_provider import (
    NSE_MCP_BHAVCOPY_URL,
    NSEMCPClient,
    fetch_nse_option_chain,
    record_option_chain_snapshot,
)
from backtester.data.registry import POPULAR_ASSETS, get_provider
from backtester.engine.optimizer import run_parameter_grid
from backtester.engine.options_simulator import option_strategy_param_specs, run_options_backtest
from backtester.engine.simulator import run_backtest
from backtester.models import AssetClass, AssetConfig, ParamSpec
from backtester.strategies import STRATEGY_REGISTRY

st.set_page_config(
    page_title="TradingBackTester — Visual Strategy Lab",
    page_icon="📈",
    layout="wide",
)

if "pinned_runs" not in st.session_state:
    st.session_state.pinned_runs = []
if "active_preset_params" not in st.session_state:
    st.session_state.active_preset_params = {}


def _render_param_control(spec: ParamSpec, initial_value: Any, key_prefix: str) -> Any:
    """Auto-generate a Streamlit widget from a strategy's ParamSpec."""
    widget_key = f"{key_prefix}_{spec.name}"
    if spec.type == "int":
        return st.sidebar.slider(
            spec.label,
            min_value=int(spec.min_val) if spec.min_val is not None else 1,
            max_value=int(spec.max_val) if spec.max_val is not None else 200,
            value=int(initial_value),
            step=int(spec.step) if spec.step is not None else 1,
            help=spec.tooltip,
            key=widget_key,
        )
    if spec.type == "float":
        return st.sidebar.slider(
            spec.label,
            min_value=float(spec.min_val) if spec.min_val is not None else 0.1,
            max_value=float(spec.max_val) if spec.max_val is not None else 10.0,
            value=float(initial_value),
            step=float(spec.step) if spec.step is not None else 0.1,
            help=spec.tooltip,
            key=widget_key,
        )
    if spec.type == "bool":
        return st.sidebar.checkbox(
            spec.label,
            value=bool(initial_value),
            help=spec.tooltip,
            key=widget_key,
        )
    if spec.type == "select" and spec.options:
        idx = spec.options.index(initial_value) if initial_value in spec.options else 0
        return st.sidebar.selectbox(
            spec.label,
            options=spec.options,
            index=idx,
            help=spec.tooltip,
            key=widget_key,
        )
    return st.sidebar.text_input(spec.label, value=str(initial_value), help=spec.tooltip, key=widget_key)


@st.cache_data(ttl=900, show_spinner="Fetching market data...")
def _load_market_data(provider_name: str, symbol: str, timeframe: str, start: str, end: str) -> pd.DataFrame:
    provider = get_provider(provider_name)
    return provider.fetch_ohlcv(symbol=symbol, timeframe=timeframe, start=start, end=end, use_cache=True)


st.title("📈 TradingBackTester — Visual Strategy Lab")
st.caption("Test any strategy across Stocks, Crypto, Gold, Silver, or NSE data — no coding or login required.")

# ---------------- Sidebar: Asset & Strategy ----------------
st.sidebar.header("1. Choose Asset & Market")
asset_mode = st.sidebar.radio(
    "Data Source",
    ["Popular Assets", "Custom Symbol", "Upload CSV"],
    horizontal=True,
)

uploaded_df: pd.DataFrame | None = None
if asset_mode == "Popular Assets":
    labels = [a.label for a in POPULAR_ASSETS]
    selected_label = st.sidebar.selectbox("Asset", labels, index=0)
    chosen = next(a for a in POPULAR_ASSETS if a.label == selected_label)
    symbol = chosen.symbol
    provider_name = chosen.provider
    asset_class = chosen.asset_class
elif asset_mode == "Custom Symbol":
    provider_name = st.sidebar.selectbox(
        "Provider",
        ["yfinance", "ccxt", "nse"],
        help="yfinance: US/Global Stocks, Gold (GC=F), Silver (SI=F). ccxt: Crypto (BTC/USDT). nse: NSE India.",
    )
    default_sym = "GC=F" if provider_name == "yfinance" else ("BTC/USDT" if provider_name == "ccxt" else "RELIANCE.NS")
    symbol = st.sidebar.text_input("Symbol", value=default_sym)
    asset_class = None
else:
    uploaded_file = st.sidebar.file_uploader("Upload OHLCV CSV", type=["csv"])
    symbol = uploaded_file.name if uploaded_file else "CUSTOM.csv"
    provider_name = "csv"
    asset_class = AssetClass.STOCK
    if uploaded_file is not None:
        raw_csv = pd.read_csv(uploaded_file)
        for col in ("timestamp", "date", "datetime", "time", "Date", "Timestamp"):
            if col in raw_csv.columns:
                raw_csv[col] = pd.to_datetime(raw_csv[col], utc=True)
                raw_csv = raw_csv.set_index(col)
                break
        uploaded_df = normalize_ohlcv(raw_csv)

col_tf, col_cap = st.sidebar.columns(2)
timeframe = col_tf.selectbox("Timeframe", ["1d", "1wk", "1h", "15m"], index=0)
initial_capital = col_cap.number_input("Starting Capital", min_value=1000.0, value=100_000.0, step=10_000.0)

default_start = date.today() - timedelta(days=365 * 2)
col_d1, col_d2 = st.sidebar.columns(2)
start_date = col_d1.date_input("Start Date", value=default_start)
end_date = col_d2.date_input("End Date", value=date.today())

st.sidebar.divider()
st.sidebar.header("2. Choose Strategy & Parameters")
strategy_ids = list(STRATEGY_REGISTRY.keys())
selected_strategy_id = st.sidebar.selectbox(
    "Strategy",
    strategy_ids,
    format_func=lambda sid: STRATEGY_REGISTRY[sid].name,
)
strategy = STRATEGY_REGISTRY[selected_strategy_id]
st.sidebar.info(strategy.description)

# Presets
presets = strategy.presets()
if presets:
    st.sidebar.markdown("**Quick Presets:**")
    preset_cols = st.sidebar.columns(len(presets))
    for idx, preset in enumerate(presets):
        if preset_cols[idx].button(preset.name, help=preset.description, use_container_width=True):
            st.session_state.active_preset_params[selected_strategy_id] = dict(preset.params)
            for k, v in preset.params.items():
                st.session_state[f"param_{selected_strategy_id}_{k}"] = v
            st.rerun()

preset_overrides = st.session_state.active_preset_params.get(selected_strategy_id, {})
current_params: dict[str, Any] = {}
for spec in strategy.param_specs():
    init_val = preset_overrides.get(spec.name, spec.default)
    current_params[spec.name] = _render_param_control(spec, init_val, f"param_{selected_strategy_id}")

with st.sidebar.expander("Execution Costs (Optional)"):
    commission_pct = st.number_input("Commission (% per trade side)", min_value=0.0, max_value=2.0, value=0.10, step=0.05) / 100.0
    slippage_bps = st.number_input("Slippage (bps)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)

# ---------------- Load Data & Run Backtest ----------------
if asset_mode == "Upload CSV":
    if uploaded_df is None or uploaded_df.empty:
        st.warning("Upload a CSV file with Date/Timestamp, Open, High, Low, Close, Volume columns to begin.")
        st.stop()
    df = uploaded_df
else:
    try:
        df = _load_market_data(
            provider_name=provider_name,
            symbol=symbol,
            timeframe=timeframe,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
        )
    except Exception as exc:
        st.error(f"Could not load data for `{symbol}` via `{provider_name}`: {exc}")
        st.stop()

if df.empty:
    st.warning(f"No historical bars found for `{symbol}` in the selected date range.")
    st.stop()

base_cfg = AssetConfig.for_symbol(symbol, asset_class=asset_class)
asset_cfg = AssetConfig(
    symbol=base_cfg.symbol,
    asset_class=base_cfg.asset_class,
    lot_size=base_cfg.lot_size,
    allow_fractional=base_cfg.allow_fractional,
    commission_pct=commission_pct,
    slippage_bps=slippage_bps,
    currency=base_cfg.currency,
)

result = run_backtest(
    df=df,
    strategy=strategy,
    params=current_params,
    asset_config=asset_cfg,
    initial_capital=initial_capital,
    timeframe=timeframe,
)
m = result.metrics
curr_sym = "₹" if asset_cfg.currency == "INR" else "$"

# ---------------- KPI Cards ----------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Final Value", f"{curr_sym}{m['final_equity']:,.0f}", f"{m['total_return_pct']:+.2f}%")
k2.metric("Annual Return (CAGR)", f"{m['cagr_pct']:.2f}%")
k3.metric("Worst Drop (Max DD)", f"{m['max_drawdown_pct']:.2f}%")
k4.metric("Win Rate", f"{m['win_rate_pct']:.1f}%", f"{int(m['total_trades'])} trades")
k5.metric("Sharpe Ratio", f"{m['sharpe_ratio']:.2f}", f"PF: {m['profit_factor']:.2f}")

# Pin button for side-by-side comparison
pin_col, clear_col, _ = st.columns([1.2, 1.2, 4])
param_summary = ", ".join(f"{k}={v}" for k, v in current_params.items())
if pin_col.button("📌 Pin Run to Compare"):
    st.session_state.pinned_runs.append(
        {
            "label": f"{strategy.name} ({param_summary})",
            "equity": result.equity_curve,
            "metrics": m,
        }
    )
if st.session_state.pinned_runs and clear_col.button("Clear Pinned"):
    st.session_state.pinned_runs = []

# ---------------- Main Tabs ----------------
tab_chart, tab_compare, tab_opt, tab_trades, tab_options_bt, tab_nse, tab_tutorial = st.tabs(
    [
        "📊 Price & Signals",
        "⚖️ Side-by-Side Compare",
        "🔥 Find Best Range",
        "🧾 Trade Log",
        "🎯 NSE Options Backtester",
        "🇮🇳 NSE MCP & Option Chain",
        "📖 Tutorial",
    ]
)

with tab_chart:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.58, 0.24, 0.18],
        subplot_titles=(f"{symbol} — {strategy.name}", "Portfolio Equity", "Drawdown (%)"),
    )

    fig.add_trace(
        go.Candlestick(
            x=result.df.index,
            open=result.df["open"],
            high=result.df["high"],
            low=result.df["low"],
            close=result.df["close"],
            name="Price",
        ),
        row=1,
        col=1,
    )

    for col_name in strategy.overlay_columns():
        if col_name in result.df.columns:
            fig.add_trace(
                go.Scatter(
                    x=result.df.index,
                    y=result.df[col_name],
                    mode="lines",
                    name=col_name,
                    line={"width": 1.5},
                ),
                row=1,
                col=1,
            )

    if result.trades:
        entry_x = [t.entry_time for t in result.trades]
        entry_y = [t.entry_price for t in result.trades]
        exit_x = [t.exit_time for t in result.trades]
        exit_y = [t.exit_price for t in result.trades]
        fig.add_trace(
            go.Scatter(
                x=entry_x,
                y=entry_y,
                mode="markers",
                name="Entry",
                marker={"symbol": "triangle-up", "size": 10, "color": "#00c853"},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=exit_x,
                y=exit_y,
                mode="markers",
                name="Exit",
                marker={"symbol": "triangle-down", "size": 10, "color": "#ff5252"},
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=result.equity_curve.index,
            y=result.equity_curve.values,
            mode="lines",
            name="Equity",
            line={"color": "#2962ff", "width": 2},
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=result.drawdown_curve.index,
            y=result.drawdown_curve.values,
            mode="lines",
            fill="tozeroy",
            name="Drawdown %",
            line={"color": "#ff5252", "width": 1.5},
        ),
        row=3,
        col=1,
    )

    fig.update_layout(height=780, xaxis_rangeslider_visible=False, template="plotly_dark", margin={"t": 40, "b": 20})
    st.plotly_chart(fig, use_container_width=True)

with tab_compare:
    if not st.session_state.pinned_runs:
        st.info("Click **📌 Pin Run to Compare** above, then adjust the sliders to compare multiple parameter sets side by side.")
    else:
        comp_fig = go.Figure()
        comp_fig.add_trace(
            go.Scatter(
                x=result.equity_curve.index,
                y=result.equity_curve.values,
                mode="lines",
                name=f"Current ({param_summary})",
                line={"width": 2.5},
            )
        )
        summary_rows = [{"Run": f"Current ({param_summary})", **m}]
        for idx, run in enumerate(st.session_state.pinned_runs):
            comp_fig.add_trace(
                go.Scatter(
                    x=run["equity"].index,
                    y=run["equity"].values,
                    mode="lines",
                    name=f"#{idx + 1}: {run['label']}",
                )
            )
            summary_rows.append({"Run": f"#{idx + 1}: {run['label']}", **run["metrics"]})
        comp_fig.update_layout(height=420, template="plotly_dark", title="Equity Curve Comparison")
        st.plotly_chart(comp_fig, use_container_width=True)
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

with tab_opt:
    numeric_specs = [s for s in strategy.param_specs() if s.type in {"int", "float"}]
    if len(numeric_specs) < 2:
        st.info("This strategy needs at least two numeric parameters for a 2D heatmap sweep.")
    else:
        st.write("Automatically test a range of values for two parameters to spot stable, profitable zones.")
        c1, c2, c3 = st.columns(3)
        px_spec = c1.selectbox("Horizontal Parameter (X)", numeric_specs, index=0, format_func=lambda s: s.label)
        py_spec = c2.selectbox("Vertical Parameter (Y)", numeric_specs, index=1, format_func=lambda s: s.label)
        target_metric = c3.selectbox("Optimize For", ["sharpe_ratio", "total_return_pct", "profit_factor", "max_drawdown_pct"])

        if st.button("🔥 Run Parameter Sweep", type="primary"):
            with st.spinner("Running parameter grid..."):
                if px_spec.type == "int":
                    vals_x = sorted(set(int(v) for v in np.linspace(px_spec.min_val, px_spec.max_val, 8)))
                else:
                    vals_x = [round(float(v), 2) for v in np.linspace(px_spec.min_val, px_spec.max_val, 8)]

                if py_spec.type == "int":
                    vals_y = sorted(set(int(v) for v in np.linspace(py_spec.min_val, py_spec.max_val, 8)))
                else:
                    vals_y = [round(float(v), 2) for v in np.linspace(py_spec.min_val, py_spec.max_val, 8)]

                pivot = run_parameter_grid(
                    df=df,
                    strategy=strategy,
                    param_x=px_spec.name,
                    values_x=vals_x,
                    param_y=py_spec.name,
                    values_y=vals_y,
                    base_params=current_params,
                    asset_config=asset_cfg,
                    initial_capital=initial_capital,
                    timeframe=timeframe,
                    metric=target_metric,
                )
                heat = go.Figure(
                    data=go.Heatmap(
                        z=pivot.values,
                        x=[str(x) for x in pivot.columns],
                        y=[str(y) for y in pivot.index],
                        colorscale="Viridis",
                        text=np.round(pivot.values, 2),
                        texttemplate="%{text}",
                    )
                )
                heat.update_layout(
                    height=480,
                    template="plotly_dark",
                    xaxis_title=px_spec.label,
                    yaxis_title=py_spec.label,
                    title=f"{target_metric} Heatmap",
                )
                st.plotly_chart(heat, use_container_width=True)

with tab_trades:
    if not result.trades:
        st.info("No trades were executed with the current parameters.")
    else:
        trades_df = pd.DataFrame([vars(t) for t in result.trades])
        st.dataframe(trades_df, use_container_width=True)
        csv_bytes = trades_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Trade Log (CSV)",
            data=csv_bytes,
            file_name=f"{symbol}_{strategy.id}_trades.csv",
            mime="text/csv",
        )

with tab_options_bt:
    st.subheader("🎯 Daily NSE Options Backtester (Official F&O Bhavcopy Archives)")
    st.caption(
        "100% free & open historical daily option chains from NSE archives (including expired strikes). "
        "Downloads are cached locally in `data_cache/nse_fo/`."
    )
    oc1, oc2, oc3, oc4 = st.columns(4)
    fo_symbol = oc1.selectbox("Underlying Symbol", ["NIFTY", "BANKNIFTY", "FINNIFTY", "RELIANCE", "TCS", "HDFCBANK"], index=0)
    fo_start = oc2.date_input("F&O Start Date", value=date.today() - timedelta(days=45), key="fo_start")
    fo_end = oc3.date_input("F&O End Date", value=date.today(), key="fo_end")
    fo_cap = oc4.number_input("Options Capital (₹)", min_value=50_000.0, value=500_000.0, step=50_000.0, key="fo_cap")

    opt_specs = option_strategy_param_specs()
    opt_cols = st.columns(4)
    opt_params: dict[str, Any] = {}
    for idx, spec in enumerate(opt_specs):
        col = opt_cols[idx % 4]
        w_key = f"opt_{spec.name}"
        if spec.type == "select" and spec.options:
            opt_params[spec.name] = col.selectbox(spec.label, spec.options, index=0, help=spec.tooltip, key=w_key)
        elif spec.type == "int":
            opt_params[spec.name] = col.slider(
                spec.label,
                min_value=int(spec.min_val),
                max_value=int(spec.max_val),
                value=int(spec.default),
                step=int(spec.step),
                help=spec.tooltip,
                key=w_key,
            )
        else:
            opt_params[spec.name] = col.slider(
                spec.label,
                min_value=float(spec.min_val),
                max_value=float(spec.max_val),
                value=float(spec.default),
                step=float(spec.step),
                help=spec.tooltip,
                key=w_key,
            )

    if opt_params.get("entry_mode") == "Signal-Driven (Sidebar Strategy)":
        st.info(f"Using sidebar strategy **{strategy.name}** (`{param_summary}`) to drive option entries & exits.")

    if st.button("🚀 Run NSE Options Backtest", type="primary"):
        with st.spinner(f"Fetching NSE F&O Bhavcopy archives for {fo_symbol}..."):
            try:
                fo_df = fetch_fo_bhavcopy_range(fo_symbol, fo_start, fo_end)
                if fo_df.empty:
                    st.warning("No F&O Bhavcopy data found for the selected symbol and date range.")
                else:
                    opt_res = run_options_backtest(
                        fo_df,
                        params=opt_params,
                        initial_capital=fo_cap,
                        signal_strategy=strategy,
                        strategy_params=current_params,
                    )
                    om = opt_res["metrics"]
                    ok1, ok2, ok3, ok4 = st.columns(4)
                    ok1.metric("Final Capital", f"₹{om['final_equity']:,.0f}", f"{om['total_return_pct']:+.2f}%")
                    ok2.metric("Worst Drop (Max DD)", f"{om['max_drawdown_pct']:.2f}%")
                    ok3.metric("Win Rate", f"{om['win_rate_pct']:.1f}%", f"{int(om['total_trades'])} trades")
                    ok4.metric("Sharpe Ratio", f"{om['sharpe_ratio']:.2f}", f"PF: {om['profit_factor']:.2f}")

                    if not opt_res["equity_curve"].empty:
                        opt_fig = go.Figure()
                        opt_fig.add_trace(
                            go.Scatter(
                                x=opt_res["equity_curve"].index,
                                y=opt_res["equity_curve"].values,
                                mode="lines+markers",
                                name="Options Equity (₹)",
                                line={"color": "#00c853", "width": 2},
                            )
                        )
                        opt_fig.update_layout(height=360, template="plotly_dark", title=f"{fo_symbol} Options Equity Curve")
                        st.plotly_chart(opt_fig, use_container_width=True)

                    if opt_res["trades"]:
                        opt_trades_df = pd.DataFrame([vars(t) for t in opt_res["trades"]])
                        st.dataframe(opt_trades_df, use_container_width=True)
                        st.download_button(
                            "⬇️ Download Options Trade Log (CSV)",
                            data=opt_trades_df.to_csv(index=False).encode("utf-8"),
                            file_name=f"{fo_symbol}_options_trades.csv",
                            mime="text/csv",
                        )
                    else:
                        st.info("No completed option trades in this date range.")
            except Exception as exc:
                st.error(f"Options backtest failed: {exc}")

with tab_nse:
    st.subheader("NSE MCP Server & Option Chain Snapshots")
    st.markdown(
        f"Official NSE Bhavcopy MCP endpoint: `{NSE_MCP_BHAVCOPY_URL}` (up to 5 years of EOD cash-market data)."
    )
    col_mcp, col_oc = st.columns(2)
    with col_mcp:
        if st.button("Discover NSE MCP Tools"):
            try:
                tools = NSEMCPClient().list_tools()
                st.json(tools)
            except Exception as exc:
                st.error(f"Could not reach NSE MCP server: {exc}")

    with col_oc:
        oc_symbol = st.text_input("Option Chain Symbol", value="NIFTY")
        if st.button("Fetch & Save Live Option Chain Snapshot"):
            try:
                oc_df = fetch_nse_option_chain(oc_symbol)
                saved = record_option_chain_snapshot(oc_symbol)
                st.success(f"Saved {len(oc_df)} option legs to `{saved}`")
                st.dataframe(oc_df.head(30), use_container_width=True)
            except Exception as exc:
                st.error(f"Option chain fetch failed: {exc}")

with tab_tutorial:
    tutorial_path = Path(__file__).parent / "docs" / "USAGE_TUTORIAL.md"
    if tutorial_path.exists():
        st.markdown(tutorial_path.read_text(encoding="utf-8"))
    else:
        st.info("Tutorial file not found at `docs/USAGE_TUTORIAL.md`.")
