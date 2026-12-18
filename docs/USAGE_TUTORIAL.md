# How to Use TradingBackTester

Welcome to **TradingBackTester** — a visual, no-login backtesting lab for **Stocks, Crypto, Gold, Silver, NSE Equities, and NSE Options**.

---

## 1. Launch the App
Start the local browser UI:
```bash
uv run streamlit run app.py
```
Your browser will open at `http://localhost:8501`.

---

## 2. Pick an Asset & Timeframe (Left Sidebar)
Under **1. Choose Asset & Market**:
- **Popular Assets:** Pick pre-configured symbols like **Gold (`GC=F`)**, **Silver (`SI=F`)**, **Bitcoin (`BTC/USDT`)**, **Apple (`AAPL`)**, **Nifty 50 (`^NSEI`)**, or **Reliance (`RELIANCE.NS`)**.
- **Custom Symbol:**
  - `yfinance`: US/global stocks, indices, commodities (`AAPL`, `GC=F`, `SI=F`, `^NSEI`)
  - `ccxt`: Crypto pairs (`BTC/USDT`, `ETH/USDT`, `SOL/USDT`)
  - `nse`: Indian NSE stocks via NSE MCP / `.NS` fallback (`RELIANCE`, `TCS`, `INFY`)
- **Upload CSV:** Drop in your own CSV file with `Date/Timestamp`, `Open`, `High`, `Low`, `Close`, and `Volume` columns.
- Choose your **Timeframe** (`1d`, `1wk`, `1h`, `15m`), **Starting Capital**, and **Start / End Date**.

---

## 3. Choose a Strategy & Play with Parameters
Under **2. Choose Strategy & Parameters**:
1. Select a strategy (e.g., **Chandelier Exit** or **SMA Crossover**).
2. **Quick Presets:** Click **Conservative**, **Balanced (Default)**, or **Aggressive** for instant starting points.
3. **Sliders & Controls:**
   - **ATR Lookback Period & ATR Multiplier:** Controls how tight or wide the Chandelier trailing stop is.
   - **Trade Direction:** `Long Only` (cash on exits) or `Long / Short` (trades both directions).
   - **Risk Management (optional, `0` = disabled):**
     - **Stop Loss %:** Hard stop loss from entry price.
     - **TP1 % (50% Exit):** Closes 50% of your position at Target 1.
     - **TP2 % (50% Exit):** Closes the remaining 50% at Target 2.
     - **Trailing Stop %:** Trails the best price reached since entry.
4. Every slider change updates the KPI cards, candlestick chart, stop lines, and equity curve immediately.

---

## 4. Explore the Main Tabs
- **📊 Price & Signals:** Interactive candlestick chart with strategy stop-line overlays, green Entry / red Exit markers, Portfolio Equity curve, and Drawdown %.
- **⚖️ Side-by-Side Compare:** Click **📌 Pin Run to Compare**, adjust your sliders, and compare multiple parameter sets on the same equity chart.
- **🔥 Find Best Range:** Pick any two numeric parameters (e.g., `ATR Lookback Period` vs. `ATR Multiplier`) and click **Run Parameter Sweep** to see a color-coded performance heatmap.
- **🧾 Trade Log:** Inspect every simulated trade (entry/exit timestamps, prices, quantity, PnL, exit reason) and download as CSV.
- **🎯 NSE Options Backtester:**
  - Uses free, official **NSE F&O Bhavcopy Archives** (cached locally in `data_cache/nse_fo/`).
  - **Signal-Driven (Sidebar Strategy):** Uses your active sidebar strategy (e.g., Chandelier Exit) on the underlying's daily spot price to buy/sell ATM Calls or Puts.
  - **DTE-Based (Always In):** Runs classic options structures like **Short Straddle**, **Short Strangle**, **Long Straddle**, **ATM Call Buy**, or **ATM Put Buy** with configurable OTM offset, DTE, lots, Stop Loss %, and Take Profit %.
- **🇮🇳 NSE MCP & Option Chain:**
  - **Discover NSE MCP Tools:** Connects to NSE's official Bhavcopy MCP server (`https://mcp.nseindia.in/bhavcopy/cm/mcp`).
  - **Fetch & Save Live Option Chain Snapshot:** Pulls the live NSE option chain and archives it to `data_cache/option_chains/`.

---

## 5. Headless CLI Usage
You can also run any backtest from the terminal:
```bash
uv run python cli.py --asset GC=F --strategy chandelier --timeframe 1d --param atr_period=22 --param atr_multiplier=3.0
```
Capture a live NSE option chain snapshot:
```bash
uv run python cli.py --record-option-chain NIFTY
```
