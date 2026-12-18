# How to Install & Run Locally (macOS & Windows)

This guide shows how to install and run **TradingBackTester** locally in your browser on **macOS** or **Windows** — no login, no external database, and no Node.js required.

---

## Prerequisites
- **Python 3.11 or newer** (3.12 recommended)
- **Git** (to clone the repository)

---

## Option A: Fast Setup with `uv` (Recommended)

`uv` automatically installs the right Python version and all dependencies in seconds.

### macOS
1. Open **Terminal** and install `uv` (if not already installed):
   ```bash
   brew install uv
   # or: curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. Clone the repository and enter the folder:
   ```bash
   git clone https://github.com/CodeShiva87/TradingBackTester.git
   cd TradingBackTester
   ```
3. Install dependencies and launch the browser UI:
   ```bash
   uv sync
   uv run streamlit run app.py
   ```
4. Open **`http://localhost:8501`** in your browser.

### Windows (PowerShell)
1. Open **PowerShell** and install `uv`:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   *(Restart PowerShell after installing `uv` so it is on your `PATH`.)*
2. Clone the repository and enter the folder:
   ```powershell
   git clone https://github.com/CodeShiva87/TradingBackTester.git
   cd TradingBackTester
   ```
3. Install dependencies and launch the browser UI:
   ```powershell
   uv sync
   uv run streamlit run app.py
   ```
4. Open **`http://localhost:8501`** in your browser.

---

## Option B: Standard Python (`venv` + `pip`)

If you prefer not to install `uv`, you can use Python's built-in `venv`:

### macOS
```bash
git clone https://github.com/CodeShiva87/TradingBackTester.git
cd TradingBackTester
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
streamlit run app.py
```

### Windows (PowerShell)
```powershell
git clone https://github.com/CodeShiva87/TradingBackTester.git
cd TradingBackTester
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
streamlit run app.py
```

---

## Option C: Docker (Identical on Any OS)

If you have Docker Desktop installed on macOS, Windows, or Linux:
```bash
docker build -t trading-backtester .
docker run -p 8501:8501 trading-backtester
```
Then open **`http://localhost:8501`**.

---

## Running Tests
To verify everything is working on your machine:
```bash
uv sync --extra dev
uv run pytest -v
```

## Troubleshooting
- **Port 8501 already in use:** Run `uv run streamlit run app.py --server.port 8502`.
- **Stale cached market data:** Delete the `data_cache/` folder inside the project directory to force fresh downloads.
