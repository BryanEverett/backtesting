## Backtesting (starter)

This repo contains a small Python backtesting script for **daily stock strategies**.

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### macOS note (OpenSSL + yfinance)

If `yfinance` fails with SSL warnings about **LibreSSL**, install an OpenSSL-backed Python via Homebrew and recreate your venv:

```bash
brew install python@3.12
./scripts/bootstrap_venv.sh
```

Also note: Yahoo can return **HTTP 429 Too Many Requests**, which makes `yfinance` fail. If that happens, use the built-in fallback:

```bash
python backtest.py --symbol NVDA --data_source stooq --start 2015-01-01 --end 2025-01-01
```

### Run (SMA crossover)

- Using `yfinance` (downloads data):

```bash
python backtest.py --symbol AAPL --start 2015-01-01 --end 2025-01-01 --strategy sma_crossover --fast 20 --slow 100 --plot
```

- Using a local CSV (no download):

Your CSV should have a `Date` column and either `Adj Close` or `Close` (plus optional `Open/High/Low/Volume`).

```bash
python backtest.py --csv path/to/data.csv --strategy sma_crossover --fast 20 --slow 100 --plot
```

### Notes

- **No lookahead**: positions are shifted by 1 bar (signal on day *t* trades from day *t+1*).
- **Costs**: you can set `--commission_pct` and `--slippage_bps` to penalize turnover.

