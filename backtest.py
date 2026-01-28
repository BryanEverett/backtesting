"""
Minimal stock backtester (daily bars).

Features:
- Load data from CSV or (optionally) yfinance
- Example strategy: SMA crossover
- Costs: commission_pct + slippage_bps applied on position changes (turnover)
- Metrics: total return, CAGR, vol, Sharpe, max drawdown, trades

How it works (high level):
- Load price history (CSV / yfinance / Stooq)
- Build a *position* series from a strategy (e.g., SMA crossover -> 1 = long, 0 = flat)
- Convert prices into daily returns
- Apply the position to returns, subtract trading costs on position changes
- Compound into an equity curve
- Compute summary stats and (optionally) plot/export trades
"""

from __future__ import annotations

# Standard library imports (CLI parsing, basic types, timing for retry backoff)
import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

# Third-party numerical stack (vectorized computations + time series handling)
import numpy as np
import pandas as pd


# =========================
# Date / input normalization
# =========================
def _parse_date(s: Optional[str]) -> Optional[pd.Timestamp]:
    # Convert "YYYY-MM-DD" strings into timezone-naive pandas Timestamps for filtering.
    if not s:
        return None
    return pd.to_datetime(s).tz_localize(None)


# ==========================
# Data loading (CSV / Yahoo / Stooq)
# ==========================
def load_prices_csv(path: str) -> pd.DataFrame:
    # Load a CSV file into a DataFrame indexed by Date.
    # Expected columns: Date + (Adj Close or Close). Other OHLCV columns are optional.
    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError("CSV must include a 'Date' column.")
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.sort_values("Date").set_index("Date")

    # Normalize common column names
    rename_map = {}
    for c in df.columns:
        if c.lower() == "adj close":
            rename_map[c] = "Adj Close"
        elif c.lower() == "close":
            rename_map[c] = "Close"
        elif c.lower() == "open":
            rename_map[c] = "Open"
        elif c.lower() == "high":
            rename_map[c] = "High"
        elif c.lower() == "low":
            rename_map[c] = "Low"
        elif c.lower() == "volume":
            rename_map[c] = "Volume"
    if rename_map:
        df = df.rename(columns=rename_map)

    if "Adj Close" not in df.columns and "Close" not in df.columns:
        raise ValueError("CSV must include either 'Adj Close' or 'Close' column.")

    return df


def load_prices_yfinance(symbol: str, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    # Download OHLCV data from Yahoo Finance via yfinance.
    # Note: Yahoo can rate limit (HTTP 429). See load_prices_yfinance_with_retries().
    try:
        import yfinance as yf  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "yfinance is not available. Install dependencies with: pip install -r requirements.txt"
        ) from e

    # yfinance returns a DataFrame indexed by date with Open/High/Low/Close/Adj Close/Volume.
    df = yf.download(symbol, start=start, end=end, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise ValueError(
            f"No data returned for symbol={symbol}. "
            "If you're seeing Yahoo rate limits (HTTP 429) or SSL issues, try: --data_source stooq"
        )

    # Ensure the index is timezone-naive for consistent filtering/printing.
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def load_prices_yfinance_with_retries(
    symbol: str,
    start: Optional[str],
    end: Optional[str],
    retries: int,
    backoff_seconds: float,
) -> pd.DataFrame:
    """
    yfinance can fail if Yahoo returns HTTP 429 (Too Many Requests).
    We retry with exponential backoff when that happens.
    """
    # yfinance is already a dependency; requests comes via yfinance.
    import requests  # type: ignore

    # A lightweight endpoint we can probe to detect rate limiting (429).
    chart_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"range": "1mo", "interval": "1d"}

    # We'll keep the last error so we can raise something meaningful if we exhaust retries.
    last_err: Optional[Exception] = None
    attempts = max(1, retries + 1)

    for attempt in range(attempts):
        try:
            # Attempt the real yfinance download.
            return load_prices_yfinance(symbol=symbol, start=start, end=end)
        except Exception as e:
            last_err = e
            # Best-effort: detect 429 so we can back off and try again.
            status = None
            try:
                r = requests.get(chart_url, params=params, timeout=20)
                status = r.status_code
            except Exception:
                status = None

            is_last = attempt >= attempts - 1
            if status != 429 or is_last:
                # If it's not a 429 (or we have no evidence it is), don't hide the real error.
                raise

            # Exponential backoff: base * 2^attempt
            sleep_s = backoff_seconds * (2**attempt)
            time.sleep(sleep_s)

    raise last_err or RuntimeError("yfinance failed unexpectedly.")


def load_prices_stooq(symbol: str) -> pd.DataFrame:
    """
    Load daily data from Stooq (free CSV endpoint).
    For US equities, Stooq uses the suffix '.us' (e.g. NVDA.US).
    """
    # Stooq is a helpful fallback when Yahoo is rate-limited or blocked.
    s = symbol.strip()
    if not s:
        raise ValueError("symbol is required.")
    stooq_symbol = s.lower()
    if "." not in stooq_symbol:
        stooq_symbol = f"{stooq_symbol}.us"

    url = f"https://stooq.com/q/d/l/?s={stooq_symbol}&i=d"
    df = pd.read_csv(url)
    if df is None or df.empty:
        raise ValueError(f"No data returned from Stooq for symbol={symbol} (mapped to {stooq_symbol}).")

    if "Date" not in df.columns:
        raise ValueError("Unexpected Stooq format: missing 'Date' column.")

    # Convert Date to datetime and set it as the index so downstream logic is consistent.
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.sort_values("Date").set_index("Date")
    return df


def choose_price_series(df: pd.DataFrame) -> pd.Series:
    # Choose which price column to use for returns.
    # Preference: Adj Close (accounts for splits/dividends) -> Close.
    if "Adj Close" in df.columns:
        s = df["Adj Close"].copy()
    elif "Close" in df.columns:
        s = df["Close"].copy()
    else:
        raise ValueError("Need 'Adj Close' or 'Close' to compute returns.")

    # Coerce to numeric and drop missing/invalid rows.
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        raise ValueError("No valid prices after cleaning.")
    return s


# ==========================
# Backtest configuration + outputs
# ==========================
@dataclass(frozen=True)
class BacktestConfig:
    # All the knobs that affect how the equity curve is computed.
    initial_cash: float = 10_000.0
    commission_pct: float = 0.0  # e.g. 0.001 = 10 bps per trade
    slippage_bps: float = 0.0  # e.g. 5 = 5 bps per trade
    annual_trading_days: int = 252


@dataclass(frozen=True)
class BacktestResult:
    # Primary artifacts you typically want from a backtest run.
    equity: pd.Series
    position: pd.Series
    strategy_returns: pd.Series
    benchmark_returns: pd.Series
    trades: pd.DataFrame
    metrics: dict


# ==========================
# Strategy: signals -> positions
# ==========================
def sma_crossover_positions(prices: pd.Series, fast: int, slow: int) -> pd.Series:
    # SMA crossover:
    # - Compute fast and slow moving averages of price
    # - Go long when fast SMA > slow SMA, otherwise flat
    # - Shift by 1 day to avoid lookahead bias (signal on day t trades on day t+1)
    if fast <= 0 or slow <= 0:
        raise ValueError("fast and slow must be positive integers.")
    if fast >= slow:
        raise ValueError("fast must be < slow for SMA crossover.")

    sma_fast = prices.rolling(fast).mean()
    sma_slow = prices.rolling(slow).mean()

    raw = (sma_fast > sma_slow).astype(float)  # 1.0 long, 0.0 flat
    pos = raw.shift(1).fillna(0.0)  # shift to avoid lookahead
    pos.name = "position"
    return pos


# ==========================
# Performance / risk metrics
# ==========================
def _max_drawdown(equity: pd.Series) -> float:
    # Max drawdown is the worst peak-to-trough decline in the equity curve.
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def _cagr(equity: pd.Series) -> float:
    # CAGR: compound annual growth rate over the backtest period.
    if len(equity) < 2:
        return 0.0
    start = equity.index[0]
    end = equity.index[-1]
    years = max((end - start).days / 365.25, 1e-9)
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def _annualized_vol(daily_returns: pd.Series, trading_days: int) -> float:
    # Annualized volatility computed from daily return standard deviation.
    r = daily_returns.dropna()
    if r.empty:
        return 0.0
    return float(r.std(ddof=0) * np.sqrt(trading_days))


def _sharpe(daily_returns: pd.Series, trading_days: int, risk_free: float = 0.0) -> float:
    # Sharpe ratio using daily returns and an optional annual risk-free rate.
    r = daily_returns.dropna()
    if r.empty:
        return 0.0
    rf_daily = (1.0 + risk_free) ** (1.0 / trading_days) - 1.0
    excess = r - rf_daily
    denom = excess.std(ddof=0)
    if denom == 0:
        return 0.0
    return float((excess.mean() / denom) * np.sqrt(trading_days))


# ==========================
# Trade extraction (approximate)
# ==========================
def _extract_trades(position: pd.Series, prices: pd.Series) -> pd.DataFrame:
    # Convert a position series (0/1) into a list of entry/exit pairs for reporting.
    # This is "approximate" because we assume we trade at the same day's price used in `prices`
    # (in reality you might trade at open, next close, VWAP, etc.).
    pos = position.fillna(0.0)
    delta = pos.diff().fillna(pos)
    entries = delta[delta > 0].index
    exits = delta[delta < 0].index

    # Pair up entries/exits (long-only). If we end in a position, close on last bar for reporting.
    trades = []
    exit_iter = iter(exits)
    current_exit = next(exit_iter, None)
    for entry_dt in entries:
        while current_exit is not None and current_exit <= entry_dt:
            current_exit = next(exit_iter, None)
        if current_exit is None:
            exit_dt = pos.index[-1]
        else:
            exit_dt = current_exit
            current_exit = next(exit_iter, None)

        # Record entry/exit prices and trade-level return.
        entry_px = float(prices.loc[entry_dt])
        exit_px = float(prices.loc[exit_dt])
        trades.append(
            {
                "entry_date": entry_dt,
                "exit_date": exit_dt,
                "entry_price": entry_px,
                "exit_price": exit_px,
                "return": (exit_px / entry_px) - 1.0 if entry_px else np.nan,
            }
        )

    out = pd.DataFrame(trades)
    if not out.empty:
        # Convenience field: how long each trade was held.
        out["duration_days"] = (out["exit_date"] - out["entry_date"]).dt.days
    return out


# ==========================
# Backtest engine (positions + prices -> equity + stats)
# ==========================
def run_backtest(
    prices: pd.Series,
    position: pd.Series,
    cfg: BacktestConfig,
    risk_free: float = 0.0,
) -> BacktestResult:
    # Ensure everything is aligned on the same date index and in ascending time order.
    prices = prices.copy().sort_index()
    # Clip to [0,1] because this simple engine is long-only (0 = flat, 1 = fully invested).
    position = position.reindex(prices.index).fillna(0.0).clip(lower=0.0, upper=1.0)

    # "Benchmark" here just means the asset's own daily returns (buy-and-hold returns of the series).
    benchmark_returns = prices.pct_change().fillna(0.0)

    # Turnover approximates "how much we traded" each day (absolute position change).
    # Example: 0 -> 1 is 1.0 turnover (enter), 1 -> 0 is 1.0 (exit).
    turnover = position.diff().abs().fillna(position.abs())
    # Costs are applied per unit of turnover (commission as fraction + slippage in bps).
    cost_per_turnover = cfg.commission_pct + (cfg.slippage_bps / 10_000.0)
    costs = turnover * cost_per_turnover

    # Strategy returns:
    # - Earn the asset return on days we are in the market (position=1)
    # - Pay costs on days when we change position
    strategy_returns = (position * benchmark_returns) - costs
    strategy_returns = strategy_returns.fillna(0.0)

    # Compound daily returns into an equity curve starting from initial cash.
    equity = cfg.initial_cash * (1.0 + strategy_returns).cumprod()
    equity.name = "equity"

    # Optional trade list (useful for debugging/reporting).
    trades = _extract_trades(position, prices)

    # Summary statistics.
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    cagr = _cagr(equity)
    vol = _annualized_vol(strategy_returns, cfg.annual_trading_days)
    sharpe = _sharpe(strategy_returns, cfg.annual_trading_days, risk_free=risk_free)
    mdd = _max_drawdown(equity)

    # All metrics returned as a dict for easy printing/JSON export if you add it later.
    metrics = {
        "start": str(prices.index[0].date()),
        "end": str(prices.index[-1].date()),
        "bars": int(len(prices)),
        "initial_cash": float(cfg.initial_cash),
        "final_equity": float(equity.iloc[-1]),
        "total_return": total_return,
        "cagr": cagr,
        "annualized_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "trades": int(len(trades)),
        "commission_pct": float(cfg.commission_pct),
        "slippage_bps": float(cfg.slippage_bps),
    }

    return BacktestResult(
        equity=equity,
        position=position,
        strategy_returns=strategy_returns,
        benchmark_returns=benchmark_returns,
        trades=trades,
        metrics=metrics,
    )


def _print_metrics(metrics: dict) -> None:
    # Pretty-print the summary stats from BacktestResult.metrics.
    def pct(x: float) -> str:
        return f"{x * 100:,.2f}%"

    print("=== Backtest Summary ===")
    print(f"Period: {metrics['start']} -> {metrics['end']} ({metrics['bars']} bars)")
    print(f"Initial: ${metrics['initial_cash']:,.2f}")
    print(f"Final:   ${metrics['final_equity']:,.2f}")
    print(f"Total return: {pct(metrics['total_return'])}")
    print(f"CAGR:        {pct(metrics['cagr'])}")
    print(f"Vol (ann.):   {pct(metrics['annualized_vol'])}")
    print(f"Sharpe:      {metrics['sharpe']:,.2f}")
    print(f"Max DD:      {pct(metrics['max_drawdown'])}")
    print(f"Trades:      {metrics['trades']}")
    print(f"Costs:       commission_pct={metrics['commission_pct']}, slippage_bps={metrics['slippage_bps']}")


# ==========================
# CLI entrypoint
# ==========================
def main(argv: list[str]) -> int:
    # Parse command-line args, load data, run a chosen strategy, then print/plot results.
    p = argparse.ArgumentParser(description="Minimal daily stock backtester.")

    # Exactly one data source must be provided: CSV OR (symbol + data_source).
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="Path to CSV with Date + (Adj Close or Close).")
    src.add_argument("--symbol", type=str, help="Ticker symbol to download via yfinance (e.g. AAPL).")
    p.add_argument(
        "--data_source",
        type=str,
        default="yfinance",
        choices=["yfinance", "stooq"],
        help="Data source when using --symbol. If yfinance fails on your machine, use stooq.",
    )
    p.add_argument(
        "--yfinance_retries",
        type=int,
        default=5,
        help="Retries when --data_source yfinance is rate-limited (HTTP 429).",
    )
    p.add_argument(
        "--yfinance_backoff_seconds",
        type=float,
        default=5.0,
        help="Base backoff seconds for yfinance retries (exponential).",
    )

    p.add_argument("--start", type=str, default=None, help="Start date (YYYY-MM-DD) for yfinance or to filter CSV.")
    p.add_argument("--end", type=str, default=None, help="End date (YYYY-MM-DD) for yfinance or to filter CSV.")

    # Strategy selection + parameters.
    p.add_argument("--strategy", type=str, default="sma_crossover", choices=["sma_crossover"])
    p.add_argument("--fast", type=int, default=20, help="Fast SMA window (strategy=sma_crossover).")
    p.add_argument("--slow", type=int, default=100, help="Slow SMA window (strategy=sma_crossover).")

    # Portfolio / cost parameters.
    p.add_argument("--cash", type=float, default=10_000.0, help="Initial cash.")
    p.add_argument("--commission_pct", type=float, default=0.0, help="Commission as fraction per turnover (e.g. 0.001=10bps).")
    p.add_argument("--slippage_bps", type=float, default=0.0, help="Slippage in bps per turnover (e.g. 5=5bps).")
    p.add_argument("--risk_free", type=float, default=0.0, help="Annual risk-free rate (e.g. 0.03 for 3%%).")

    # Output controls.
    p.add_argument("--plot", action="store_true", help="Plot equity curve.")
    p.add_argument("--export_trades_csv", type=str, default=None, help="Write trades to CSV at this path.")

    args = p.parse_args(argv)

    # Convert date strings to timestamps (used for filtering after load).
    start_dt = _parse_date(args.start)
    end_dt = _parse_date(args.end)

    # Load price history.
    if args.csv:
        df = load_prices_csv(args.csv)
    else:
        if args.data_source == "yfinance":
            df = load_prices_yfinance_with_retries(
                args.symbol,
                args.start,
                args.end,
                retries=int(args.yfinance_retries),
                backoff_seconds=float(args.yfinance_backoff_seconds),
            )
        else:
            df = load_prices_stooq(args.symbol)

    # Apply optional date filters uniformly across all sources.
    if start_dt is not None:
        df = df[df.index >= start_dt]
    if end_dt is not None:
        df = df[df.index <= end_dt]
    if df.empty:
        raise ValueError("No rows after date filtering.")

    # Reduce the loaded OHLCV DataFrame to a single price series for return calculations.
    prices = choose_price_series(df)

    # Build the position series from the chosen strategy.
    if args.strategy == "sma_crossover":
        position = sma_crossover_positions(prices, fast=args.fast, slow=args.slow)
    else:  # pragma: no cover
        raise ValueError(f"Unknown strategy: {args.strategy}")

    # Bundle config and run the engine.
    cfg = BacktestConfig(
        initial_cash=float(args.cash),
        commission_pct=float(args.commission_pct),
        slippage_bps=float(args.slippage_bps),
    )

    res = run_backtest(prices=prices, position=position, cfg=cfg, risk_free=float(args.risk_free))
    _print_metrics(res.metrics)

    # Optional: export trades for inspection in a spreadsheet.
    if args.export_trades_csv:
        res.trades.to_csv(args.export_trades_csv, index=False)
        print(f"\nWrote trades to: {args.export_trades_csv}")

    # Optional: show the equity curve plot.
    if args.plot:
        import matplotlib.pyplot as plt  # type: ignore

        fig, ax = plt.subplots(figsize=(11, 5))
        res.equity.plot(ax=ax, lw=2)
        ax.set_title("Equity Curve")
        ax.set_xlabel("Date")
        ax.set_ylabel("Equity ($)")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return 0


if __name__ == "__main__":
    # Allow running as a script: `python backtest.py ...`
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:  # pragma: no cover
        raise SystemExit(130)
