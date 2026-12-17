"""Data download, cleaning, returns and eligibility for P3."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

TICKERS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY SPY EFA EEM IEF TLT LQD HYG GLD DBC VNQ SHY".split()
START = "2004-01-01"
END = "2025-12-31"  # inclusive; yfinance end is exclusive
ROOT = Path(__file__).resolve().parents[1]


def download_raw() -> pd.DataFrame:
    """Download all 20 tickers in one call and save the untouched result to data/raw/."""
    import yfinance as yf

    end_excl = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = None
    for _ in range(2):  # retry once
        raw = yf.download(TICKERS, start=START, end=end_excl, auto_adjust=True,
                          progress=False, group_by="column")
        close = raw["Close"] if raw is not None and len(raw) else None
        if close is not None and all(t in close.columns and close[t].notna().any() for t in TICKERS):
            break
        raw = None
    if raw is None:
        raise RuntimeError("download failed twice or some ticker returned no data")
    out = ROOT / "data/raw"
    out.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(out / "prices_raw.parquet")
    meta = {"download_date": date.today().isoformat(), "yfinance_version": yf.__version__,
            "tickers": TICKERS, "start": START, "end_inclusive": END, "end_param_used": end_excl,
            "auto_adjust": True}
    (out / "download_meta.json").write_text(json.dumps(meta, indent=2))
    return raw


def clean_prices(raw: pd.DataFrame, log: list | None = None) -> pd.DataFrame:
    """Adjusted close, fixed column order, no back-fill, forward-fill at most 1 isolated day."""
    px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    px = px.reindex(columns=TICKERS).astype("float64")
    idx = pd.to_datetime(px.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    px.index = pd.DatetimeIndex(idx.normalize(), name="date")
    px = px[~px.index.duplicated(keep="last")].sort_index()
    px = px.loc[px.notna().any(axis=1)]  # rows where all are NaN dropped before filling
    out = px.copy()
    for t in TICKERS:
        s = px[t]
        first = s.first_valid_index()
        if first is None:
            continue
        na = s.isna() & (s.index > first)
        # run length of consecutive NaN rows
        grp = (~na).cumsum()
        runlen = na.groupby(grp).transform("sum")
        fill = na & (runlen == 1)
        # also require a valid prior value (guaranteed since index > first)
        out.loc[fill, t] = s.shift(1)[fill]
        if log is not None:
            for d in s.index[fill]:
                log.append({"ticker": t, "date": str(d.date()), "type": "ffill_1day"})
            for d in s.index[na & ~fill & (na & (~na.shift(1, fill_value=False)))]:
                log.append({"ticker": t, "date": str(d.date()), "type": "gap_start_unfilled",
                            "length": int(runlen[d])})
    out = out.loc[out.notna().any(axis=1)]
    return out[TICKERS]


def make_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None)


def eligible(returns: pd.DataFrame, t, min_obs: int = 252) -> list[str]:
    """Tickers with >= min_obs non-NaN returns dated on or before t (looks only at returns.loc[:t])."""
    hist = returns.loc[:t]
    counts = hist.notna().sum()
    return [c for c in returns.columns if counts[c] >= min_obs]


if __name__ == "__main__":
    raw = download_raw()
    log: list = []
    prices = clean_prices(raw, log)
    out = ROOT / "data/clean"
    out.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(out / "prices.parquet")
    make_returns(prices).to_parquet(out / "returns.parquet")
    print(json.dumps(log, indent=1))
