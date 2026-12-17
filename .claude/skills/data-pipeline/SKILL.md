---
name: data-pipeline
description: How to download, clean and save the fixed 20-ETF daily price data for P3 (2005-2025) without look-ahead or back-fill, and the file contract the backtest and audit depend on. Use when the data-engineer downloads, refreshes or repairs data in data/raw or data/clean. Not for portfolio construction or backtesting.
---

# Data pipeline for P3

## The universe is fixed
Use exactly these 20 tickers, in this order:

`XLB XLE XLF XLI XLK XLP XLU XLV XLY SPY EFA EEM IEF TLT LQD HYG GLD DBC VNQ SHY`

Do not add, drop or replace a ticker, even if one has a short history. The research question is defined on this list, so changing it changes the study. If a ticker cannot be downloaded, stop and report it.

## Period
Download from `2004-01-01` to `2025-12-31`. The year before 2005 gives the earliest estimation window; the study period itself is 2005-2025.

## Why the rules below matter
The backtest computes weights at month-end *t* from returns dated on or before *t*. Any value that was not knowable at *t* (a back-filled price, a later revision, a forward-filled gap that hides a missing day) leaks the future into the weights and makes out-of-sample risk look lower than it was.

## Steps
1. **Download** with yfinance, `auto_adjust=True`, all 20 tickers in one call. Save the untouched result to `data/raw/prices_raw.parquet` and write the download date and yfinance version next to it in `data/raw/download_meta.json`. Never edit `data/raw/` afterwards.
2. **Clean** into `data/clean/prices.parquet`:
   - Index: `DatetimeIndex` named `date`, sorted ascending, unique, no timezone.
   - Columns: the 20 tickers in the order above. Values: adjusted close, `float64`.
   - Before a ticker's first traded day the value is `NaN`. **Never back-fill** (`bfill`, `fillna(method="bfill")`, interpolation that reaches backwards, or filling from another ticker).
   - Inside a ticker's history, forward-fill at most 1 isolated missing day and log every filled date in the report. Longer gaps stay `NaN` and are reported.
   - Drop rows where every ticker is `NaN`.
3. **Returns** into `data/clean/returns.parquet`: simple daily returns `prices.pct_change(fill_method=None)`, same index and columns. The first day of each ticker is `NaN`.
4. **Eligibility** (computed, not stored as data the backtest trusts): a ticker is eligible at date *t* when it has at least **252 non-NaN daily returns dated on or before t**. Late-starting ETFs (for example HYG and DBC) enter the universe only after that. Put the first eligible date per ticker in the report so the auditor can compare it with the backtest weights.
5. **Code** lives in `src/data.py` with functions `download_raw()`, `clean_prices(raw)`, `make_returns(prices)` and `eligible(returns, t, min_obs=252) -> list[str]`. `eligible` must look only at `returns.loc[:t]`. ml-modeler imports `eligible` from here.
6. **Tests** in `tests/test_data.py`: index sorted and unique; no value before each ticker's first valid date; `eligible` gives the same answer when rows after *t* are deleted or replaced with noise.

## Risk-free rate (3-month T-bill)
Used only for excess-return Sharpe ratios and the Deflated Sharpe Ratio; never as a portfolio asset.
- Source: yfinance `^IRX` (13-week T-bill discount rate, in percent per year), same period as the ETFs. Save the untouched download to `data/raw/irx_raw.parquet` and note it in `download_meta.json`. If `^IRX` cannot be downloaded, stop and report; do not switch source without approval.
- `data/clean/rf_daily.parquet`: one column `rf_daily`, indexed by the **ETF trading days** of `returns.parquet`. `rf_daily` on day *d* is the rate known at the close of the previous trading day, converted to a daily simple rate: `rf_daily_d = (IRX_{d-1} / 100) / 252`. Using the previous day's quote means no day's excess return uses a rate published after the start of that day.
- The bond market is closed on some days the stock market is open (e.g. Columbus Day, Veterans Day). On those days carry the last earlier quote forward. This is the only forward-fill allowed and it only ever uses past values; log how many days were filled. Never back-fill: days before the first quote stay `NaN` (there should be none after 2004-01-05).
- Code: `load_rf()` / `make_rf_daily(irx_raw, returns_index)` in `src/data.py`; a test that `rf_daily` on day *d* does not change when IRX quotes from *d* onwards are altered.

## Self-check before hand-over
Run `.venv/Scripts/python .claude/skills/leakage-audit/scripts/audit_checks.py data` and the tests, and paste their output into `01_data-engineer_report.md`. The auditor runs the same checks again; the self-check only saves a round trip.

## Report contents
Tickers; first valid date and first eligible date per ticker; number of rows; every forward-filled date; every gap longer than 1 day; anything unusual (splits, zero or negative prices, returns above 25% in a day) with what you did about it.
