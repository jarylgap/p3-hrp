---
name: walk-forward-backtest
description: How to build the P3 portfolio methods (1/N, minimum-variance, HRP, NCO, with and without RMT denoising) and run the monthly walk-forward backtest net of 5 bp per side, including the code interface the audit scripts import, the staging file formats and trial logging. Use when ml-modeler builds or changes a method, runs a backtest, or saves the model. Not for data cleaning or report writing.
---

# Walk-forward backtest for P3

Research question: does HRP give lower out-of-sample risk than minimum-variance and 1/N on the 20 ETFs over 2005-2025?

## Timing (rule 8)
- Rebalance at each month-end *t* (last trading day of the month in `data/clean/returns.parquet`).
- Weights at *t* use only returns dated on or before *t*: the estimation window is the last `window` trading days ending at *t*, inclusive.
- The weights are held over month *t+1*, drifting with prices, and replaced at the next month-end.
- Only tickers `eligible(returns, t)` from `src.data` get weight. Others get exactly 0. A ticker with any `NaN` inside the window is not eligible at *t*.
- The first rebalance is the first month-end with at least 2 eligible tickers and a full window. Report the out-of-sample start date.

## Costs (rule 9)
- At each rebalance, `turnover_t = sum_i |w_target_i - w_drifted_i|` (buys plus sells, so it counts both sides). For the first rebalance `w_drifted = 0`.
- `cost_t = 0.0005 * turnover_t` (5 bp on every traded unit, each side). It is subtracted from the return of the holding month that starts after *t*: on the first trading day of month *t+1*.
- Report gross and net. Every headline number uses **net** returns.

## Methods
All long-only, fully invested (weights sum to 1).
| `method` | Description |
| --- | --- |
| `equal_weight` | 1/N over eligible tickers |
| `min_variance` | Minimise w'Σw, long-only, sum to 1 (scipy SLSQP). Record solver status; on failure fall back to 1/N and log it |
| `hrp` | López de Prado HRP: correlation distance `sqrt(0.5(1-ρ))`, single linkage, quasi-diagonalisation, recursive bisection with inverse-variance allocation |
| `nco` | Nested clustered optimisation: cluster the correlation matrix (KMeans, `random_state=42`, k chosen by silhouette on the window only), min-variance inside clusters, min-variance across clusters |
`denoise` (`none` or `rmt`): with `rmt`, replace the correlation matrix by its constant-residual-eigenvalue denoised version (Marchenko-Pastur fit on the window) before the method uses it. Applies to `min_variance`, `hrp`, `nco`; `equal_weight` has no denoised version.

## Pre-registered configurations (no test-set tuning)
- **Primary:** `window=252` for every method and denoise option (7 configurations). These answer the research question.
- **Sensitivity:** `window` in {126, 504} for the 6 non-1/N configurations (1/N does not use the window), so 12 runs. Reported as robustness only.
- Never pick a window, k, or any parameter by looking at out-of-sample results. If a parameter must be chosen from data, choose it inside each estimation window only, and say so in `config.json`. Any new configuration is added to the trials file before it is run, whatever its outcome.

## Code interface (the audit scripts import this; keep the names)
In `src/backtest.py`:
- `weights_at(returns: pd.DataFrame, t: pd.Timestamp, config: dict) -> pd.Series` — weights at month-end *t* for all 20 tickers (0 for ineligible). It must slice `returns` itself, so it is safe to call with the full history. The audit calls it with the full data, with data truncated at *t*, and with data after *t* replaced by noise, and requires identical output.
- `run_backtest(returns: pd.DataFrame, config: dict) -> dict` returning DataFrames `weights` and `returns` in the formats below.
Portfolio math goes in `src/portfolio.py`; denoising in `src/denoise.py`. Fix every seed to 42 (rule 3).

## Staging output (in `_workspace/runs/<run_id>/`)
`config_id` = `{method}_{denoise}_w{window}_{short hash of config}`.
- `02_ml-modeler_results/<config_id>/config.json`: `config_id, method, denoise, window, cost_bps_per_side=5, seed=42, role (primary|sensitivity), oos_start, oos_end, notes`.
- `.../weights.csv`: index `date` (rebalance dates), 20 ticker columns of target weights.
- `.../returns.csv`: columns `date, gross_return, turnover, cost, net_return` (daily; `turnover` and `cost` are 0 except on the first day of each holding month).
- `02_ml-modeler_summary.csv`: one row per config_id: annualised net volatility (primary risk measure, `std * sqrt(252)`), annualised net return, Sharpe (rf = 0, say so), max drawdown, 95% daily CVaR, average monthly turnover; all on net returns.
- `02_ml-modeler_trials.csv`: columns `trial_id, timestamp_utc, run_id, config_id, method, denoise, window, cost_bps_per_side, seed, role, status (ok|failed|abandoned), notes`. One row for every configuration run, including failures.

To compare risk between methods, also save `02_ml-modeler_risk_tests.csv`: difference in annualised net volatility for HRP vs min_variance and HRP vs equal_weight, with a 95% interval from a stationary block bootstrap of daily net returns (block length 21, 5000 draws, seed 42). Columns: `comparison, config_id_a, config_id_b, vol_diff, ci_low, ci_high, n_days` (one row per pair of primary configs compared; both config_id columns are required, because the orchestrator promotes a row only if both configs passed the audit).

## Analysis tables (computed from audited backtests)
These summarise backtests that already passed gate B. They do not re-run any backtest and are not new configurations, so they add no trials rows. Read the audited series from `report/returns_daily.csv` and `report/weights_monthly.csv`, and `data/clean/rf_daily.parquet` (gate-A audited). Code in `src/analysis.py`, runnable as `python -m src.analysis --run <run folder>`; tests in `tests/test_analysis.py`.

Write each table as `02_ml-modeler_table_<name>.csv` in the run folder, with a `config_id` column; the orchestrator promotes it to `report/<name>.csv` after gate B. Cover all 19 configurations unless stated otherwise.
- **`subperiods`** — crisis periods fixed by the user, inclusive dates, on net daily returns: `gfc_2008` = 2008-09-01 to 2009-03-31, `covid_2020` = 2020-02-01 to 2020-04-30. Per config and period: `period, start, end, n_days, cum_return_net, ann_vol_net, max_drawdown_net` (drawdown measured inside the period, starting from the value at the start of the period), `worst_day_net`. These are slices of the walk-forward returns: the weights in force were set at earlier month-ends, so no look-ahead is added.
- **`sharpe_dsr`** — per config: `sharpe_net_rf0` (copied from the summary), `sharpe_net_excess` (annualised, on `net_return - rf_daily`), the daily non-annualised excess Sharpe `sr_daily`, `skew`, `kurtosis` (non-excess, Pearson), `n_days`, `n_trials` = **19**, `sr0_daily` (expected maximum Sharpe under the null) and `dsr`. Follow Bailey & López de Prado (2014): `sr0 = sqrt(V) * ((1-γ) Φ⁻¹(1-1/N) + γ Φ⁻¹(1-1/(N e)))` with γ = Euler-Mascheroni, `V` = the variance of `sr_daily` across the 19 backtested trials, `N` = 19; `dsr = Φ( (sr - sr0) * sqrt(T-1) / sqrt(1 - skew·sr + (kurt-1)/4 · sr²) )` with daily quantities. The trial count is 19 backtested configurations; the abandoned design note in `trials_log.csv` is not a trial for this purpose. State the formula in the note.
- **`concentration`** — per config, over its rebalance dates: `avg_max_weight, peak_max_weight, avg_effective_n` (1/Σw²), `min_effective_n`, `avg_shy_weight, min_shy_weight, max_shy_weight`, `share_rebalances_shy_largest`.

## Saving the model (rule 4)
After gate B passes, save the primary HRP configuration (and any other configuration the app needs) to `models/` with joblib: the config, the latest weights, and the estimation date, plus `models/manifest.json` listing each file, its config_id and the git commit. The app only loads these.

## Tests
`tests/test_backtest.py`: weights sum to 1 and are ≥ 0; ineligible tickers get 0; `weights_at` is identical on full, truncated and noise-after-*t* data; net = gross − cost on every day.
