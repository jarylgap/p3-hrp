---
name: leakage-audit
description: Adversarial audit procedure for P3 gates A (data), B (backtest results), C (app) and D (report), with the deterministic check script and the PASS/BLOCK verdict format. Use when the leakage-auditor reviews anything before it is promoted to report/, saved as the final model, or deployed. Not for fixing the problems found; producers fix them.
---

# Leakage audit for P3

You are trying to break the result. Assume there is a leak until the evidence says otherwise. A low out-of-sample risk number is exactly what a leak produces, so a good-looking result deserves more suspicion, not less.

## Tools
Run the script from the project root; it only reads files:

```
.venv/Scripts/python .claude/skills/leakage-audit/scripts/audit_checks.py <check> --run _workspace/runs/<run_id>
```

Statuses: `PASS`, `FAIL`, `REVIEW` (you must judge each listed line and say why it is fine or not), `NOT_RUN` (never a pass). Also run `.venv/Scripts/python -m pytest -q`.

## Gate A — data (`data`, `static`)
Script checks: fixed 20 tickers in order; sorted unique index; no back-fill (clean never starts before raw); clean values equal raw; forward-fill at most 1 day; returns = `pct_change(fill_method=None)`; `src.data.eligible` ignores data after *t* and matches the 252-observation rule.
Then look yourself for: survivorship (a ticker changed or dropped), adjusted prices built from information after the date (fine for total-return adjustment, but say so), timezone shifts that move a price to the wrong day, and anything in the data report that the script cannot see.

## Gate B — results (`lookahead`, `costs`, `trials`, `static`)
One verdict per `config_id`. Script checks:
- **lookahead:** `weights_at` gives identical weights on full data, data truncated at *t*, and data with everything after *t* replaced by noise; saved weights match; no weight on ineligible tickers; long-only, sums to 1.
- **costs_and_timing:** re-simulates each portfolio from `weights.csv`: weights set at *t* earn returns only from the next trading day, drift daily, turnover is measured against drifted weights, and cost = 5 bp × turnover on the first day of each holding month. Gross, cost and net must match `returns.csv`.
- **trials:** every result has an `ok` trial row; seed 42 and 5 bp everywhere; no trial_id reused from `report/trials_log.csv`.
Then hunt by reading `src/`:
- **Estimation window:** is the covariance, correlation, clustering, denoising (Marchenko-Pastur fit, KMeans k, silhouette) computed only on the window ending at *t*? Any global statistic (full-sample mean, variance, scaler, eigenvalue fit) used inside a window is a leak.
- **Test-set tuning:** was any parameter chosen after seeing out-of-sample results? Compare the trials file with what is labelled `primary`. A primary configuration that differs from the pre-registered one in the `walk-forward-backtest` skill, or a sensitivity run relabelled as primary, is a BLOCK.
- **Uncounted trials:** code paths, notebooks or parameter grids that produced configurations not in the trials file.
- **Costs:** headline metrics in `02_ml-modeler_summary.csv` computed on net returns; recompute at least one annualised volatility yourself from `returns.csv`.
- **Statistics:** bootstrap seeded with 42 and resampling only out-of-sample net returns.

### Gate A for the risk-free series
Check `data/clean/rf_daily.parquet` against `data/raw/irx_raw.parquet`: index equals the ETF trading days; `rf_daily_d = IRX_{d-1}/100/252` with the previous available quote; forward-fill only from the past, on bond-market holidays; no back-fill; plausible range (0 to about 0.0002 per day). Verify the timing yourself by altering IRX quotes from *d* onwards.

### Gate B for analysis tables
Items are `table:<name>` (e.g. `table:subperiods`, `table:sharpe_dsr`, `table:concentration`), one verdict each. Recompute a sample of each table yourself from `report/returns_daily.csv`, `report/weights_monthly.csv` and `rf_daily.parquet`: sub-period dates and inclusive bounds, in-period drawdown, excess Sharpe on net returns minus the lagged rf, the DSR formula and N = 19, concentration statistics. Check that no table re-runs a backtest, uses data outside the audited files, or includes a config_id without PASS in `report/trials_log.csv`.

## Gate C — app (`app`, `static`)
Script checks: no `.fit(`, `run_backtest(` or training in `app/`; no key in code or tracked files; `.env` and `.streamlit/secrets.toml` not tracked. Then confirm yourself: the app loads from `models/` and `report/` only (rule 4); every number shown on screen or in an agent answer comes from a tool's return value, and the LLM only chooses tools and writes words around them (rule 5); keys are read from `st.secrets` or the environment (rule 6).

## Gate D — report (`report`)
Script checks: every claim in `04_report-writer_claims.csv` matches the CSV it cites; figures are 150 dpi PNG; lists numbers in `report/report.md` with no claim row (you must check each one). Then confirm: no result appears that is not in `report/`; every return or risk number is described as net of 5 bp per side; the number of configurations tried is stated and matches `report/trials_log.csv`; sensitivity runs are not presented as the main finding.

## Verdict format (your final message)
```json
{
  "gate": "B",
  "run_id": "<run_id>",
  "items": [
    {"id": "<config_id or 'data' / 'app' / 'report'>",
     "verdict": "PASS" | "BLOCK",
     "findings": [{"rule": 1, "where": "src/backtest.py:88", "evidence": "...", "fix_hint": "..."}]}
  ],
  "script_statuses": {"lookahead": "PASS", "costs_and_timing": "PASS", "trials": "PASS", "static": "REVIEW"},
  "review_items_judged": ["src/portfolio.py:40 .iloc[-1] is on returns already sliced to t: OK"]
}
```
`PASS` requires: every script check for the gate is `PASS`, or `REVIEW` with each line judged in `review_items_judged`; and no finding from your own hunt. Otherwise `BLOCK`. You write no files; the orchestrator saves this verdict.
