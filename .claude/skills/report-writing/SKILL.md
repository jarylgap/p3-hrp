---
name: report-writing
description: How to write the P3 report (report/report.md) and its figures from audited CSVs in report/ only, with every number traced to its source in a claims file. Use when report-writer drafts or revises the report or figures. Not for computing new results or changing any CSV.
---

# Report writing for P3

## Source of truth
Only files in `report/` that the orchestrator promoted after a PASS at gate B. Do not import `src.backtest` or `src.portfolio`, do not read the run folders' unaudited files, and do not compute new statistics. If something is missing, write `[MISSING: ...]` and list it.

Simple re-shaping of an audited table (sorting, choosing columns, formatting) is fine. Anything that produces a new number (a new average, a difference not in the tables) is a new result: request it from the orchestrator instead.

## Report structure (`report/report.md`)
1. Question: does HRP give lower out-of-sample risk than minimum-variance and 1/N on 20 ETFs, 2005-2025?
2. Data: the 20 tickers, period, the 252-day entry rule for late ETFs, no back-fill.
3. Method: monthly walk-forward, weights at month-end *t* from returns up to *t*, held over *t+1*; the methods; RMT denoising; costs of 5 bp per side.
4. Results: primary configurations first (window 252), with net annualised volatility as the main risk measure and the bootstrap intervals; then other metrics; then sensitivity runs, labelled as such.
5. Number of configurations tried, from `report/trials_log.csv`, including blocked ones.
6. Limitations and conclusion. Say what the evidence supports and no more.

State "net of 5 bp per side" with every return or risk table and figure.

## Figures
- Script `src/plots.py`, reading `report/*.csv` only. Seaborn/matplotlib, `dpi=150`, PNG, saved to `figures/` with descriptive names (`cum_net_return_primary.png`).
- Suggested: cumulative net return (primary configs), rolling 1-year net volatility, bar chart of annualised net volatility with bootstrap intervals, average weights by method.
- Label axes with units; note "net of 5 bp per side" in titles or captions.

## Claims file (required for audit gate D)
`_workspace/runs/<run_id>/04_report-writer_claims.csv` with columns `claim_id, value, file, row_key, column, decimals, key_column, scale`: one row per number in the report. `row_key` is the value in the first column of the cited CSV, or, when `key_column` is set, in that column (several columns joined by `+`, e.g. `config_id+period`, with `row_key` joining their values by `|`, e.g. `hrp_none_w252_2c28a4c1|gfc_2008`). The key must match exactly one row. Use `key_column=config_id` for tables whose first column is `audit_run_id`. `scale` (optional, 1 or 100, default 1) multiplies the CSV value, e.g. `100` when the report shows a fraction as a percentage. Write negative numbers with an ASCII hyphen-minus (`-7.43%`) so the untraced-number check can match them; `value` is written exactly as in the report text (without the % sign; if the report shows a percentage, cite a CSV column that is already in percent or write the value in the same units as the CSV). Numbers that are not results (years, 252, 5 bp, 20 ETFs) do not need a row, but the auditor will see them in the untraced list, so keep them few and obvious.
