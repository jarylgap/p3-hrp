# CLAUDE.md — p3-hrp

A financial machine learning course project. It ends in a deployed web app (Streamlit) backed by a
multi-agent system (LangGraph + Claude).

## Layout

- `data/raw/` — downloaded data, never edited by hand
- `data/clean/` — processed data (parquet)
- `notebooks/` — exploration and analysis
- `src/` — reusable project code (features, labels, models, backtest)
- `models/` — trained, saved models
- `app/` — the Streamlit app and the agents
- `tests/` — tests
- `figures/` — figures (PNG)
- `report/` — result tables (CSV) and the report

## Rules (always follow)

### General
1. **No look-ahead.** Never use information from the future when building features or labels.
2. **Time-ordered splits.** Every train/test split is ordered in time. No shuffled splits and no
   random k-fold on time series.
3. **Fixed seeds.** Every random seed is fixed to `42` (numpy, scikit-learn `random_state`, and any
   other source of randomness).
4. **Train once, load in the app.** The trained model is saved to `models/`. The app only loads it.
   The app never retrains.
   *Clarification:* the app may apply the **frozen** method live, for ETFs and a date the user
   chooses, by calling the audited functions in `src/` with the frozen configuration (252-day
   window, single linkage, no tuning). That is applying a fixed method, not retraining. It must
   reproduce the saved weights in `models/` exactly for the saved configuration on 2025-12-31,
   and a test must check this.
5. **Numbers come from tools.** Inside the app, every number shown comes from a Python tool call,
   never from an LLM.
6. **Secrets.** API keys live only in `.env`, which git ignores, or in the host's secrets. Never
   hard-code a key and never commit one.
7. **Outputs.** Figures go to `figures/` as PNG at 150 dpi. Result tables go to `report/` as CSV.

### Project-specific
8. **Portfolio timing.** Portfolio weights computed at month-end *t* may use only returns dated on or
   before *t*. They are held over month *t+1*.
9. **Transaction costs.** Every backtest result is reported net of 5 bp per side transaction costs.
10. **Trials log.** Every configuration ever tried is recorded in `report/trials_log.csv`. This
    includes failed and discarded ones.

## Harness: P3 HRP vs mean-variance

**Goal:** answer whether HRP gives lower out-of-sample risk than minimum-variance and 1/N on 20 ETFs (2005-2025), with every result passing the leakage-auditor before it reaches `report/`.

**When to use:** to run or re-run any P3 stage (data, backtest, audit, app, deploy preparation, report), use the `p3-harness` skill. Answer status questions and unrelated edits directly.

**Change log:**
| Date | Change | Scope | Reason |
| --- | --- | --- | --- |
| 2026-12-17 | First harness setup: 6 agents, 6 skills, `p3-harness` orchestrator, audit and promotion scripts | all | - |
| 2026-12-17 | Analysis-only runs: T-bill rf series, sub-period / Sharpe-DSR / concentration tables, table promotion in `promote.py` | data-pipeline, walk-forward-backtest, leakage-audit, p3-harness | User asked for sub-periods, DSR (19 trials, T-bill rf) and concentration stats through gate B |
| 2026-12-17 | Static scan resolves named seed constants (`seed(SEED)` with `SEED = 42` passes; other values FAIL; unresolvable names REVIEW) | leakage-audit `audit_checks.py` | False positive on `src/save_models.py` at gate A (rf) |
| 2026-12-17 | Tools live in `app/tools.py`, owned by agent-engineer; frozen-method live application documented in agent-system | agent-engineer, app-builder, agent-system | User's spec in app/agents.md and rule 4 clarification |
| 2026-12-18 | No `temperature` on the model (`claude-sonnet-5-5` rejects it; live scenarios showed the model never answered) | agent-system skill, `app/agents/graph.py` `make_llm()` | Live scenario run, user decision |
| 2026-12-18 | Gate C table promotion: `promote.py --gate C` copies `03_agent-engineer_table_<name>.csv` to `report/<name>.csv` only with verdict item `table:<name>` PASS | p3-harness `promote.py` | User asked for agent scenario results in `report/agent_tests.csv` (spec `tests/scenarios.md`) |
| 2026-12-18 | Gate D claim check: optional `key_column` (composite with `+`) and `scale` (1 or 100) columns; a key must match exactly one row | leakage-audit `audit_checks.py`, report-writing skill | The first-column key read the wrong row in tables keyed by `audit_run_id`; percentages could not be traced |

## Environment

- Python 3.12, virtual environment in `.venv/`
  - Activate: `.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/Scripts/activate` (Git Bash)
  - Install: `pip install -r requirements.txt`
- Copy `.env.example` to `.env` and fill in the keys.
