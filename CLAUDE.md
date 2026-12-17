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

## Environment

- Python 3.12, virtual environment in `.venv/`
  - Activate: `.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/Scripts/activate` (Git Bash)
  - Install: `pip install -r requirements.txt`
- Copy `.env.example` to `.env` and fill in the keys.
