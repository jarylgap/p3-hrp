# P3: HRP versus mean-variance

**Question.** Does Hierarchical Risk Parity (HRP) give lower out-of-sample risk than minimum-variance
and 1/N on 20 ETFs over 2005-2025?

A financial machine learning course project. It has two parts:
- a walk-forward backtest of 1/N, minimum-variance, HRP and NCO, each with and without RMT denoising;
- a deployed Streamlit app, the "Portfolio Builder", backed by a LangGraph + Claude multi-agent system.

A producer-reviewer harness (`.claude/`) put every result through an adversarial leakage audit before
it reached `report/`.

**Deployed app:** https://p3-hrp-zuyjddmdgagnnhxy69xrkt.streamlit.app/

## The result in 5 lines

All numbers are net of 5 bp per side, from the 252-day primary configurations, over 2005-02-01 to 2025-12-31. Source files are in `report/`.

1. **The hypothesis is not supported.** HRP had higher volatility than minimum-variance (1.89% vs 1.43% a year), a deeper maximum drawdown (−7.43% vs −5.86%) and more trading (3.32% vs 1.52% monthly turnover). Its volatility was far below 1/N's (13.08%). Sources: `results_summary.csv` and `risk_tests.csv`.
2. **SHY dominance.** The risk-based methods put almost everything in SHY, a short-term Treasury ETF, so their low risk is largely a cash effect. Average SHY weights were: minimum-variance 96.6%, NCO 96.2%, HRP 87.9% and 1/N 5.1%. SHY was the largest holding at every rebalance for every risk-based configuration (`concentration.csv`).
3. **Sharpe ratio over T-bills (the headline).** 1/N had the highest, 0.53. HRP had 0.24, minimum-variance 0.19 and NCO 0.14. With rf = 0, the order reverses (1.36, 1.26 and 1.14 against 1/N's 0.66), but that comparison is misleading for cash-like portfolios (`sharpe_dsr.csv`).
4. **Deflated Sharpe Ratio (DSR) with 19 trials.** No strategy reaches 0.95. The best is 1/N at 0.93, and HRP is at 0.56 (`sharpe_dsr.csv`).
5. **Crises.** In the 2008 window (Sep 2008 – Mar 2009), 1/N lost 28.51% and HRP gained 0.99%. In the 2020 window (Feb – Apr 2020), 1/N lost 8.40% and HRP gained 0.86%. This protection comes mostly from SHY (`subperiods.csv`).

The full write-up is in [report/report.md](report/report.md).

## Run it locally (Windows, py launcher)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt     # inside the venv, py uses the venv's Python
Copy-Item .env.example .env               # optional: add ANTHROPIC_API_KEY for the live model
py -m streamlit run app/streamlit_app.py  # opens http://localhost:8501
py -m pytest -q                           # test suite
```

Without a key, the app still runs. Routing uses keywords, and the Explainer shows its default fixed
sentences; a banner says so. Every number still comes from Python tools.

To re-run the backtest from the committed clean data:

```powershell
py -m src.run_step2 --run _workspace/runs/<new_run_id>   # writes only inside that run folder
```

Results reach `report/` only through the leakage audit and `.claude/skills/p3-harness/scripts/promote.py`.
`py -m src.data` re-downloads the prices from yfinance and **overwrites** `data/clean/`. Yahoo may
revise past prices, so the new data can differ from the audited copy, and it would then have to pass
gate A again. To reproduce the results, use the committed `data/clean/` instead.

## Folder map

| Folder | Contents |
| --- | --- |
| `data/raw/` | Downloaded data, never edited by hand (git-ignored, so empty in a clone) |
| `data/clean/` | Audited prices, daily returns and T-bill rate (parquet, committed for the app) |
| `src/` | Data pipeline, portfolio methods, denoising, walk-forward backtest, analysis tables, model saving, plots |
| `models/` | The 7 primary configurations' last weights (`*.joblib`) and `manifest.json` |
| `app/` | Streamlit app (`streamlit_app.py`), tools (`tools.py`), agent spec (`agents.md`), agent graph (`agents/`) |
| `tests/` | pytest suite and the 10 agent scenarios (`scenarios.md`) |
| `figures/` | Figures (PNG, 150 dpi) |
| `report/` | Audited result tables (CSV), the trials log, `report.md`, `prompt_log.md` |
| `notebooks/` | Exploration (empty; no result comes from a notebook) |
| `.claude/` | The harness: 6 agents, their skills, the audit script and `promote.py` |
| `_workspace/` | Run folders with staging files and audit verdicts (git-ignored, local only) |

## Limits

- **Survivorship.** All 20 ETFs still trade today. The universe was fixed by the course brief, so funds that closed are not in it (a mild selection bias).
- **SHY.** One very quiet asset dominates every risk-based portfolio. The comparison between HRP and minimum-variance is mostly a comparison of how much each leaves in SHY.
- **One universe and one period.** 19 configurations (7 primary, 12 window sensitivity) on one ETF set. No claim is made beyond it.
- **Agent tests.** All 10 scenarios (7 ordinary, 3 hostile) passed with no model and with a fake model. On the live model, after the temperature fix, **9 of 10** passed, from one pass per scenario over two runs. O5 failed one check because the model broke the Explainer's output format twice; once the app showed its default sentences and once it dropped the extra items, as designed (`report/agent_tests.csv`).
- **The app's crisis replay is not a backtest.** It holds one date's weights through 2008 and 2020, with no rebalancing and no costs. The audited crisis results are the walk-forward sub-periods above.
- **Interval level.** `risk_tests.csv` gives an interval for the volatility differences but does not state its confidence level.
- **Not investment advice.** The app is an educational tool.

## Rules

The project rules are in [CLAUDE.md](CLAUDE.md): no look-ahead, time-ordered splits, seed 42, 5 bp per side costs, the trials log, and the others.
