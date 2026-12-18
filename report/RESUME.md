# Resume point — P3 Portfolio Builder

**Status (2026-12-18): all gates passed (A, B, C round 6, D round 2). The app is deployed at
https://p3-hrp-zuyjddmdgagnnhxy69xrkt.streamlit.app/. Deliverables: `README.md`, `report/report.md`,
`report/prompt_log.md`, `figures/*.png`.**

## The 11 checks from the project brief (run 2026-12-18)

| # | Check | Result | Evidence |
| --- | --- | --- | --- |
| 1 | Splits in time order, with purge and embargo | **Partly** | Monthly walk-forward; weights at *t* use only returns up to *t*, held over *t+1* (rule 8; gate B lookahead check PASS). There are no labels that span future periods, so there is nothing to purge, and no separate embargo gap is used. The report says so. |
| 2 | A baseline next to every model | Yes | 1/N and min-variance sit beside HRP and NCO in every table and figure, and the app builds all four. |
| 3 | Trials counted; DSR reported | Yes | `report/trials_log.csv`: 19 trials plus 1 abandoned design note, not counted. `report/sharpe_dsr.csv`: DSR with `n_trials` = 19. |
| 4 | Trading results include costs | Yes | Everything is net of 5 bp per side (`total_cost` column; gate B costs check). |
| 5 | The leakage-auditor reviewed the results | Yes | Gates A, B, C (round 6) and D (round 2) PASS; verdicts in `_workspace/runs/` (local). |
| 6 | The app opens in demo mode on a phone | **Not verified** | The URL redirects to Streamlit's sign-in page (`share.streamlit.io/-/auth/app`), so I could not open it. The app runs without a key, in fallback mode, but that is not tested on a phone. |
| 7 | Every number in the app comes from a tool | Yes | Gate C round 6 PASS (rule 5). In all 10 scenarios, the check "every number on screen comes from a tool" passes in every mode. |
| 8 | The critic blocks at least one scenario | Yes | O1: HRP, NCO and min-var are vetoed (SHY above 40%), and this holds in the live run too. O5 and O6 are the veto flows. |
| 9 | No API key in the repository | Yes | There is no key pattern in any tracked file or anywhere in the git history. `.env` is ignored and was never committed. `.env.example` holds only a placeholder. |
| 10 | A fresh clone reproduces the main table | Yes | A clone of `main` into a temporary folder reran `src.run_step2` on the committed `data/clean/`. All 19 rows of `results_summary.csv` and `risk_tests.csv` match exactly (max difference 0.0). It used the existing `.venv`, not a fresh install. |
| 11 | Every member can explain every result | **For the team** | This can't be checked by tooling. The presentation script and Q&A cover each result. |

## Left for the user
- Open the app on a phone (check 6). If it asks for a sign-in, set its sharing to public in Streamlit Cloud.
- Rehearse the explanations (check 11).
- Export `report/report.md` to PDF and check it is about 5 pages.
- Optional, needs approval because they touch `app/` or need live calls:
  - rerun O2–O6 live (about $0.30–0.40);
  - relabel the "Optional request" field;
  - remove the stale `TEMPERATURE` constant and the "temperature 0" docstring in `app/agents/graph.py`;
  - add a general error handler.
- Not done: correlation heatmap and dendrogram figures. Their CSVs would first need to pass gate B.
- Next study step: rerun without SHY. These are new trials and must go through gate B.
