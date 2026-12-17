# Resume point — P3 Portfolio Builder

**Next: deploy (performed by the user at share.streamlit.io), then figures, prompt log and report (gate D).**

## Where things stand (2026-12-18)
- Gates passed: A (ETF data; T-bill series), B (19 backtests; analysis tables: sub-periods, Sharpe/DSR, concentration), **C (app), round 6**.
- Gate C history (run folder `_workspace/runs/20261217-2248-app/`, local only, git-ignored):
  - r1, r2, r3 BLOCK (rule 5: number words getting through the deny-list guard on LLM prose).
  - r4 BLOCK after the user's option C (Stress, Risk and proposal texts became Python templates; Explainer prose guarded): the deny-list still missed number words.
  - r5 BLOCK after the user's option A (the Explainer writes no free text; the model only chooses fixed Python sentences and names): two new issues, a crash on malformed choices and "chosen funds" wording.
  - r6 PASS (scope limited by the user to those two fixes, plus a hash check that nothing else changed). Full suite: 785 passed; static scan PASS.
- Rounds 4 to 6 went beyond the normal 3-round limit, each approved by the user.

## Deploy checklist (the user deploys; the orchestrator never does)
1. share.streamlit.io: repo `jarylgap/p3-hrp`, branch `main`, main file `app/streamlit_app.py`, Python 3.12 (Advanced settings).
2. Secrets (app Settings > Secrets), pasted by the user only: `ANTHROPIC_API_KEY = "..."`.
3. After the deploy: open both tabs, press Build with the defaults, check that a veto appears before its proposal, and that the no-key banner is gone.

## Open items for the user
- Default crisis drawdown limit on the slider is -35% (orchestrator's suggestion; not yet confirmed).
- Live model: the first live scenario run (2026-12-18) showed the model never answered, because `temperature=0` is rejected for `claude-sonnet-5-5`. `make_llm()` no longer sets temperature (one-line fix, limited audit PASS). Live rerun of H1, H2, H3, O1, O7: 5/5 PASS, 44 calls succeeded, about $0.40. O2-O6 were not rerun live (their live column shows the pre-fix failure). See `tests/scenarios.md` and `report/agent_tests.csv`.
- Cosmetic leftovers in `app/agents/graph.py`: unused `TEMPERATURE` constant and a `make_llm()` docstring that still says "temperature 0" (left on purpose; the user allowed only the one-line change).
- Optional (non-blocking from gate C): a general error handler / `showErrorDetails = false` in the Streamlit app.
- After the app: figures, `report/prompt_log.md`, and the report (gate D). The report must state the gate C `report_must_state` points from the round 6 verdict.
