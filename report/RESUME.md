# Resume point — P3 Portfolio Builder

**Next: gate C round 3, then deploy preparation.**

The app code is committed but has **not passed gate C**. Do not deploy it until round 3 returns PASS.

## Where things stand (2026-12-17)
- Gates passed: A (ETF data; T-bill series), B (19 backtests; analysis tables: sub-periods, Sharpe/DSR, concentration). Audited results are in `report/`, models in `models/`.
- Step 3 (app), run folder `_workspace/runs/20261217-2248-app/` (local only, git-ignored):
  - Built: `app/tools.py`, `app/agents/` (LangGraph graph and prompts from `app/agents.md`), `app/streamlit_app.py`, `.streamlit/config.toml`, tests. Full suite: 237 passed; static scan PASS.
  - Gate C round 1: BLOCK (rule 5, number guard let invented numbers through via date/label digits). Fixed.
  - Gate C round 2: BLOCK (rule 5, non-ASCII numerals and spelled-out numbers). Fixed: the guard now rejects numbers in any form in LLM prose, except whole fact dates/years not used as amounts.
  - Round 3 is the **last** allowed round. If it blocks again, the orchestrator stops and asks the user (one option: remove LLM prose from the stress and risk steps).
- Hashes of `src/`, `data/clean/`, `app/`, tests and `requirements.txt` at this point are in the run folder's `run_meta.json`.

## To resume
1. Say "Resume P3: run gate C round 3".
2. The orchestrator checks the hashes against `run_meta.json`, then runs the leakage-auditor on gate C round 3.
3. On PASS: deploy preparation (checklist in `_workspace/runs/20261217-2248-app/03_app-builder_notes.md`); the user is asked before the deploy, and the API key goes only into Streamlit Cloud's secrets.

## Open items for the user
- Default crisis drawdown limit on the slider is -35% (orchestrator's suggestion; not yet confirmed).
- Model id `claude-sonnet-5-5` has not been checked against the real API; without a working key the app shows "LLM unavailable" and still shows all tool numbers.
- After the app: figures, `report/prompt_log.md`, and the report (gate D).
