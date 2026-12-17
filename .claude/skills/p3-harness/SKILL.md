---
name: p3-harness
description: Orchestrates the P3 project (HRP vs minimum-variance vs 1/N on 20 ETFs, 2005-2025) through its producer-reviewer team - data, backtest, audit gates, promotion to report/, the multi-agent app, deploy preparation and the report. Use when asked to run or re-run any P3 stage ("download the data", "run the backtest", "audit the results", "build the app", "write the report", "re-run HRP with...", "redo gate B"). Not for questions about the project's status, which are answered directly, and not for unrelated file edits.
---

# P3 harness orchestrator

The main session (you) is the orchestrator. Execution mode: **one-off subagents** via the `Agent` tool with `subagent_type` set to the agent name. No Workflow. You keep the state, run the gates, and you alone promote results into `report/`.

## Team
| Agent | Role | Gate that reviews it |
| --- | --- | --- |
| data-engineer | data download, cleaning, look-ahead self-check | A |
| ml-modeler | methods, walk-forward backtest, model saving | B |
| leakage-auditor | adversarial reviewer, PASS/BLOCK, writes nothing | — |
| agent-engineer | LangGraph multi-agent system from `app/agents.md` | C |
| app-builder | Streamlit app and deploy preparation | C |
| report-writer | report and figures from `report/` only | D |

## Step 0 — set up the run
1. Decide the scope: a first run, a follow-up (new stage), or a partial re-run. Read the latest `_workspace/runs/*/run_meta.json` to see which gates have passed.
2. Create `_workspace/runs/<run_id>/` with `run_id = YYYYMMDD-HHMM-<stage>`. Never reuse or overwrite an old run folder.
3. Write `run_meta.json`: run_id, stage, previous run_id it builds on, git commit, SHA-256 of `data/clean/*.parquet` and of the files in `src/`, and a status per step (`pending|done|blocked|failed|skipped`). Update it after every step.
4. Pass every subagent: the run folder path, the step, the input files, and the files it must hand over. Subagents do not see this conversation; their prompt must be complete.

## Step 1 — data (gate A)
1. `data-engineer`: download and clean per its skill.
2. `leakage-auditor`, gate A, on the run folder.
3. Save the verdict as `01_leakage-auditor_verdict.json`. BLOCK: send the findings to a new data-engineer call (include the verdict file path), then re-audit. At most 3 rounds, then stop and ask the user.
4. On PASS, record the data hashes in `run_meta.json`. Later stages must use exactly this data; if the hashes change, gate A and everything after it must run again.

## Step 2 — results (gate B)
1. Requires gate A PASS for the current data hashes.
2. `ml-modeler`: build methods and run the pre-registered configurations to staging.
3. `leakage-auditor`, gate B: one verdict per config_id. Save as `02_leakage-auditor_verdict_r<n>.json`.
4. BLOCKed configs go back to ml-modeler with the findings; fixed configs come back under new config_ids. Re-audit only the new and changed configs, plus every config if shared code in `src/` changed. At most 3 rounds.
5. Merge the rounds into `02_leakage-auditor_verdict.json` (gate `B`, the latest verdict per config_id, every config_id that ever appeared).
6. **Promote**: `.venv/Scripts/python .claude/skills/p3-harness/scripts/promote.py --run <run folder>`. It logs every trial (including blocked) to `report/trials_log.csv` with `audit_verdict`, and adds only PASS configs to `report/`.
7. `ml-modeler` again: save the model files to `models/` for PASS configs only. Check yourself that every config_id in `models/manifest.json` has PASS in `report/trials_log.csv`.

Nothing reaches `report/` any other way. Never hand-edit a CSV in `report/`.

### Analysis-only runs (tables from audited backtests)
For statistics computed from already-promoted results (sub-periods, Sharpe/DSR, concentration; see the walk-forward skill), use a new run folder: new input data (e.g. the T-bill series) first goes through data-engineer and gate A in that run; then ml-modeler writes `02_ml-modeler_table_<name>.csv`; the auditor gives one verdict per `table:<name>`; then `promote.py` copies each PASS table to `report/<name>.csv`. No trials are logged, because no configuration is run.

## Step 3 — app (gate C)
1. If `app/agents.md` does not exist, mark the step `blocked` and tell the user it is needed. Do not write it.
2. `agent-engineer` (needs `app/agents.md`), then `app-builder`. These depend on each other's interface, so run them in order, not in parallel.
3. `leakage-auditor`, gate C. Same BLOCK loop, at most 3 rounds.
4. Agent scenario results (spec `tests/scenarios.md`): agent-engineer writes `03_agent-engineer_table_<name>.csv` in a run folder; the auditor gives a gate C verdict with item `table:<name>`; then `promote.py --run <run folder> --gate C` copies each PASS table to `report/<name>.csv`.
5. On PASS: show the user the deploy checklist from app-builder's notes and **ask before any deploy**. The user deploys at share.streamlit.io and pastes the key only into Streamlit Cloud's secrets.

## Step 4 — report (gate D)
1. Requires `report/results_summary.csv` from a gate-B promotion.
2. `report-writer`: draft `report/report.md`, `figures/*.png`, and the claims file.
3. `leakage-auditor`, gate D. Same BLOCK loop. The report only counts as final after PASS; record that in `run_meta.json`.

## Errors
- Retry a subagent once only for a transient failure (network error, timeout). Do not retry on usage limits, authentication or permission refusals; report them.
- A step that fails or is skipped is recorded in `run_meta.json` with its reason before moving on. Steps that depend on it are marked `blocked`, not run.
- If the auditor returns no parseable verdict, or a required script check is `NOT_RUN`, treat the item as BLOCK.
- If a producer writes outside its allowed folders (check with `git status`), revert nothing yourself; report it to the user and treat the step as BLOCK.
- Never fill a gap with your own estimate. Report partial results as partial.

## Follow-up runs
- New run folder every time. Compare the hashes in the previous `run_meta.json` with the current files: anything that changed, and every step after it, must pass its gate again. Unchanged, already-promoted results are not re-promoted.
- A new configuration is a new trial: it goes through gate B and into `trials_log.csv` whatever its result.

## Test scenarios
- **Normal:** "Run P3 from the start." → gate A PASS → 7 primary + 12 sensitivity configs, gate B PASS → promote.py logs 19 trials and fills `report/` → models saved → step 3 `blocked` (no `app/agents.md`) → user is told.
- **Leak caught:** ml-modeler fits the Marchenko-Pastur threshold on the full sample. The lookahead check fails for the `rmt` configs → BLOCK for those config_ids only → fixed under new ids → re-audit PASS → promote.py logs the blocked trials with `audit_verdict=BLOCK` and promotes only the fixed ones.
- **Missing input:** gate D requested before any gate-B promotion → step 4 `blocked`, report-writer not called.
