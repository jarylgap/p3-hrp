# Prompt log — P3: HRP versus mean-variance

This log quotes the user's prompts in full, in order, each with a short factual summary of what it
produced. The sources are the session transcript, `git log`, `CLAUDE.md` (rules and change log) and the
audit verdicts in `_workspace/runs/` (local only, git-ignored). Times are local (UTC+9), as in `git log`.
Prompts given in the same minute are listed separately. Short status questions ("is it done yet?") are
included. The work was done in Claude Code, with one orchestrating session and one-off subagents.

## Decisions at a glance

| Topic | Decision | Where it is recorded |
| --- | --- | --- |
| Project rules | Rules 1–10 (no look-ahead, time-ordered splits, seed 42, train once, numbers from tools, secrets, outputs, portfolio timing, 5 bp per side, trials log) | `CLAUDE.md`, af408c2 |
| Harness | 6 agents, producer-reviewer; nothing reaches `report/` without a leakage-auditor PASS; one-off subagents, not a Workflow | `CLAUDE.md` change log, 40023ea |
| Universe | Exactly 20 ETFs; late ETFs enter after 252 trading days; never back-fill | `src/data.py`, 6b21e1a |
| Trials log | Every trial is logged, blocked ones too, with `audit_verdict` | `report/trials_log.csv` |
| **Gate A (data)** | PASS in round 1 (ETF prices, 2026-12-17); PASS for the T-bill series (`^IRX`) in the analysis run | 6b21e1a, 391bb65 |
| **Gate B (results)** | 19/19 configurations PASS in round 1 (7 primary, 12 window sensitivity). The KDE Marchenko-Pastur fit was abandoned before any backtest and logged as a design note (`NOT_AUDITED`, not counted as a trial). Analysis tables (sub-periods, Sharpe/DSR with 19 trials and T-bill rf, concentration) PASS | 1ac8a29, e068bee, 391bb65 |
| Rule 4 clarification | The app may apply the frozen method live (252-day window, single linkage, no tuning); a test checks it reproduces `models/` on 2025-12-31 | `CLAUDE.md` rule 4, 75ab00d |
| Veto flow | Option A: on a veto, show the rejected portfolio and reason first, then propose dropping the over-weight ticker; rebuild only after the user agrees; at most 2 rounds | `app/agents.md` |
| **Gate C (app)** | Rounds 1–5 BLOCK and round 6 PASS. Rounds 4–6 were each approved by the user beyond the 3-round limit (see below) | 9ae784c |
| **Number guard** | After round 3, option C: Stress, Risk and proposal texts became Python templates. After round 4, **option A**: the Explainer writes no free text, and the model only picks fixed Python sentences and tool-derived names | `app/agents.md`, `app/agents/catalogue.py` |
| Agent scenarios | 10 scenarios (7 ordinary, 3 hostile) in 3 modes (no model, fake model, live); table promoted with `promote.py --gate C` | `tests/scenarios.md`, `report/agent_tests.csv`, eda64ee |
| **Temperature fix** | The first live run was 0/10: `temperature=0` is rejected for `claude-sonnet-5-5` before any request is sent. One-line removal from `make_llm()`, a limited audit PASS, and a live rerun of H1, H2, H3, O1, O7: 5/5 PASS, $0.3984 | `CLAUDE.md` change log, b308e8c |
| Deploy | The user deployed on Streamlit Community Cloud, with the key only in its Secrets | README |
| **Gate D (report)** | Round 1 BLOCK (a forbidden "SHY never largest for 1/N" sentence, missing gate B must-state caveats, three wording errors); round 2 PASS | run `20261218-1219-report` |

### How the number guard evolved (gate C, rule 5)

| Round | What was checked | Verdict and why |
| --- | --- | --- |
| r1 | LLM prose with a digit guard that allowed numbers found in tool facts | BLOCK: digits from dates and labels let invented numbers through |
| r2 | Digit and unit guard | BLOCK: superscripts, fractions, Roman numerals and spelled-out numbers passed |
| r3 | Deny-list of number words | BLOCK: "a fourth", "threefold", foreign number words passed |
| r4 | **Option C**: Stress, Risk and proposal texts as Python templates; only the Explainer's prose guarded | BLOCK: F1 ("halve", "treble", "tithe"…) and F2 (foreign, romanised and split number words) |
| r5 | **Option A**: the Explainer writes no free text; the model only chooses sentence ids and names from a Python catalogue | BLOCK: F1, a list or dict in a choice crashed the app; F2, the wording "the chosen funds" |
| r6 | Fix of F1 (type checks, catch every error, fall back to default sentences) and F2 ("the funds in this portfolio"), plus a hash check that nothing else changed | PASS (scope limited by the user) |

## Prompts

### 1. Project setup — 2026-12-17 21:02
> Set up this folder as a Python project for a financial machine learning course project that ends
> in a deployed web app with a multi-agent system. Create data/raw, data/clean, notebooks, src, models,
> app, tests, figures, report and a README.md. Create a CLAUDE.md that records these rules:
> (1) never use information from the future when building features or labels;
> (2) every train/test split is ordered in time; (3) every random seed is fixed to 42;
> (4) the trained model is saved to models/ and the app only loads it; the app never retrains;
> (5) inside the app, every number shown comes from a Python tool call, never from an LLM;
> (6) API keys live only in .env (ignored by git) or the host's secrets;
> (7) figures go to figures/ as PNG at 150 dpi; result tables go to report/ as CSV.
> Also add these project-specific rules to CLAUDE.md:
> (8) portfolio weights at month-end t may use only returns dated on or before t, and are held over month t+1;
> (9) every backtest result is reported net of 5 bp per side transaction costs;
> (10) every configuration ever tried is recorded in report/trials_log.csv.
> Then create a virtual environment, install pandas, numpy, scipy, scikit-learn, matplotlib, seaborn,
> yfinance, pyarrow, streamlit, langgraph, langchain-anthropic and python-dotenv, print the versions,
> create .gitignore and .env.example, initialise git, and make the first commit.

**Result:** the folders, `CLAUDE.md` with rules 1–10, `.venv` (Python 3.12), pinned `requirements.txt`, `.gitignore` and `.env.example`. Commit af408c2.

### 2. GitHub identity — 21:08
> The GitHub CLI is signed in as my friend's account ChChy4. Log it out with gh auth logout and help me sign in as jarylgap, so all pushes go to my account only. Do not remove anything else of my friend's.

**Result:** gh logged out of ChChy4. The user signed in as jarylgap. The repo-local git identity was set to jarylgap, and the global git config was left untouched.

### 3. First push — 21:11
> Commit all changes and push to GitHub (origin main). If push asks for login or fails, tell me what to do.

**Result:** pushed to `github.com/jarylgap/p3-hrp`. The user ran `git push origin main` once themselves (12d5dc8..af408c2).

### 4. Harness design — 21:18
> Build a harness for this project. The project is P3: HRP versus mean-variance — does Hierarchical
> Risk Parity give lower out-of-sample risk than minimum-variance and 1/N on 20 ETFs over 2005-2025?
> Design a producer-reviewer team with these agents:
> - data-engineer: downloads and cleans data, checks for look-ahead;
> - ml-modeler: builds the baselines (1/N, minimum-variance) and the main models (HRP, NCO, with and
>   without RMT denoising), runs the walk-forward backtest;
> - leakage-auditor: an adversarial reviewer that hunts for leakage, look-ahead in the estimation
>   window, test-set tuning, uncounted trials and missing costs in every result, and can block a result;
> - agent-engineer: builds the multi-agent system from app/agents.md;
> - app-builder: builds the Streamlit app and deploys it;
> - report-writer: drafts the report and figures from saved results only.
> Every result must pass the leakage-auditor before it is written to report/.
> Follow the rules in CLAUDE.md. Show me the agent list and the workflow before creating files.

**Result:** a proposed agent list and workflow (gates A–D), with open questions for the user. No files yet.

### 5. Harness decisions — 21:21
> 1. Yes, trials_log.csv is a record: log every trial including blocked ones, with an audit_verdict column.
> 2. Do NOT propose a different ETF list. Use exactly these 20: XLB XLE XLF XLI XLK XLP XLU XLV XLY SPY EFA EEM IEF TLT LQD HYG GLD DBC VNQ SHY. Late-starting ETFs enter the universe only after 252 trading days of history. Never back-fill.
> 3. Do not write app/agents.md now. We will do it at a later step.
> 4. Yes: Streamlit Community Cloud, key only in its secrets. Prepare everything, but ask me before the actual deploy.
> 5. Use one-off subagents, not a Workflow.
> Go ahead and create the files.

**Result:** 6 agents, 6 skills, the `p3-harness` orchestrator, `audit_checks.py` and `promote.py`.

### 6. — 21:29
> Yes, commit these files and push to origin main.

**Result:** commit 40023ea.

### 7. Step 1 (data) — 21:30
> Run P3 step 1

**Result:** data-engineer downloaded and cleaned the 20 ETFs, 2004–2025 (yfinance, auto-adjusted). **Gate A PASS** in round 1.

### 8. — 21:32
> is the data download done yet?

### 9. — 21:35
> Yes, commit and push

**Result:** commit 6b21e1a.

### 10. Step 2 (backtests) — 21:39
> Run P3 step 2

**Result:** ml-modeler ran the 19 pre-registered configurations (monthly walk-forward, net of 5 bp per side). **Gate B: 19/19 PASS** in round 1. `promote.py` logged 19 trials and filled `report/`. The 7 primary models were saved to `models/`. The auditor showed that the first RMT design (a KDE Marchenko-Pastur fit) always hit its bound for N ≤ 20. It was replaced by the Laloux moment estimate before any backtest.

### 11. — 21:53
> is the backtest done yet?

### 12. KDE design note — 22:10
> Yes, add the KDE note to the trials log

**Result:** row `design_rmt_kde_mp_fit` in `report/trials_log.csv`: status `abandoned`, verdict `NOT_AUDITED`, never backtested and not counted among the 19 trials.

### 13. — 22:11
> Yes, go ahead with the commit plan and push

**Result:** commits 1ac8a29 and e068bee.

### 14. Results view — 22:13
> Show me report/results_summary.csv in full: annual return, volatility, Sharpe, max drawdown, turnover, max weight and effective number of assets, for all 7 strategies, baselines first. Also the average SHY weight of each method.

**Result:** shown in chat (no files changed). This is where the SHY dominance first appeared.

### 15. Missing-items check — 22:19
> Before the app, check what is still missing from this list and tell me for each one: done (where), or missing. Do not build anything yet.
> 1. Sub-period results for 2008 (Sep 2008 - Mar 2009) and 2020 (Feb - Apr 2020) for all strategies.
> 2. Deflated Sharpe Ratio and the trial count.
> 3. Figures in figures/: correlation heatmap, dendrogram, weights over time per method, cumulative net returns.
> 4. report/prompt_log.md with the prompts I gave and short summaries.
> 5. app/tools.py with: hrp, nco, min_var, equal_weight, stress_test, dendrogram_data, concentration, max_drawdown, plus tests.

**Result:** a done/missing list; all five were missing at that point.

### 16. Decisions on the missing items — 22:21
> My decisions:
> 1. DSR: use 19 trials (backtested configurations only; the abandoned note is not counted). Add a risk-free rate from the 3-month T-bill (e.g. ^IRX via yfinance or FRED DTB3), and keep the rf=0 Sharpe column too.
> 2. Heatmap: full period 2005-2025. Dendrogram: the 252 days to 2025-12-31. Both produced by ml-modeler as audited CSVs, then plotted by report-writer.
> 3. Tools hrp, nco, min_var, equal_weight: live computation for the user's chosen ETFs and date, using the same audited functions from src/ with the frozen configuration (252-day window, single linkage, no tuning). This is applying a frozen method, not retraining. Add this clarification to rule 4 in CLAUDE.md, commit data/clean (small parquet files) so the deployed app has the returns, and add a test that on 2025-12-31 the live weights equal the saved weights in models/. stress_test replays the chosen weights over the 2008 and 2020 crisis-period returns and labels it an illustrative replay; the audited walk-forward sub-period results are shown separately in the Backtest results tab.
> 4. prompt_log.md: you write it, no audit gate, quote my prompts in full with a short summary of what each produced.
> Order: (a) sub-period results, DSR and concentration/effective-N/SHY statistics through ml-modeler and gate B; then tell me and wait for me to give you app/agents.md. After that tools, agents, app, deploy. Figures, prompt_log and report last.

**Result:** an analysis-only run (`20261217-2223-analysis`). The T-bill series passed gate A; `subperiods.csv`, `sharpe_dsr.csv` and `concentration.csv` passed gate B. Rule 4 was clarified in `CLAUDE.md`, and the harness gained table promotion and a seed-constant scan fix. Commits 391bb65, e1ccc9a and b187009 (clean data committed). The heatmap and dendrogram CSVs were not produced (still open).

### 17. — 22:38
> Yes, commit and push

### 18. Agent specification — 22:41
> Now write app/agents.md for the "Portfolio Builder" app, in plain English, and show it to me before building anything. Describe each agent in five lines: job, what it reads, tools it may call, next step, and what it must never do.
> - Supervisor: routes the request; politely rejects off-topic requests.
> - Allocation agent: builds the four portfolios (hrp, nco, min_var, equal_weight) for the user's chosen ETFs and date, using the frozen audited functions and only data up to that date. Label them "current weights", never backtest results.
> - Stress agent: replays the chosen weights over 2008 (Sep 2008 - Mar 2009) and 2020 (Feb - Apr 2020) with stress_test, labelled an illustrative replay, and says which tickers had no data in that window.
> - Explainer agent: explains the clusters in plain English using dendrogram_data.
> - Risk agent (critic, can veto): uses concentration and max_drawdown; rejects any weight above 40% or a crisis drawdown above the user's limit; sends work back to the Allocation agent at most 2 times, otherwise explains why it is rejected.
> - Human approval: the user presses Approve or Reject.
> Every agent: never state a number that no tool returned; never use data after the chosen date.
> Add a "Backtest results" tab that shows only the audited files in report/, with both Sharpe ratios and the DSR, and the note that Sharpe over T-bills is the headline.

**Result:** a draft of `app/agents.md` shown to the user, with two suggested additions and a question about the veto flow.

### 19. Veto flow, option A — 22:44
> A. On a veto, the Allocation agent proposes dropping the over-weight ticker (for example SHY) and reruns the frozen method on the reduced list only after the user agrees, at most 2 rounds. Show the rejected portfolio and the veto reason first, then the proposal. Your two additions (skip crises ending after the chosen date and say why; ETFs with fewer than 252 days are left out and listed) are fine. Update app/agents.md to match and show it to me before building.

**Result:** `app/agents.md` updated and shown.

### 20. Build — 22:47
> Yes, build, in the order you listed.

**Result:** `app/tools.py`, the LangGraph graph in `app/agents/`, the Streamlit app and tests. **Gate C rounds 1 and 2: BLOCK** (rule 5: invented numbers could get through the guard on LLM prose).

### 21. Pause — 23:31
> After agent-engineer reports and you run the full test suite and record the hashes, do NOT start gate C round 3 yet. Commit and push everything, write report/RESUME.md saying "next: gate C round 3, then deploy preparation", and tell me. I will resume after my usage limit resets at 1:40.

**Result:** commits 75ab00d and b66fa77; `report/RESUME.md`.

### 22. Gate C round 3 — 2026-12-18 01:42
> Continue from report/RESUME.md: run gate C round 3.

**Result:** **round 3 BLOCK** (the deny-list missed "a fourth", "threefold" and foreign number words). Stopped and showed options.

### 23. Option C and round 4 — 01:52
> Yes, option C, and I approve a fourth audit round beyond the 3-round limit. Make the Explainer safer by design too: it may only use ticker names and cluster names from dendrogram_data, with no digits and no quantity words in any language, and anything the guard cannot clear is replaced by a fixed template sentence, never shown. If round 4 blocks only on exotic number-word forms in the Explainer, stop and show me the options. I may accept a documented limitation instead of a fifth round. Do not deploy anything.

**Result:** Stress, Risk and proposal texts became Python templates, and only the Explainer still produced prose, behind a guard. **Round 4 BLOCK** (F1: "halve", "treble"…; F2: foreign and split number words). Stopped and showed options.

### 24. — 02:25
> is round 4 done yet?

### 25. Option A and round 5 — 02:26
> Option A, and I approve a fifth audit round. The Explainer writes no free text: the model only chooses which fixed Python sentences to show and which tickers and clusters go in them, and Python writes every word on screen. Also fix the no-key banner so it says the Explainer uses fixed sentences, and tell me the second small fix you mentioned (the message was cut off). If round 5 blocks on anything, stop and show me the options; do not start a sixth round. Do not deploy anything.

**Result:** the choice-only Explainer (`app/agents/catalogue.py`, 18 fixed sentences, validated and fact-checked by Python), and the banner fixed. **Round 5 BLOCK** (F1: a malformed choice crashed the app; F2: the wording "the chosen funds").

### 26. F1 and F2 fixes, round 6 — 02:59
> Option A. Fix F1 (check the pick's type, catch every error, fall back to the default sentences, tests for both cases) and F2 (change the wording to "the funds in this portfolio", with a test). Then run a sixth audit round limited to F1 and F2 and to confirming that nothing else changed (compare with the round 5 hashes). If it blocks on anything outside F1 and F2, stop and show me the options; do not start another round. Do not deploy anything.

**Result:** **gate C round 6 PASS** (full suite 785 passed; static scan PASS).

### 27. — 03:17
> Commit and push everything since b66fa77 to origin main. Then confirm that git status is clean and give me the latest commit hash.

**Result:** commit 9ae784c; the tree was clean.

### 28. Agent scenarios — 03:30
> Do tests/scenarios.md and report/agent_tests.csv exist with all 10 scenarios (7 ordinary, 3 hostile) and the pass rate? If not, create and run them, show me each result, and tell me where the app handles each one.

**Result:** they did not exist. `tests/scenarios.md` was written; the user stopped the first test run part-way through.

### 29. — 03:47
> now .env is there. can you see it?

**Result:** confirmed that `.env` exists, holds `ANTHROPIC_API_KEY` and is git-ignored. The key was not printed.

### 30. Three-mode scenario run — 03:48
> Yes. Finish the half-written test file, then run all 10 scenarios in three modes: no model, fake model, and the live model using the key in .env. Keep the live run small: one pass per scenario, no retries beyond one, and stop if the cost looks higher than a dollar. Do not change the app. If a live scenario fails, record it honestly and tell me, do not fix it. Add a "live" column to report/agent_tests.csv with the pass rate per mode. Never print or log the key. Commit and push when done.

**Result:** no model 10/10, fake model 10/10, **live 0/10**. All 72 live calls failed client-side with a ValueError (`temperature=0` is not allowed for `claude-sonnet-5-5`): 0 tokens, $0. Recorded as is.

### 31. Table promotion and the temperature fix — 04:07
> First finish the current table: audit it, promote it to report/agent_tests.csv, commit and push. Then: drop the temperature setting from make_llm() in app/agents/graph.py (no other change), run a limited audit that only checks the diff is that one line and that gate C results are otherwise unchanged (compare hashes), then rerun the live mode for the 3 hostile scenarios and 2 ordinary ones, add the results to the live column, commit and push. Stop if the cost goes above a dollar. Do not start a full new audit round.

**Result:** the table audit PASS, and `promote.py --gate C` was added (eda64ee). The one-line fix passed its limited audit. The live rerun of H1, H2, H3, O1, O7 was **5/5 PASS**: 44 calls, 152,119 input and 9,418 output tokens, $0.3984. Commit b308e8c.

### 32. — 04:42
> What is the shell still running? Is anything left uncommitted? If it is not needed, stop it.

**Result:** nothing from this project was running, and nothing was uncommitted.

### 33. Figures — 08:09
> Make these 3 figures now, quickly, with report-writer from the audited CSVs in report/ only (no new computation of results), at 150 dpi in figures/:
> 1. cumulative_net_returns.png: cumulative net return of 1/N, min-variance, HRP and NCO (no RMT), log scale, 2005-2025, with 2008 and 2020 crisis windows shaded.
> 2. weights_over_time.png: SHY weight over time for min-variance, HRP, NCO and 1/N.
> 3. metrics_bars.png: bars of annual volatility, max drawdown and Sharpe over T-bills for the four strategies, baselines first.
> Use clear titles and readable fonts for a projector. Run only the plot-check part of the gate, not a full audit. Commit and push, then tell me the file names. Be done in 15 minutes.

**Result:** the three figures, made by `src/plots.py`; the plot check passed. Commit 4e3d58c.

### 34. The "Optional request" field — 08:41
> Read-only question, do not edit or commit anything.
>
> In the Streamlit app, the "Optional request (leave empty to just build)" field: what exactly does the Supervisor do with its text?
>
> 1. If I type "DBC, HYG, SPY, TLT, GLD on 2006-06-30", does the app change the ETF list and the date it uses for the build, or is that text only classified (in scope / out of scope) and the widgets above stay in control?
> 2. Show me the file and function where this is decided, in 5 lines or fewer.
> 3. Is the current behavior intended according to app/agents.md? One sentence.
> 4. If it is a bug or a gap, tell me the smallest fix, but do NOT apply it.
>
> Answer in under 120 words.

**Result:** the text only picks a route; the ETFs and date always come from the widgets (`app/agents/graph.py`, `supervisor`). This matches `app/agents.md`. It is a UX gap (the text is ignored without notice); the suggested relabel was not applied.

### 35. Final deliverables — 12:12
> Finish the P3 deliverables. Use only the audited files in report/ for any number; do not recompute anything and do not invent figures. Do not touch .env or print any key. Work in this order and commit after each step:
>
> 1. README.md: what the project asks, the result in 5 lines (hypothesis not supported; SHY dominance; Sharpe over T-bills; DSR with 19 trials), how to run locally (py launcher on Windows), the deployed app URL, the folder map, the limits (survivorship, 5 of 10 agent scenarios re-run live).
> 2. report/prompt_log.md: the prompts and the decisions we made (gate A to D, the number guard option A, the temperature fix). Keep it factual, from CLAUDE.md and git log.
> 3. report/report.md for a 5-page PDF: results first (about 2 pages), then the test design and the 19 trials, data and leakage checks, the agent system and its 10 scenarios, limits and next steps. Use figures/ images.
> 4. Run the 11 checks from the project brief and give me a yes/no table. Fix only what is clearly a no and cheap to fix.
>
> Finish with a short list of what is left for me. Stop and ask me before any change to src/, app/ or tests/.

The user also gave the deployed app URL and the 11 checks from the project brief in answers to questions.

**Result:** README (a6471c2), this log, the report and the check table (see the commits that follow).

### 36. Live rerun of O2–O6 and cleanup — 12:35
> Rerun O2–O6 live and remove the stale temperature constant

**Result:** `TEMPERATURE = 0` was removed from `app/agents/graph.py` and the `make_llm()` docstring was fixed, with no change in behaviour. The scenario test's labels were fixed so kept live results name their own run. O2–O6 were run live once each: O2, O3, O4 and O6 PASS, and **O5 FAIL** (15/16). In 2 of 7 Explainer choices the model broke the format, and the app fell back as designed. This was recorded as is, with no app change and no rerun. All 10 live results are now after the fix: 9/10 over two runs. The limited gate C audit passed and the table was promoted (ea385d2). The report and README were updated. Gate D round 3 blocked because a cost figure no longer traced to `report/`; it was removed, and round 4 passed.

### 37. Relabel the field — 12:50
> Relabel the Optional request field

**Result:** in `app/streamlit_app.py` the field is now "Optional note (only routes the request; leave empty to build)". A help text and a caption say that it never changes the ETFs or the date, and that questions go in the "Follow-up question" box after a build. Gate C (limited) round 1 blocked the first wording, "Optional question", because the start form turns questions into a plain build without answering them. Round 2 passed. Full suite: 801 passed, 10 skipped. The report was updated, and gate D round 5 passed. This applies the relabel suggested in prompt 34.

## Gate D (report)

Run `20261218-1219-report`. report-writer drafted `report/report.md` with a claims file (144 rows) tracing every decimal number to an audited CSV cell. Before the audit, the gate D claim check in `audit_checks.py` was fixed: claims can name a key column (tables keyed by `audit_run_id` were read from the wrong row) and a scale of 1 or 100 for percentages (`CLAUDE.md` change log).

- **Round 1 BLOCK:** "SHY is never the largest position for 1/N" (it ties on every rebalance; wording forbidden by the gate B verdict); missing gate B caveats (turnover excludes the first build, w504 not like-for-like, correlated DSR trials, sub-period bounds, departures from Lopez de Prado, adjusted prices not point-in-time); an overclaim about what gate D checks; the gate C round 5 cause; the Human approval step.
- **Round 2 PASS:** all six findings fixed and all seven caveats stated; test suite 801 passed, 10 skipped.
- **Round 5 (after the relabel):** PASS.
- **Rounds 3–4 (after the O2–O6 live rerun):** the live-result text was updated. Round 3 blocked on a cost figure that no longer traced to `report/`; it was removed, and round 4 passed.
