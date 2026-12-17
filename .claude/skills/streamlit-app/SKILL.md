---
name: streamlit-app
description: How to build the P3 Streamlit app that loads the saved model and audited results, run it locally, and prepare deployment to Streamlit Community Cloud with the key in its secrets. Use when app-builder builds or changes the app UI or deploy setup. Not for the agent graph, and never for the actual deploy, which the user performs after approval.
---

# Streamlit app for P3

## Rules that shape the app
- **Load, never train (rule 4).** Read `models/manifest.json` and the files it lists, and the CSVs in `report/`. No `.fit(`, no backtest calls, no data downloads in `app/`. Cache loads with `st.cache_resource` / `st.cache_data`.
- **Numbers from tools (rule 5).** Numbers on screen come from the loaded files or from tool results returned by the agent graph in `app/agents/`. Never display a number taken from LLM text.
- **Keys (rule 6).** `ANTHROPIC_API_KEY` comes from `st.secrets` on Streamlit Cloud, or the environment via `python-dotenv` locally. Never write a real key to any file.

## Layout
- Entry point `app/streamlit_app.py`.
- Pages: overview (research question, out-of-sample period, cost assumption "net of 5 bp per side"); results (table from `report/`, cumulative net return and rolling volatility charts drawn from the CSVs); current weights (from `models/`); assistant (chat using `app.agents.graph.build_graph`, showing the tool results that back each answer).
- If a file is missing, show which one and why it is needed instead of crashing.

## Local run
`.venv/Scripts/python -m streamlit run app/streamlit_app.py --server.headless true`. Confirm it starts and that each page loads without errors; report the result. Stop the server afterwards.

## Deploy preparation (do not deploy)
- `requirements.txt` at the repo root lists everything the app imports (already pinned).
- `.streamlit/config.toml` for theme/server settings only; no secrets.
- The app reads only committed files: check that the `models/` and `report/` files it needs are tracked by git (the data folders are git-ignored, so the app must not need them).
- Write a deploy checklist in your notes: repo `jarylgap/p3-hrp`, branch `main`, main file `app/streamlit_app.py`, Python 3.12, and the secret to add in the Streamlit Cloud settings: `ANTHROPIC_API_KEY = "..."` (the user pastes the real value there, never in chat).
- The orchestrator asks the user before deploy; the user deploys at share.streamlit.io.
