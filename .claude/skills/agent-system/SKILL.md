---
name: agent-system
description: How to build the P3 multi-agent system in app/agents/ (LangGraph + ChatAnthropic) from the user's specification in app/agents.md, so that every number comes from a Python tool call. Use when agent-engineer builds or changes the app's agents, tools or graph. Not for the Streamlit layout and not for writing app/agents.md.
---

# Multi-agent system for P3

## Start condition
`app/agents.md` is the specification and the user writes it. If it is missing, stop and report it. Do not invent agents, roles or prompts that the specification does not describe; ask through the orchestrator instead.

## Rule 5 is the design constraint
Every number the user sees comes from a Python tool call, never from the LLM. Build it so the rule holds by construction, not by prompting:
- **Tools compute, the LLM narrates.** Each tool is a plain Python function in `app/tools.py` that reads `models/`, `report/` or the committed `data/clean/` files, or calls an audited function in `src/` on that data, and returns a dict of values with their source (`{"value": 0.0812, "label": "HRP annualised net volatility", "source": "report/results_summary.csv"}`).
- **Frozen method, applied live (CLAUDE.md rule 4 clarification).** The portfolio tools call the audited functions in `src/` with the frozen configuration (252-day window, single linkage, no tuning) on the user's ETFs and date, using only returns up to that date. They never change a setting. A test must show that on 2025-12-31 with all 20 ETFs each tool reproduces the saved weights in `models/` exactly.
- **Numbers reach the screen from tool output.** The graph returns the tool results alongside the LLM's text. The app renders numbers from the tool results; the text may refer to them but the app never parses numbers out of LLM text.
- Add a guard that flags any digit in the LLM's final text that does not appear in that turn's tool results, and a test for it.
- Tools never train, fit or re-run the backtest (rule 4).

## Structure
- `app/agents/graph.py` — the LangGraph `StateGraph`, built by `build_graph(llm=None)` so tests can pass a fake LLM.
- `app/tools.py` — the tools and their docstrings (the LLM sees the docstrings); tests in `tests/test_tools.py`.
- `app/agents/prompts.py` — system prompts from `app/agents.md`.
- Model: `ChatAnthropic` from `langchain-anthropic`. Use a current Claude model ID, set in one constant so it is easy to change. Do not set `temperature`, `top_p` or `top_k`: `claude-sonnet-5-5` rejects non-default values (langchain-anthropic refuses before sending). Determinism does not matter for safety here, because no model text is shown.

## Keys (rule 6)
Read `ANTHROPIC_API_KEY` from the environment (loaded by `python-dotenv` locally, from `st.secrets` on Streamlit Cloud). Never put a key in code, tests, logs or the run folder. If the key is missing, the app must show a clear message and still display the tool-computed numbers.

## Tests (`tests/test_agents.py`)
Run without a key: a fake LLM that requests each tool; assert tool outputs match the CSV/model values; assert the digit guard catches an invented number; assert no tool imports `run_backtest` or calls `.fit(`.
