# p3-hrp

A financial machine learning course project that ends in a deployed web app (Streamlit) backed by a
multi-agent system (LangGraph + Claude).

## Structure

| Folder | Contents |
| --- | --- |
| `data/raw/` | Downloaded data, never edited by hand |
| `data/clean/` | Processed data |
| `notebooks/` | Exploration and analysis notebooks |
| `src/` | Project code: features, labels, models, backtest |
| `models/` | Trained, saved models |
| `app/` | Streamlit app and agents |
| `tests/` | Tests |
| `figures/` | Figures (PNG, 150 dpi) |
| `report/` | Result tables (CSV), trials log, report |

## Setup

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in ANTHROPIC_API_KEY
```

## Rules

The project rules (no look-ahead, time-ordered splits, seed 42, 5 bp per side costs, trials log, and
so on) are in [CLAUDE.md](CLAUDE.md).
