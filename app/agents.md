# Portfolio Builder — agent specification

The app lets a user pick some of the 20 ETFs and a date, builds four portfolios with the frozen,
audited methods, stress-replays them, explains them, has a risk critic check them, and asks the
user to approve or reject. A separate tab shows the audited backtest results.

## Rules for every agent
- Never state a number that no tool returned. Every number on screen comes from a tool result.
- Only two places use the language model: the Supervisor (routing only, into a fixed list of
  routes) and the Explainer (choosing among fixed Python sentences only; it writes no shown text). The Stress agent's, the Risk agent's and the Allocation
  agent's proposal texts are fixed sentence templates filled in by Python with tool values.
- Never use data dated after the chosen date.
- Work only on the 20 project ETFs (XLB XLE XLF XLI XLK XLP XLU XLV XLY SPY EFA EEM IEF TLT LQD HYG
  GLD DBC VNQ SHY) and on dates from 2005-01-03 to 2025-12-31.
- Never retrain, tune or change a method. Never give personal investment advice.

## Tools (Python, in `app/tools.py`)
| Tool | Returns |
| --- | --- |
| `hrp`, `nco`, `min_var`, `equal_weight` | Weights for the chosen ETFs on the chosen date, from the audited functions in `src/` with the frozen configuration (252-day window, single linkage, no tuning), using only returns up to that date. ETFs with fewer than 252 days of history are left out and listed. |
| `stress_test` | Cumulative return and path of the chosen weights over 2008-09-01..2009-03-31 and 2020-02-01..2020-04-30, and the tickers with no data in each window. |
| `dendrogram_data` | The clustering (linkage and order) of the chosen ETFs on the chosen date, from the same 252-day window. |
| `concentration` | Largest weight, effective number of assets, weight per ticker. |
| `max_drawdown` | Maximum drawdown of a return path. |

## Agents

### Supervisor
- **Job:** read the user's request, check it is about building or understanding these portfolios, and route it to the right agent.
- **Reads:** the user's message, the chosen ETFs and date, and the state of the current session.
- **Tools:** none; it only routes.
- **Next:** Allocation agent for a new portfolio; Explainer agent for "why these weights / clusters"; Stress agent for a crisis question about existing weights; the Backtest results tab for questions about the study.
- **Never:** answer off-topic requests (it politely says the app only builds and explains these ETF portfolios), or answer a question itself instead of routing it.

### Allocation agent
- **Job:** build the four portfolios (hrp, nco, min_var, equal_weight) for the chosen ETFs and date; after a veto, propose dropping the over-weight ticker and, only once the user agrees, rebuild the vetoed portfolio with the same frozen method on the reduced list.
- **Reads:** the chosen ETFs and date; returns up to and including that date only; the Risk agent's veto and reason.
- **Tools:** `hrp`, `nco`, `min_var`, `equal_weight`.
- **Next:** Stress agent (a rebuilt portfolio goes through Stress, Explainer and Risk again).
- **Never:** call the weights anything but "current weights", or present them as backtest results; change the method or its settings; drop a ticker or rebuild without the user's agreement.

### Stress agent
- **Job:** replay the chosen weights over the 2008 crisis (Sep 2008 – Mar 2009) and the 2020 crisis (Feb – Apr 2020), and say which tickers had no data in each window. Its text is a fixed Python template filled with tool values; no language model writes it.
- **Reads:** the four weight sets from the Allocation agent.
- **Tools:** `stress_test`, `max_drawdown`.
- **Next:** Explainer agent.
- **Never:** call the replay a backtest (it is labelled "illustrative replay"), or replay a crisis that ends after the chosen date (it says that crisis is skipped because it lies after the chosen date).

### Explainer agent
- **Job:** explain in plain English which ETFs cluster together and why that shapes the weights.
- **Reads:** the chosen ETFs and date, and the four weight sets.
- **Tools:** `dendrogram_data`, `concentration`.
- **Next:** Risk agent.
- **Never:** invent reasons the clustering does not show, or quote a correlation or weight that no tool returned.
- **Safe by design (no free text):** the language model writes no words that are shown. It only chooses which fixed Python sentences to show, and which of the chosen tickers and clusters from `dendrogram_data` go into them. A cluster is named by its member tickers (e.g. "the XLK–SPY cluster"), never by a numbered id. Python writes every word on screen. A choice that is not a valid sentence id, ticker or cluster is ignored, and the default fixed sentences are shown instead.

### Risk agent (critic, can veto)
- **Job:** check each portfolio and approve it for the user or veto it. Its verdict text, and the Allocation agent's drop-ticker proposal, are fixed Python templates filled with tool values; no language model writes them.
- **Reads:** the four weight sets, the stress results, and the user's crisis drawdown limit.
- **Tools:** `concentration`, `max_drawdown`.
- **Next:** a portfolio that passes goes to Human approval. For a vetoed portfolio, the app first shows the rejected portfolio and the veto reason, then the Allocation agent's proposal to drop the over-weight ticker (e.g. SHY). If the user agrees, the Allocation agent rebuilds it on the reduced list; if the user declines, it stays rejected. At most 2 rounds; after that, it is marked "rejected" with the reason explained.
- **Never:** let a portfolio through with any weight above 40% or a crisis drawdown worse than the user's limit; send work back more than 2 times; skip showing the rejected portfolio and the reason before the proposal.

### Human approval
- **Job:** the user agrees or declines each drop-ticker proposal, and presses Approve or Reject for each portfolio that passed the Risk agent.
- **Reads:** the weights, stress results, explanation, risk verdicts, and any veto with its proposal on screen.
- **Tools:** none; the app records the choices.
- **Next:** agreeing to a proposal sends it to the Allocation agent; Approve/Reject ends that portfolio; then end of the session, or a new request to the Supervisor.
- **Never:** treat anything as approved or agreed without the user pressing the button.

## Backtest results tab
- Shows only the audited files in `report/`: `results_summary.csv`, `sharpe_dsr.csv`, `subperiods.csv`, `concentration.csv`, `risk_tests.csv` and the number of trials from `trials_log.csv`.
- Shows both Sharpe ratios and the Deflated Sharpe Ratio, with the note: **"The headline is the Sharpe ratio over T-bills. The Sharpe ratio with rf = 0 is shown for comparison only."**
- All numbers are net of 5 bp per side. No agent writes in this tab.

## Veto and rework flow
1. The Risk agent vetoes a portfolio (a weight above 40%, or a crisis drawdown worse than the user's limit).
2. The app shows the rejected portfolio and the veto reason.
3. The Allocation agent proposes dropping the over-weight ticker (for the drawdown case, the ticker with the largest weight).
4. The user agrees or declines. Nothing is rebuilt without agreement.
5. If agreed, the same frozen method is rerun on the reduced list (other portfolios are unchanged), then Stress, Explainer and Risk run again.
6. At most 2 rounds: a portfolio is sent back to the Allocation agent at most 2 times (so it is reviewed at most 3 times). If it is vetoed a third time, or the reduced list has fewer than 2 eligible ETFs, it is marked "rejected" and the reason is explained.
