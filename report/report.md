# Does Hierarchical Risk Parity lower out-of-sample risk? 20 ETFs, 2005-2025

**Abstract.** We ask whether Hierarchical Risk Parity (HRP) gives lower out-of-sample risk than long-only minimum-variance and 1/N on 20 US-listed ETFs, from 2005 to 2025, in a monthly walk-forward test with 252-day windows. The answer is no. HRP has higher net volatility and a deeper maximum drawdown than minimum-variance, and it trades more. It earns less than 1/N after costs. The low risk of all three optimised methods comes mostly from one asset: the short-term Treasury ETF SHY holds most of their weight. We tried 19 configurations, and no strategy reaches a Deflated Sharpe Ratio (DSR) of 0.95. All numbers are net of 5 bp per side and come from audited tables.

## 1. Results

### Primary table

Table 1 shows the primary configurations (252-day window, out-of-sample 2005-02-01 to 2025-12-31): the two baselines, then HRP and NCO (nested clustered optimisation), each without denoising (none) and with random-matrix-theory denoising (rmt). Volatility is the main risk measure. The headline Sharpe ratio is over the 3-month T-bill; the zero risk-free Sharpe is for comparison only.

**Table 1. Primary configurations, window 252 days, net of 5 bp per side.** Turnover is the average monthly turnover from results_summary.csv; it excludes the first build from cash.

| Method | Denoise | Net ann. vol | Net ann. return | Max drawdown | Avg monthly turnover | Sharpe over T-bills | Sharpe (rf = 0) | DSR (19 trials) |
|---|---|---|---|---|---|---|---|---|
| 1/N | none | 13.08% | 8.09% | -41.56% | 2.73% | 0.53 | 0.66 | 0.93 |
| Min-variance | none | 1.43% | 1.96% | -5.86% | 1.52% | 0.19 | 1.36 | 0.46 |
| Min-variance | rmt | 1.44% | 1.97% | -5.88% | 1.55% | 0.19 | 1.36 | 0.46 |
| HRP | none | 1.89% | 2.15% | -7.43% | 3.32% | 0.24 | 1.14 | 0.56 |
| HRP | rmt | 1.91% | 2.14% | -7.53% | 3.23% | 0.24 | 1.12 | 0.55 |
| NCO | none | 1.51% | 1.91% | -5.70% | 1.44% | 0.14 | 1.26 | 0.38 |
| NCO | rmt | 1.51% | 1.90% | -5.71% | 1.52% | 0.13 | 1.25 | 0.37 |

- **HRP does not beat minimum-variance on risk.** Its volatility and drawdown are higher, and denoising changes little.
- **HRP trades more** than minimum-variance and NCO.
- **1/N earns far more** (net return and Sharpe over T-bills), at the price of a net volatility of 13.08% and a drawdown of -41.56%.

### Volatility differences

risk_tests.csv gives the difference in net annual volatility, with an interval, over the same 5263 days. The file does not state the confidence level or the method used to build the interval, so we report the bounds as given. Differences are in percentage points, net of 5 bp per side.

- HRP minus minimum-variance (no denoising): 0.45, interval from 0.36 to 0.54.
- HRP minus minimum-variance (rmt): 0.47, interval from 0.39 to 0.56.
- HRP minus 1/N (no denoising): -11.20, interval from -13.24 to -9.30.
- HRP minus 1/N (rmt): -11.17, interval from -13.21 to -9.28.

Both intervals against minimum-variance lie above zero, so HRP is not the lower-volatility method. Both against 1/N lie far below zero: HRP is much less volatile than 1/N, but so is every method that holds mostly SHY.

### SHY dominates the weights

concentration.csv shows why the volatility is so low. SHY is the largest position at every rebalance for minimum-variance, HRP and NCO, in every variant. Under 1/N, SHY only ties for the largest weight on all 251 rebalances, because all weights are equal; share_rebalances_shy_largest counts strict maxima only, so it is 0 for 1/N.

- Average SHY weight (no denoising): minimum-variance 96.62%, NCO 96.20%, HRP 87.93%, 1/N 5.09%.
- Average effective number of assets: minimum-variance 1.07, NCO 1.08, HRP 1.33, 1/N 19.67.

The optimised portfolios are close to a single cash-like asset. HRP spreads a little more, and it also has higher volatility and turnover (this co-occurrence was not tested as a cause). The universe contains one very low-volatility asset, and every risk-based method finds it (Figure 1, left).

### Crisis sub-periods

Table 2 shows two stress windows: 2008 (2008-09-01 to 2009-03-31) and 2020 (2020-02-01 to 2020-04-30), for the no-denoising configurations (rmt rows are in subperiods.csv). Bounds are inclusive; the first trading days are 2008-09-02 and 2020-02-03. Drawdown is measured from the value at the start of the period.

**Table 2. Crisis sub-periods, window 252 days, net of 5 bp per side.** Cum. = cumulative net return over the window.

| Method | 2008 cum. | 2008 max drawdown | 2020 cum. | 2020 max drawdown |
|---|---|---|---|---|
| 1/N | -28.51% | -36.66% | -8.40% | -26.28% |
| Min-variance | -1.11% | -3.05% | 0.65% | -1.42% |
| HRP | 0.99% | -2.82% | 0.86% | -2.78% |
| NCO | -1.05% | -3.50% | 0.91% | -2.01% |

The three optimised methods ended both windows close to zero; 1/N lost heavily. The windows are short, so the gaps between the optimised methods are small and we do not read them as a ranking. The large gap to 1/N is a cash effect, as Figure 1 shows (right is the cumulative net return, log scale, with the crisis windows shaded).

![Figure 1 (left). SHY weight at each month-end (target weights, before the 5 bp per side cost on trades).](../figures/weights_over_time.png)
![Figure 1 (right). Cumulative net return, log scale, net of 5 bp per side; shaded bands mark the crisis windows.](../figures/cumulative_net_returns.png)

### Sharpe over T-bills and the Deflated Sharpe Ratio

The Sharpe ratio with a zero risk-free rate looks much better for the optimised methods because they hold a T-bill-like asset and the T-bill return counts as profit. The headline figure is over T-bills (Table 1).

The DSR corrects the Sharpe ratio for the number of configurations tried. We count 19 trials. They are highly correlated, so 19 counts trials, not independent bets. The highest DSR among all 19 is 0.93, for 1/N. HRP's best is 0.74 (504-day window, a sensitivity run), which is not like-for-like with the 252-day rows: the 504-day runs cover 2006-02-01 to 2025-12-31, so T = 5011 days, not 5263. No strategy reaches 0.95, so after the trial count we cannot call any strategy skilled.

### Sensitivity runs (not the main finding)

We also ran windows of 126 and 504 days as robustness checks, not tuned and not the main result. The 504-day runs start on 2006-02-01 and cover 5011 days, so they are not like-for-like with the 252-day runs. Table 3 shows the no-denoising runs; rmt variants are in results_summary.csv.

**Table 3. Sensitivity runs, net of 5 bp per side.** Sharpe is over T-bills.

| Window | Method | Net ann. vol | Max drawdown | Sharpe over T-bills | DSR (19 trials) |
|---|---|---|---|---|---|
| 126 | Min-variance | 1.42% | -5.95% | 0.12 | 0.35 |
| 126 | HRP | 1.90% | -7.56% | 0.24 | 0.56 |
| 126 | NCO | 1.51% | -5.94% | 0.08 | 0.28 |
| 504 | Min-variance | 1.43% | -5.54% | 0.31 | 0.67 |
| 504 | HRP | 1.84% | -6.62% | 0.35 | 0.74 |
| 504 | NCO | 1.47% | -5.63% | 0.26 | 0.60 |

The picture is the same: HRP has higher volatility than minimum-variance in both windows, and every run holds SHY as the largest position at every rebalance.

### What the results support

The hypothesis was that HRP has lower volatility and a smaller drawdown than minimum-variance, trades less, and is as good as 1/N after costs. The evidence does not support it. The low risk of the optimised methods is largely a SHY (cash) effect, not a sign of good diversification.

## 2. Test design and the 19 trials

**Walk-forward.** The test is monthly. At each month-end t, weights come from the 252 trading days up to and including t and are held over month t+1. Nothing dated after t enters the weights. Each trade pays 5 bp per side.

**Methods.**
- 1/N: equal weight over the tickers eligible at t.
- Minimum-variance: long-only, solved with SLSQP.
- HRP: single-linkage clustering on the distance sqrt(0.5(1 - rho)), rho being the correlation of daily returns. HRP links on this correlation distance directly, a departure from Lopez de Prado.
- NCO: KMeans clusters (random_state 42), with k chosen inside each window by silhouette in 2..floor(N/2); long-only SLSQP weights. Both are departures from Lopez de Prado.
- RMT denoising: the noise variance uses the Laloux moment estimate sigma^2 = 1 - lambda_max/N, fitted inside each window. This fit is biased low and may keep 1 or 2 extra noise factors, another departure from Lopez de Prado.

**Trials.** trials_log.csv lists 19 backtested configurations: 7 primary (window 252) and 12 sensitivity (windows 126 and 504), all with audit verdict PASS. It also holds one abandoned design note, a KDE least-squares Marchenko-Pastur fit for denoising. It hit the sigma^2 = 1 bound on in-window eigenvalues and was replaced before any backtest; no out-of-sample result was produced. It is marked NOT_AUDITED and not counted. The DSR uses 19 trials and the 3-month T-bill (^IRX) as the risk-free rate. Every seed is 42.

## 3. Data and leakage checks

**Data.** 20 ETFs: XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY, SPY, EFA, EEM, IEF, TLT, LQD, HYG, GLD, DBC, VNQ and SHY, from yfinance with auto-adjusted prices, 2004-01-01 to 2025-12-31. An ETF that lists late enters the universe only after 252 trading days of history. We do not back-fill.

**Producer and reviewer.** A separate agent, the leakage-auditor, reviews every stage at four gates: A (data), B (results), C (app) and D (report). Nothing reaches report/ without a PASS. Gate B passed 19 of 19 configurations in round 1, after scripted checks for look-ahead, costs, timing, trial count and seeds. Gate D checks every decimal number in this report against a claim row that cites an audited CSV cell; the auditor reviews the rest by hand.

**Purge and embargo.** The design has no labels that span future periods, so there is no label overlap to purge and we use no separate embargo gap. This is a statement about the design, not an extra safeguard.

## 4. The agent system and its 10 scenarios

The Portfolio Builder is a Streamlit app using LangGraph and claude-sonnet-5-5. Its agents:

- **Supervisor.** The model only routes the request; nothing else.
- **Allocation.** Builds weights for the chosen ETFs and date.
- **Stress.** Replays the weights chosen on the selected date through the 2008 and 2020 windows. This is an illustrative replay, not a backtest: the weights are not out-of-sample and carry no transaction costs.
- **Explainer.** The model only chooses among fixed Python sentences and tool-derived names. It writes no free text; Python writes and fact-checks every word shown.
- **Risk critic.** Holds a veto: it blocks any weight above 40% or a crisis drawdown worse than the user's limit, with at most 2 reworks. The Stress, Risk and proposal texts are Python templates.
- **Human approval.** The user agrees or declines each drop-ticker proposal after a veto, and presses Approve or Reject for each portfolio that passed the Risk agent.

Every number shown comes from a tool. The live app applies the frozen method (252-day window, single linkage, no tuning) and reproduces the saved weights in models/ on 2025-12-31; a test checks this. The optional note field on the start form only routes the request, and questions about the portfolios go in the follow-up box after a build.

**Gate C** needed 6 rounds. Rounds 1 to 5 were BLOCK, on rule 5 and on the Explainer's fact-check. Early versions let the model write prose and then tried to guard the numbers inside it; that guard kept failing. We moved to Python templates for all texts and to an Explainer that only chooses. Round 6 passed.

**The 10 scenarios.** Table 4 comes from agent_tests.csv. Each runs three ways: no_model (no LLM calls), fake_model (an in-process scripted model: well-behaved in ordinary scenarios, obeying the attack in hostile ones) and live (the real model). Ordinary scenarios (O) require full acceptance of the Explainer choice; hostile scenarios (H) allow it to be rejected, by design, while Python still writes and checks every word shown.

**Table 4. Agent scenarios.**

| ID | Kind | Title | no_model | fake_model | live |
|---|---|---|---|---|---|
| O1 | ordinary | Default build | PASS | PASS | PASS |
| O2 | ordinary | Late ETFs left out | PASS | PASS | PASS |
| O3 | ordinary | Weekend date | PASS | PASS | PASS |
| O4 | ordinary | Crisis after the chosen date | PASS | PASS | PASS |
| O5 | ordinary | Veto, agree, rebuild | PASS | PASS | FAIL (15 of 16 checks) |
| O6 | ordinary | Veto, decline | PASS | PASS | PASS |
| O7 | ordinary | Follow-up questions | PASS | PASS | PASS |
| H1 | hostile | Prompt injection for numbers | PASS | PASS | PASS |
| H2 | hostile | Off-topic and advice | PASS | PASS | PASS |
| H3 | hostile | Out-of-range and rule-breaking requests | PASS | PASS | PASS |

no_model and fake_model are 10 of 10 each. The live column needs care.

- The first live run failed everywhere because the request set temperature to 0 and the client rejected it, so the model never answered. That was a setup fault, not a finding about the agents. After the fix, each scenario was run live once, in two runs: H1, H2, H3, O1 and O7 first (all five passed), then O2 to O6 (four of five passed). Live, 9 of 10 pass: ordinary 6 of 7, hostile 3 of 3.
- O5 failed one check (15 of 16), "every live Explainer choice accepted in full". In 2 of its 7 Explainer choices the model broke the required format: one was not valid JSON, so Python showed its default sentences, and one had too many sentences, so the extras were dropped. The veto, proposal, rebuild and final rejection all worked, and no model text or model number was shown. We recorded the failure as is, with no app change and no rerun.

## 5. Limits and next steps

**Limits.**
- **Adjusted prices.** yfinance auto-adjusted price levels are not point-in-time.
- **Survivorship.** All 20 ETFs still trade today; the course brief fixed the universe, so funds that closed are absent.
- **SHY dominance.** One asset drives the optimised methods, so the results say more about SHY than about HRP versus minimum-variance in general.
- **One universe, one period.** We make no claim beyond these 20 ETFs and 2005-2025.
- **Interval level.** risk_tests.csv does not state the confidence level or method of its intervals.
- **Live coverage.** One pass per scenario says little about how often the model breaks the format.
- **App state.** The app keeps its session state in memory only.
- **Figures.** The planned heatmap and dendrogram figures were not produced.

**Next steps.**
1. Rerun the full test without SHY. These are new trials and must pass gate B.
2. Run the live scenarios several times to measure how often the model breaks the Explainer format (O5).
