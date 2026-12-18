"""Portfolio Builder: Streamlit front end.

Tab 1 builds four portfolios with the frozen, audited methods through the agent graph
(app/agents/graph.py). Tab 2 shows the audited backtest tables in report/.

Rules kept here:
- Rule 4: nothing is trained and no backtest is run here. The app loads files and calls the graph.
- Rule 5: every number on screen comes from `versions[k]["tools"]` / `["verdict"]` (tool results)
  or from a report CSV. LLM text (`texts`, `reply`) is shown as prose and never parsed.
- Rule 6: the API key is read by app/agents/graph.py (environment / .env / st.secrets). It is
  never written anywhere by this file.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

from app.agents import graph as G  # noqa: E402
from app.tools import CRISES  # noqa: E402

REPORT = ROOT / "report"
TICKERS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "SPY",
           "EFA", "EEM", "IEF", "TLT", "LQD", "HYG", "GLD", "DBC", "VNQ", "SHY"]
MIN_DATE, MAX_DATE = dt.date(2005, 1, 3), dt.date(2025, 12, 31)
METHOD_NAMES = {"hrp": "HRP", "nco": "NCO", "min_var": "Minimum variance", "equal_weight": "1/N (equal weight)"}
CRISIS_LABELS = {"gfc_2008": "2008 crisis", "covid_2020": "2020 crisis"}  # words only; dates come from the tool
STATUS_TEXT = {"building": "building", "vetoed": "vetoed, waiting for your answer",
               "awaiting_approval": "passed the Risk agent, waiting for Approve / Reject",
               "approved": "approved by you", "rejected": "rejected", "error": "error"}
HEADLINE_NOTE = ("The headline is the Sharpe ratio over T-bills. "
                 "The Sharpe ratio with rf = 0 is shown for comparison only.")
COST_NOTE = "Net of 5 bp per side."

st.set_page_config(page_title="Portfolio Builder", layout="wide")


# ====================================================================== helpers
def esc(text: str) -> str:
    """Escape '$' so prose is not rendered as LaTeX."""
    return str(text).replace("$", "\\$")


def pct(x: float) -> str:
    return f"{x:.2%}"


def val(block):
    return block.get("value") if isinstance(block, dict) else block


def prose(text_obj: dict | None, label: str, names_only: bool = False) -> None:
    """Show a text by its source. Python writes every word on screen.

    template: a fixed sentence (names only when names_only, else values from tools).
    llm_choice: fixed sentences the model chose, rendered by Python with names from tools.
    Any other source (a missing one, or the old "llm") is not displayed: only these two sources
    are known to be written by Python, so a text of unknown origin is never shown.
    """
    if not text_obj or not text_obj.get("text"):
        return
    source = text_obj.get("source")
    if source == "llm_choice":
        st.markdown(f"**{label}** (fixed sentences chosen by the language model, names from tools): "
                    f"{esc(text_obj['text'])}")
    elif source == "template":
        kind = "names from tools" if names_only else "values from tools"
        st.markdown(f"**{label}** (fixed sentence, {kind}): {esc(text_obj['text'])}")
        if not text_obj.get("guard", {}).get("ok", True):
            st.caption("The model's choice was not valid, so the default fixed sentences are shown.")
    else:
        st.caption(f"{label}: a text with an unknown source is not shown.")


# ====================================================================== charts (drawn from tool results)
def dendrogram_figure(d: dict) -> Figure:
    link = np.array(val(d["linkage"]), dtype=float)
    fig = Figure(figsize=(8, 3.6))
    ax = fig.subplots()
    dendrogram(link, labels=list(d["tickers_used"]), ax=ax, color_threshold=0, above_threshold_color="#1f4e79")
    ax.set_ylabel("merge distance sqrt(0.5(1-rho))")
    ax.set_title(f"Single-linkage clustering, 252-day window ending {d['date']}")
    fig.tight_layout()
    return fig


def render_weights(w: dict, conc: dict | None) -> None:
    if w.get("status") != "ok":
        st.error(f"Weights could not be built: {w.get('message')}")
        return
    st.markdown(f"**{w['label'].capitalize()}** on {w['date']} (252-day window, single linkage, "
                "frozen method). These are not backtest results.")
    if w.get("date_snapped"):
        st.info(w["date_note"])
    if w["tickers_excluded"]:
        st.warning("Left out (fewer than 252 days of history or missing data in the window): "
                   + "; ".join(f"{e['ticker']}: {e['reason']}" for e in w["tickers_excluded"]))
    weights = val(w["weights"])
    ser = pd.Series(weights, name="current weight").sort_values(ascending=False)
    c1, c2 = st.columns([1, 2])
    c1.dataframe(ser.to_frame().style.format("{:.2%}"), use_container_width=True)
    c2.bar_chart(ser)
    if conc and conc.get("status") == "ok":
        st.markdown(f"Largest weight: **{conc['max_weight_ticker']} {pct(val(conc['max_weight']))}**; "
                    f"effective number of assets: **{val(conc['effective_n']):.2f}** "
                    f"(from the concentration tool).")


def crisis_title(name: str, block: dict) -> str:
    """Crisis name plus its dates, read from the stress_test output (fallback: app.tools.CRISES)."""
    w = block.get("window") or {}
    start, end = w.get("start"), w.get("end")
    if not (start and end) and name in CRISES:
        start, end = CRISES[name]
    label = CRISIS_LABELS.get(name, name)
    return f"{label} ({start}..{end})" if start and end else label


def render_stress(version: dict) -> None:
    s = version["tools"].get("stress")
    if not s or s.get("status") != "ok":
        st.info("No stress replay for this portfolio.")
        return
    st.markdown(f"**Stress ({s['label']})**")
    st.caption("This replay uses weights chosen on the selected date, so it is not an out-of-sample "
               "result. Transaction costs are not applied. It is not a backtest.")
    dds = version["tools"].get("max_drawdown", {})
    for name, c in s["crises"].items():
        title = crisis_title(name, c)
        if c["status"] == "ok":
            m1, m2 = st.columns(2)
            m1.metric(f"{title}: cumulative return", pct(val(c["cumulative_return"])))
            if name in dds and dds[name].get("status") == "ok":
                m2.metric("Maximum drawdown", pct(val(dds[name]["max_drawdown"])))
            path = pd.Series(val(c["wealth_path"]))
            path.index = pd.to_datetime(path.index)
            st.line_chart(path.rename("value, start = 1"), height=180)
        else:
            st.warning(f"{title}: {c['status']}. {c.get('reason', '')}")
        if c.get("tickers_no_data") or c.get("tickers_partial_data"):
            st.caption(f"Tickers with no data in this window: {c.get('tickers_no_data') or 'none'}; "
                       f"partial data: {c.get('tickers_partial_data') or 'none'}.")
    for n in version.get("notes", []):
        st.caption(esc(n))


def render_verdict(version: dict) -> None:
    v = version.get("verdict")
    if not v:
        return
    lim_w, lim_d = val(v["max_weight_limit"]), val(v["drawdown_limit"])
    st.markdown(f"**Risk check** (rules: no weight above {lim_w:.0%}; no crisis drawdown worse than "
                f"your limit of {lim_d:.0%}): " + ("**passed**" if v["passed"] else "**vetoed**"))
    for r in v["reasons"]:
        st.error(esc(r["text"]), icon="⛔")
    for n in v["notes"]:
        st.caption(esc(n))


def render_version(m: str, p: dict, v: dict) -> None:
    """One portfolio version: weights, stress, clustering, risk check, prose. Numbers from tools."""
    with st.container(border=True):
        dropped = v.get("dropped") or []
        st.markdown(f"#### {METHOD_NAMES[m]}, version {v['version']}"
                    + (f" (after you agreed to drop {', '.join(dropped)})" if dropped else ""))
        st.caption("Chosen ETFs: " + ", ".join(v["tickers_requested"]))
        tools = v["tools"]
        render_weights(tools["weights"], tools.get("concentration"))
        if tools["weights"].get("status") == "ok":
            render_stress(v)
            d = tools.get("dendrogram")
            if d and d.get("status") == "ok":
                with st.expander("Clustering (dendrogram)"):
                    st.pyplot(dendrogram_figure(d), clear_figure=False)
                    st.caption("Leaf order used by HRP: " + ", ".join(val(d["leaf_order"])))
            render_verdict(v)
            texts = v.get("texts", {})
            prose(texts.get("stress"), "Stress")
            prose(texts.get("explainer"), "Explanation", names_only=True)
            prose(texts.get("risk"), "Risk")


# ====================================================================== session handling
def llm_has_key() -> bool:
    return bool(G.get_api_key())


def do_build(request: str, tickers: list[str], date: dt.date, limit: float) -> None:
    session = G.PortfolioSession()
    st.session_state["session"] = session
    st.session_state["answers"] = []
    st.session_state["flash"] = None
    try:
        st.session_state["view"] = session.start(request, tickers, date.isoformat(), limit)
    except ValueError as e:
        st.session_state["view"] = None
        st.session_state["flash"] = str(e)


def do_decide(method: str, choice: str) -> None:
    session = st.session_state.get("session")
    try:
        st.session_state["view"] = session.resume(method, choice)
        st.session_state["flash"] = None
    except ValueError as e:
        st.session_state["flash"] = str(e)


def do_ask() -> None:
    session = st.session_state.get("session")
    question = st.session_state.get("followup", "").strip()
    if not session or not question:
        return
    try:
        view = session.ask(question)
    except ValueError as e:
        st.session_state["flash"] = str(e)
        return
    if view.get("intent") in ("explain", "stress", "off_topic", "backtest", "invalid_input"):
        st.session_state["answers"].append({"question": question, "reply": view.get("reply"),
                                              "intent": view.get("intent")})
    else:  # the supervisor turned it into a new build
        st.session_state["view"] = view
        st.session_state["answers"] = []


def decision_buttons(kind: str, method: str, version: int, choices: tuple[str, str]) -> None:
    c1, c2, _ = st.columns([1, 1, 4])
    for col, choice in zip((c1, c2), choices):
        col.button(choice.capitalize(), key=f"{kind}_{method}_{choice}_{version}",
                   on_click=do_decide, args=(method, choice), type="primary" if choice == choices[0] else "secondary")


def render_events(view: dict) -> None:
    portfolios = view.get("portfolios") or {}
    pending = {d["method"]: d for d in view.get("pending", [])}
    for e in view.get("events", []):
        kind, m = e["type"], e.get("method")
        p = portfolios.get(m) if m else None
        if kind == "error":
            st.error(f"{METHOD_NAMES.get(m, m)}: {esc(e['message'])}")
        elif kind == "risk_pass":
            st.success(f"{METHOD_NAMES[m]} passed the Risk agent (version {e['version']}).")
            render_version(m, p, p["versions"][e["version"]])
            d = pending.get(m)
            if d and d["kind"] == "approval" and e["version"] == len(p["versions"]) - 1:
                st.markdown(f"Your decision on {METHOD_NAMES[m]}:")
                decision_buttons("approval", m, e["version"], ("approve", "reject"))
        elif kind == "veto":  # the rejected portfolio and the reason come before any proposal
            st.error(f"{METHOD_NAMES[m]} was vetoed by the Risk agent (veto {e['veto_number']}, "
                     f"version {e['version']}): " + esc("; ".join(e["reasons"])), icon="⛔")
            render_version(m, p, p["versions"][e["version"]])
        elif kind == "final_rejection":
            st.error(f"{METHOD_NAMES[m]} is rejected: {esc(e['reason'])}")
        elif kind == "proposal":
            st.markdown(f"**Proposal for {METHOD_NAMES[m]}:** drop **{e['drop']}** and rebuild with the same "
                        f"frozen method on: {', '.join(e['reduced_tickers'])}.")
            prop = (p or {}).get("proposal")
            if prop and prop.get("text"):
                prose(prop["text"], "Allocation agent")
            d = pending.get(m)
            if d and d["kind"] == "proposal" and e["version"] == len(p["versions"]) - 1:
                st.caption("Nothing is rebuilt unless you agree.")
                decision_buttons("proposal", m, e["version"], ("agree", "decline"))
        elif kind == "decision":
            what = "proposal" if e["kind"] == "proposal" else "approval"
            st.caption(f"You answered **{e['choice']}** to the {what} for {METHOD_NAMES[m]}.")
        elif kind == "invalid_choice":
            st.warning("A choice was not valid and was ignored.")
        # route, built, stress, explanation are shown inside the version panels


def render_final_statuses(view: dict) -> None:
    portfolios = view.get("portfolios") or {}
    if not portfolios:
        return
    st.subheader("Status of each portfolio")
    rows = []
    for m, p in portfolios.items():
        reason = (p.get("rejection") or {}).get("reason", "") if p["status"] == "rejected" else ""
        rows.append({"Portfolio": METHOD_NAMES[m], "Status": STATUS_TEXT.get(p["status"], p["status"]),
                     "Dropped ETFs": ", ".join(p["dropped"]) or "none", "Reason": reason})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if view.get("done"):
        st.success("All decisions are made. You can change the inputs and press Build again.")


# ====================================================================== tab 1
def tab_builder() -> None:
    st.header("Portfolio Builder")
    st.write("Pick ETFs and a date. The app builds four portfolios (HRP, NCO, minimum variance, 1/N) with the "
             "frozen, audited methods, replays them through two past crises, explains them and has a risk "
             "critic check them. You decide. This is an educational tool, not investment advice.")
    view = st.session_state.get("view")
    llm_ok = view.get("llm_available") if view else llm_has_key()
    if not llm_ok:
        st.warning("The language model is unavailable (no ANTHROPIC_API_KEY found). Weights, stress "
                   "replays, charts and risk checks still work. Without an API key the Explainer shows its "
                   "default fixed sentences; all numbers come from the tools either way.",
                   icon="⚠️")

    with st.form("inputs"):
        tickers = st.multiselect("ETFs", TICKERS, default=TICKERS)
        c1, c2 = st.columns(2)
        date = c1.date_input("Date (weights use returns up to and including this day)", value=MAX_DATE,
                             min_value=MIN_DATE, max_value=MAX_DATE)
        limit_pct = c2.slider("Your crisis drawdown limit", min_value=-60, max_value=-10, value=-35, step=1,
                              format="%d%%", help="A portfolio whose replayed maximum drawdown in a crisis "
                              "is worse than this limit is vetoed.")
        request = st.text_input("Optional note (only routes the request; leave empty to build)", value="",
                                help="This text is only used to decide how to handle your request; for example, an off-topic request is politely refused. It never changes the ETFs or the date, and it does not answer questions about the portfolios.")
        st.caption("The ETFs and the date always come from the controls above. Questions about the portfolios are answered in the \"Follow-up question\" box, which appears below after you build, once no choice is waiting for you.")
        submitted = st.form_submit_button("Build", type="primary")
    if submitted:
        if len(tickers) < 2:
            st.error("Choose at least 2 ETFs.")
        else:
            with st.spinner("Building portfolios with the frozen methods..."):
                do_build(request, tickers, date, abs(limit_pct) / 100)
            view = st.session_state.get("view")
            st.rerun()

    flash = st.session_state.get("flash")
    if flash:
        st.error(esc(flash))
    if not view:
        st.info("Press Build to start.")
        return

    reply = view.get("reply")
    if reply and view.get("intent") in ("off_topic", "backtest", "invalid_input"):
        st.info(esc(reply["text"]))
        if view.get("intent") == "backtest":
            st.caption("Open the Backtest results tab.")
    if view.get("portfolios"):
        render_events(view)
        render_final_statuses(view)

    for a in st.session_state.get("answers", []):
        st.markdown(f"**You asked:** {esc(a['question'])}")
        r = a["reply"]
        if r:
            prose(r, "Answer", names_only=a.get("intent") == "explain")

    if view.get("portfolios") and not view.get("pending"):
        st.text_input("Follow-up question about these portfolios", key="followup")
        st.button("Ask", on_click=do_ask)


# ====================================================================== tab 2
@st.cache_data(show_spinner=False)
def load_report(name: str) -> pd.DataFrame | None:
    path = REPORT / name
    return pd.read_csv(path) if path.exists() else None


def need(df: pd.DataFrame | None, name: str, why: str) -> bool:
    if df is None:
        st.error(f"Missing file report/{name}. It is needed for {why}.")
        return False
    return True


def show(df: pd.DataFrame, fmt: dict[str, str], rename: dict[str, str]) -> None:
    cols = [c for c in rename if c in df.columns]
    out = df[cols].rename(columns=rename)
    fm = {rename[c]: f for c, f in fmt.items() if c in cols}
    st.dataframe(out.style.format(fm, na_rep=""), hide_index=True, use_container_width=True)


def _join(items) -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def span_text(summary: pd.DataFrame) -> str:
    """Out-of-sample dates per window, read from results_summary.csv (window, oos_start, oos_end)."""
    parts = []
    spans = summary.groupby(["oos_start", "oos_end"])["window"].apply(lambda s: sorted(set(s)))
    for (start, end), wins in sorted(spans.items(), key=lambda kv: kv[0]):
        label = "window" if len(wins) == 1 else "windows"
        parts.append(f"The {label} {_join(wins)} configurations cover {start}..{end}.")
    return " ".join(parts)


def role_windows(summary: pd.DataFrame, role: str) -> str:
    wins = sorted(set(summary.loc[summary["role"] == role, "window"]))
    return f"window{'s' if len(wins) != 1 else ''} {_join(wins)}" if wins else role


def shy_note(conc: pd.DataFrame | None, summary: pd.DataFrame | None) -> str:
    """Explain the 1/N SHY share from concentration.csv values (not typed in)."""
    other = ("For the other methods the share is the fraction of rebalances where SHY has the largest weight.")
    if conc is None or summary is None or "method" not in summary.columns:
        return other
    eq = conc.merge(summary[["config_id", "method"]], on="config_id")
    eq = eq[eq["method"] == "equal_weight"]
    if eq.empty:
        return other
    never = bool((eq["share_rebalances_shy_largest"] == 0).all())
    tied = bool(np.isclose(eq["avg_max_weight"], eq["avg_shy_weight"]).all())
    if never and tied:
        return ("For 1/N, SHY ties for the largest weight at every rebalance (its average weight equals the "
                "average largest weight in the table below), so SHY is never strictly the largest, which is why "
                f"its share shows 0. {other}")
    vals = "; ".join(
        f"{r.config_id}: share_rebalances_shy_largest = {r.share_rebalances_shy_largest}, "
        f"avg_shy_weight = {r.avg_shy_weight}, avg_max_weight = {r.avg_max_weight}"
        for r in eq.itertuples())
    return f"For 1/N, the values in concentration.csv are: {vals}. {other}"


def tab_backtest() -> None:
    st.header("Backtest results")
    st.caption("Audited files in report/ only. Nothing is recomputed here. Every table is net of 5 bp per "
               "side transaction costs.")
    st.info(HEADLINE_NOTE)
    summary = load_report("results_summary.csv")
    sharpe = load_report("sharpe_dsr.csv")
    sub = load_report("subperiods.csv")
    conc = load_report("concentration.csv")
    risk = load_report("risk_tests.csv")
    trials = load_report("trials_log.csv")

    if need(trials, "trials_log.csv", "the number of trials"):
        ok = trials[trials["status"] == "ok"]
        gone = trials[trials["status"] == "abandoned"]
        st.markdown(f"**Trials:** {len(ok)} backtested configurations are logged (this is the trial count used "
                    f"for the Deflated Sharpe Ratio). {len(gone)} abandoned design note"
                    f"{'s' if len(gone) != 1 else ''} (never backtested) "
                    f"{'are' if len(gone) != 1 else 'is'} listed separately and not counted.")
        if len(gone):
            with st.expander("Abandoned design note"):
                show(gone, {}, {"trial_id": "trial", "config_id": "design", "status": "status", "notes": "note"})

    st.subheader("Results and Sharpe ratios")
    if summary is not None:
        st.caption(COST_NOTE + " " + span_text(summary))
    else:
        st.caption(COST_NOTE)
    st.markdown("The headline is the **Sharpe ratio over T-bills** (excess Sharpe). The Sharpe ratio with rf = 0 "
                "is shown for comparison only. The Deflated Sharpe Ratio (DSR) accounts for the number of "
                "trials above.")
    if need(summary, "results_summary.csv", "the results table") and need(sharpe, "sharpe_dsr.csv", "the Sharpe ratios and DSR"):
        merged = summary.merge(sharpe[["config_id", "sharpe_net_excess", "dsr", "n_trials"]], on="config_id", how="left")
        fmt = {"ann_return_net": "{:.2%}", "ann_vol_net": "{:.2%}", "max_drawdown_net": "{:.2%}",
               "cvar95_daily_net": "{:.2%}", "avg_monthly_turnover": "{:.2%}",
               "sharpe_net_excess": "{:.3f}", "sharpe_net_rf0": "{:.3f}", "dsr": "{:.3f}"}
        names = {"config_id": "configuration", "method": "method", "denoise": "denoise", "window": "window",
                 "oos_start": "oos start", "oos_end": "oos end",
                 "sharpe_net_excess": "Sharpe over T-bills (headline)",
                 "sharpe_net_rf0": "Sharpe, rf = 0 (comparison only)", "dsr": "DSR",
                 "ann_return_net": "annual return (net)", "ann_vol_net": "annual volatility (net)",
                 "max_drawdown_net": "max drawdown (net)", "cvar95_daily_net": "daily CVaR 95% (net)",
                 "avg_monthly_turnover": "avg monthly turnover"}
        st.markdown(f"**Primary configurations** ({role_windows(summary, 'primary')}, net of 5 bp per side)")
        show(merged[merged["role"] == "primary"], fmt, names)
        st.markdown(f"**Sensitivity configurations: robustness only** ({role_windows(summary, 'sensitivity')}, net of 5 bp per side)")
        show(merged[merged["role"] == "sensitivity"], fmt, names)

    st.subheader("Crisis sub-periods")
    st.caption(COST_NOTE + " Returns of the walk-forward portfolios inside each crisis window.")
    if need(sub, "subperiods.csv", "the sub-period table"):
        show(sub, {"cum_return_net": "{:.2%}", "ann_vol_net": "{:.2%}", "max_drawdown_net": "{:.2%}",
                   "worst_day_net": "{:.2%}"},
             {"config_id": "configuration", "period": "period", "first_day": "first day", "last_day": "last day",
              "n_days": "days", "cum_return_net": "cumulative return (net)", "ann_vol_net": "annual volatility (net)",
              "max_drawdown_net": "max drawdown (net)", "worst_day_net": "worst day (net)"})

    st.subheader("Concentration")
    st.caption(COST_NOTE + " Weights at each month-end rebalance of the backtest.")
    st.markdown(shy_note(conc, summary))
    if need(conc, "concentration.csv", "the concentration table"):
        show(conc, {"avg_max_weight": "{:.2%}", "peak_max_weight": "{:.2%}", "avg_effective_n": "{:.2f}",
                    "min_effective_n": "{:.2f}", "avg_shy_weight": "{:.2%}", "min_shy_weight": "{:.2%}",
                    "max_shy_weight": "{:.2%}", "share_rebalances_shy_largest": "{:.2%}"},
             {"config_id": "configuration", "n_rebalances": "rebalances", "avg_max_weight": "avg largest weight",
              "peak_max_weight": "peak largest weight", "avg_effective_n": "avg effective N",
              "min_effective_n": "min effective N", "avg_shy_weight": "avg SHY weight",
              "min_shy_weight": "min SHY weight", "max_shy_weight": "max SHY weight",
              "share_rebalances_shy_largest": "share of rebalances with SHY largest"})

    st.subheader("Risk tests")
    st.caption(COST_NOTE + " Difference in annualised volatility, A minus B, with the confidence interval "
               "stored in the file.")
    if need(risk, "risk_tests.csv", "the risk comparison"):
        show(risk, {"vol_diff": "{:.4f}", "ci_low": "{:.4f}", "ci_high": "{:.4f}"},
             {"comparison": "comparison", "config_id_a": "A", "config_id_b": "B", "vol_diff": "volatility difference",
              "ci_low": "CI low", "ci_high": "CI high", "n_days": "days"})


# ====================================================================== main
st.title("Portfolio Builder")
tab1, tab2 = st.tabs(["Portfolio Builder", "Backtest results"])
with tab1:
    tab_builder()
with tab2:
    tab_backtest()
