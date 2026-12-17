"""Fixed Python sentence templates (spec: app/agents.md, "Rules for every agent").

The Stress agent's text, the Risk agent's verdict text, the Allocation agent's drop-ticker
proposal and the answer to a stress question are written here by Python, filled with values
copied from tool results (or from the Risk agent's Python rules and the user's input). No language
model writes them. The Explainer's sentences live in app/agents/catalogue.py; cluster_names
(below) builds its digit-free, member-named cluster names from dendrogram_data.
"""
from __future__ import annotations

from app import tools as T

METHOD_LABELS = {"hrp": "HRP", "nco": "NCO", "min_var": "minimum-variance",
                 "equal_weight": "1/N (equal weight)"}
# Words only, for the Explainer (no acronyms, no digits).
METHOD_WORDS = {"hrp": "hierarchical risk parity", "nco": "nested clustered optimisation",
                "min_var": "minimum variance", "equal_weight": "equal weight"}
CRISIS_LABELS = {"gfc_2008": "2008 crisis", "covid_2020": "2020 crisis"}
STRESS_OOS_NOTE = ("The stress replay uses weights chosen on the selected date, so it is not an "
                   "out-of-sample result.")
EN_DASH = "\u2013"


def _v(block):
    return block.get("value") if isinstance(block, dict) else block


def text_record(text: str, note: str = "") -> dict:
    """A template text: written by Python, no language model."""
    return {"text": text, "source": "template", "llm": False,
            "guard": {"ok": True, "reasons": []}, "note": note}


# ---------------------------------------------------------------- Stress agent
def stress_text(version: dict, method: str) -> str:
    """Illustrative replay summary for one portfolio version, from stress_test / max_drawdown."""
    s = version["tools"].get("stress") or {}
    label = METHOD_LABELS.get(method, method)
    if s.get("status") != "ok":
        return (f"Stress agent: no illustrative replay is available for the {label} current weights "
                f"({s.get('message', 'the stress tool returned no result')}).")
    dds = version["tools"].get("max_drawdown", {})
    parts = [f"Stress agent, illustrative replay (not a backtest) of the {label} current weights "
             f"chosen on {s['date']}, held without rebalancing and without transaction costs."]
    for name, c in s["crises"].items():
        w = c.get("window") or {}
        title = f"{CRISIS_LABELS.get(name, name)} ({w.get('start')} to {w.get('end')})"
        if c["status"] == "ok":
            cr = _v(c["cumulative_return"])
            dd = dds.get(name, {}).get("max_drawdown")
            dd_txt = f", maximum drawdown {_v(dd):.2%}" if dd is not None else ""
            parts.append(f"{title}: cumulative return {cr:.2%}{dd_txt}.")
        elif c["status"] == "skipped":
            parts.append(f"{title}: skipped, because the crisis lies after the chosen date "
                         f"({c.get('reason', '')}).")
        else:
            parts.append(f"{title}: not replayed ({c.get('reason', '')}).")
        if "tickers_no_data" in c:
            no = c.get("tickers_no_data") or []
            parts.append(f"Tickers with no data in this window: {', '.join(no) if no else 'none'}.")
    parts.append(STRESS_OOS_NOTE)
    return " ".join(parts)


# ---------------------------------------------------------------- Risk agent
def risk_text(version: dict, p: dict, max_weight: float, max_reworks: int) -> str:
    """The Risk agent's verdict for one portfolio version, from risk_check (Python rules)."""
    v = version["verdict"]
    label = METHOD_LABELS.get(p["method"], p["method"])
    conc = version["tools"].get("concentration") or {}
    lim_d = _v(v["drawdown_limit"])
    notes = (" Not checked: " + "; ".join(v["notes"]) + ".") if v["notes"] else ""
    if v["passed"]:
        top = (f"the largest weight ({conc['max_weight_ticker']}, {_v(conc['max_weight']):.2%}) is not "
               f"above the {max_weight:.0%} limit" if conc.get("status") == "ok"
               else f"no weight is above the {max_weight:.0%} limit")
        return (f"Risk agent: the {label} current weights pass both checks: {top}, and no replayed "
                f"crisis drawdown is worse than your limit of {lim_d:.2%}.{notes} They now wait for "
                "your Approve or Reject.")
    reasons = "; ".join(r["text"] for r in v["reasons"])
    text = (f"Risk agent: the {label} current weights are vetoed (veto {p['vetoes']}). "
            f"Reason: {reasons}.{notes}")
    if p["status"] == "rejected":
        text += f" The portfolio is marked rejected: {(p.get('rejection') or {}).get('reason', '')}."
    else:
        text += (f" The Allocation agent's proposal follows; a portfolio is sent back at most "
                 f"{max_reworks} times.")
    return text


# ---------------------------------------------------------------- Allocation agent proposal
def proposal_text(p: dict, version: dict, max_weight: float, max_reworks: int) -> str:
    """The drop-ticker proposal after a veto, from risk_check and the proposal record."""
    label = METHOD_LABELS.get(p["method"], p["method"])
    prop = p["proposal"]
    drop = prop["drop"]
    reasons = version["verdict"]["reasons"]
    if any(r["rule"] == "max_weight" and r.get("ticker") == drop for r in reasons):
        why = f"whose weight is above the {max_weight:.0%} limit"
    else:
        why = "the ticker with the largest weight in a portfolio whose crisis drawdown is worse than your limit"
    return (f"Allocation agent proposal: the {label} current weights were vetoed "
            f"({'; '.join(r['text'] for r in reasons)}). Drop {drop}, {why}, and rebuild with the "
            f"same frozen method ({T.WINDOW}-day window, single linkage, no tuning) on the reduced "
            f"list: {', '.join(prop['reduced_tickers'])}. Nothing is rebuilt unless you agree; the "
            "other portfolios are unchanged. If you decline, this portfolio stays rejected. This "
            f"would be rework {p['vetoes']} of at most {max_reworks}.")


# ---------------------------------------------------------------- Explainer: names only
def cluster_names(dendro: dict) -> dict:
    """Digit-free cluster names from dendrogram_data. Returns {"tickers", "leaf_order", "clusters"}
    where clusters lists the merges from the tightest to the loosest as
    {"name": "the XLK–SPY cluster", "members": [...], "joins": [name or ticker, name or ticker]}.
    The tool's numbered ids (cluster_N) are used only as internal keys and never returned."""
    if not dendro or dendro.get("status") != "ok":
        return {"tickers": [], "leaf_order": [], "clusters": []}
    tickers = list(dendro["tickers_used"])
    order = list(_v(dendro["leaf_order"]))
    pos = {t: i for i, t in enumerate(order)}
    members: dict[str, list[str]] = {t: [t] for t in tickers}
    named: dict[str, str] = {t: t for t in tickers}
    clusters = []
    for m in _v(dendro["merges"]):
        mem = sorted(members[m["left"]] + members[m["right"]], key=lambda t: pos.get(t, 0))
        members[m["cluster"]] = mem
        named[m["cluster"]] = f"the {EN_DASH.join(mem)} cluster"
        clusters.append({"name": named[m["cluster"]], "members": mem,
                         "joins": [named[m["left"]], named[m["right"]]]})
    return {"tickers": tickers, "leaf_order": order, "clusters": clusters}


def stress_answer_text(portfolios: dict, current) -> str:
    """Answer to a stress question about existing weights: the stress template per portfolio."""
    out = []
    for m in ("hrp", "nco", "min_var", "equal_weight"):
        p = (portfolios or {}).get(m)
        if p and p["versions"] and p["status"] != "error" and "stress" in current(p)["tools"]:
            out.append(stress_text(current(p), m))
    return "\n\n".join(out) if out else "No portfolio has a stress replay yet; press Build first."

