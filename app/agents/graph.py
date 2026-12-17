"""Portfolio Builder multi-agent graph (spec: app/agents.md, "Veto and rework flow").

Design (rule 5 by construction):
- Python calls every tool and stores its result unchanged in the state, per portfolio and per
  version (`portfolios[m]["versions"][k]["tools"]`). The app renders numbers only from there.
- Python makes every decision: the 40% and drawdown rules, the round counter, the "fewer than
  2 eligible ETFs" stop, the crisis-after-date skip (done by the stress_test tool), and which
  ticker to drop. Human choices come only from interrupt/resume values (button presses).
- The language model is used in two places only (app/agents.md): the Supervisor (routing into a
  fixed label set, parsed by Python, never shown) and the Explainer, which writes no shown text:
  from digit-free facts (names and orderings only) it returns a JSON choice of sentence ids from
  the fixed catalogue (app/agents/catalogue.py) and slot names. Python validates each item (known
  id, exact allowed ticker or member-named cluster, slot count, no repeats, at most MAX_ITEMS),
  checks each stated fact against the tool results, and renders every shown word. If no valid
  item remains, Python's default sentences (from dendrogram_data) are shown. The model's raw
  output is never stored. The rendered text is also checked by app/agents/guard.py (defence in
  depth; catalogue output always passes, tested).
- The Stress, Risk and proposal texts and the stress answer are Python templates
  (app/agents/templates.py) filled with tool values. Each text records its source:
  "template" (fixed Python text) or "llm_choice" (Explainer sentences chosen by the model,
  written by Python).
- Without an API key the graph runs the same steps; the Explainer shows its default sentences.

Entry points: `build_graph(llm=None)` (LangGraph StateGraph with interrupts) and
`PortfolioSession` (start / ask / resume / view) for the Streamlit app.
"""
from __future__ import annotations

import copy
import json
import os
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app import tools as T
from app.agents import prompts as P
from app.agents import catalogue as CAT
from app.agents.guard import explainer_guard
from app.agents.templates import (METHOD_WORDS, cluster_names, proposal_text, risk_text,
                                  stress_answer_text, stress_text, text_record)

ROOT = Path(__file__).resolve().parents[2]

MODEL_ID = "claude-sonnet-5-5"
TEMPERATURE = 0

METHODS = ("hrp", "nco", "min_var", "equal_weight")
MAX_WEIGHT = 0.40          # Risk agent: no weight above 40% (agents.md)
MAX_REWORKS = 2            # sent back to Allocation at most 2 times (agents.md step 6)
MAX_REVIEWS = MAX_REWORKS + 1  # so at most 3 Risk reviews; the 3rd veto marks it rejected
MIN_ELIGIBLE = 2           # fewer than 2 eligible ETFs after a drop -> rejected
INTENTS = ("build", "explain", "stress", "backtest", "off_topic")
PROPOSAL_CHOICES = ("agree", "decline")
APPROVAL_CHOICES = ("approve", "reject")
RULES_SOURCE = "app/agents/graph.py (rule from app/agents.md)"


# ====================================================================== model and key
def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except Exception:  # noqa: BLE001 - dotenv is optional at runtime
        pass


def _secret_from_streamlit() -> str | None:
    try:
        import streamlit as st
        value = st.secrets.get("ANTHROPIC_API_KEY")
        return str(value) if value else None
    except Exception:  # noqa: BLE001 - no secrets file outside Streamlit Cloud
        return None


def get_api_key() -> str | None:
    """ANTHROPIC_API_KEY from the environment (.env loaded locally) or st.secrets. Never logged."""
    _load_dotenv()
    return os.environ.get("ANTHROPIC_API_KEY") or _secret_from_streamlit()


def make_llm():
    """ChatAnthropic with MODEL_ID and temperature 0, or None when no key is available."""
    key = get_api_key()
    if not key:
        return None
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=MODEL_ID, temperature=TEMPERATURE, api_key=key)


# ====================================================================== Explainer: model chooses, Python writes
# Rule 5 by construction (gate C round 5 design): the model writes no shown text. It returns a
# choice of fixed sentence ids and allowed names; Python validates it, checks the facts and renders
# every word (app/agents/catalogue.py). Every text in the state carries its source.
def _content(msg) -> str:
    c = getattr(msg, "content", msg)
    if isinstance(c, list):
        c = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
    return str(c).strip()


def _messages(system: str, facts: dict, question: str | None = None) -> list:
    # ensure_ascii=False: an escaped en dash (\u2013) would put digits into the prompt
    body = "FACTS (from Python tools):\n" + json.dumps(facts, indent=1, ensure_ascii=False)
    if question:
        body += "\n\nQUESTION:\n" + question
    return [SystemMessage(content=system), HumanMessage(content=body)]


def has_digit(obj: Any) -> bool:
    """True if any digit (any script) or a numbered cluster id appears anywhere in obj (keys too)."""
    s = json.dumps(obj, ensure_ascii=False)
    return bool(re.search(r"cluster_", s)) or any(
        c.isdigit() or c.isnumeric() or unicodedata.numeric(c, None) is not None for c in s)


def rendered_check(text: str, ctxs: dict[str, dict]) -> dict:
    """Defence in depth over Python-rendered Explainer text: the strict guard with the allowed
    tickers and clusters of `ctxs` ({method: context}). Catalogue output always passes (tested)."""
    allowed, clusters = set(), []
    for c in ctxs.values():
        allowed.update(c["tickers"])
        clusters += [list(m) for m in c["members"].values()]
    return explainer_guard(text, allowed, clusters)


SAFE_LAST_RESORT = CAT.CATALOGUE["table_figures"]["text"]


def default_text(ctxs: dict[str, dict], follow_up: bool) -> str:
    """Python's default Explainer sentences from dendrogram_data (one portfolio, or every built
    portfolio for a follow-up answer)."""
    items = []
    for ctx in ctxs.values():
        items += [it for it in CAT.default_items(ctx) if it[1] != "table_figures"]
    items.append((None, "table_figures", ()))
    text = CAT.render(items, follow_up)
    return text if rendered_check(text, ctxs)["ok"] else SAFE_LAST_RESORT


def _record(text: str, source: str, llm_used: bool, ok: bool, reasons: list, note: str) -> dict:
    return {"text": text, "source": source, "llm": llm_used,
            "guard": {"ok": ok, "reasons": sorted(set(reasons))}, "note": note}


def choice_record(raw: str, ctxs: dict[str, dict], method: str | None) -> dict:
    """Turn the model's output into a text record. Only Python text is returned; `raw` is not
    kept. guard.ok is True when the model's (valid) choice was rendered; reasons lists the fixed
    codes of ignored items."""
    follow_up = method is None
    items = CAT.parse_choice(raw)
    if items is None:
        reasons = [CAT.R_NOT_JSON]
        accepted = []
    else:
        accepted, reasons = CAT.validate_items(items, ctxs, method)
        if not items:
            reasons.append(CAT.R_EMPTY)
    if accepted:
        text = CAT.render(accepted, follow_up)
        g = rendered_check(text, ctxs)
        if g["ok"]:
            return _record(text, "llm_choice", True, True, reasons,
                           P.NOTE_CHOICE_PARTLY_IGNORED if reasons else "")
        reasons = reasons + ["rendered_check_failed"]  # cannot happen with the catalogue (tested)
    return _record(default_text(ctxs, follow_up), "template", True, False, reasons, P.NOTE_CHOICE_REJECTED)


def write_explanations(llm, jobs: list[tuple[str, dict, str | None, dict, str | None]]) -> list[dict]:
    """Run Explainer jobs (system prompt, digit-free facts, question, {method: context}, method or
    None for a follow-up). Never raises: a missing or failing LLM, facts that are not digit-free, or
    any error while checking the model's choice give the default sentences."""
    if not jobs:
        return []

    def safe_default(job) -> str:
        try:
            return default_text(job[3], job[4] is None)
        except Exception:  # noqa: BLE001
            return SAFE_LAST_RESORT

    def fallback(job, note):
        return text_record(safe_default(job), note)

    def choice_failed(job):
        # fixed reason code and note only: no exception text, type name or model text
        return _record(safe_default(job), "template", True, False, [CAT.R_CHOICE_ERROR],
                       P.NOTE_CHOICE_REJECTED)

    try:
        if llm is None:
            return [fallback(j, P.NOTE_NO_LLM) for j in jobs]
        out: list[dict | None] = [None] * len(jobs)
        run = []
        for i, job in enumerate(jobs):
            if has_digit(job[1]):  # defensive: never send a number to the Explainer
                out[i] = fallback(job, P.NOTE_FACTS_NOT_DIGIT_FREE)
            else:
                run.append(i)
        inputs = [_messages(jobs[i][0], jobs[i][1], jobs[i][2]) for i in run]
        try:
            if hasattr(llm, "batch"):
                outs = llm.batch(inputs, return_exceptions=True) if inputs else []
            else:
                outs = [llm.invoke(m) for m in inputs]
        except Exception as e:  # noqa: BLE001
            outs = [e] * len(inputs)
        for i, res in zip(run, outs):
            if isinstance(res, Exception):
                out[i] = fallback(jobs[i], f"language model unavailable ({type(res).__name__})")
            else:
                try:
                    out[i] = choice_record(_content(res), jobs[i][3], jobs[i][4])
                except Exception:  # noqa: BLE001  (includes RecursionError)
                    out[i] = choice_failed(jobs[i])
        return [r if r is not None else choice_failed(j) for r, j in zip(out, jobs)]
    except Exception:  # noqa: BLE001
        return [choice_failed(j) for j in jobs]


# ====================================================================== facts
def _v(block):
    return block.get("value") if isinstance(block, dict) else block


def explainer_facts(version: dict, method: str | None = None) -> dict:
    """Digit-free facts for the Explainer: names and orderings only. No dates, weights,
    correlations, distances, sizes or numbered cluster ids (those stay in the tool results)."""
    w = version["tools"]["weights"]
    method = method or w.get("tool")
    out: dict = {"method": METHOD_WORDS.get(method, "this method")}
    if w.get("status") != "ok":
        return out
    weights = _v(w["weights"])
    out["chosen_tickers"] = list(w["tickers_used"])
    d = version["tools"].get("dendrogram") or {}
    names = cluster_names(d)
    if names["clusters"]:
        out["leaf_order"] = names["leaf_order"]
        out["clusters_from_tightest_to_loosest"] = names["clusters"]
    vals = list(weights.values())
    if vals and max(vals) - min(vals) <= 1e-12:
        out["all_weights_equal"] = True
    else:
        out["all_weights_equal"] = False
        ordered = sorted(weights, key=lambda t: (-weights[t], out["chosen_tickers"].index(t)))
        out["largest_weight_ticker"] = ordered[0]
        out["tickers_by_weight_largest_first"] = ordered
        out["tickers_without_weight"] = [t for t in ordered if weights[t] <= 1e-12]
    return out


def explainer_context(version: dict, method: str) -> dict:
    """Python-only context for the Explainer's fact checks (see app/agents/catalogue.py)."""
    return CAT.explainer_context(version, method)


def stress_facts(version: dict) -> dict:
    """Stress values copied from the tool results (used by tests and the stress template)."""
    s = version["tools"]["stress"]
    dds = version["tools"].get("max_drawdown", {})
    crises = {}
    for name, c in s["crises"].items():
        f = {"status": c["status"], "window": c["window"]}
        if c.get("reason"):
            f["reason"] = c["reason"]
        for k in ("tickers_no_data", "tickers_partial_data"):
            if k in c:
                f[k] = c[k]
        if c["status"] == "ok":
            f["cumulative_return"] = _v(c["cumulative_return"])
            f["max_drawdown"] = _v(dds[name]["max_drawdown"])
        crises[name] = f
    return {"label": s["label"], "chosen_date": s["date"], "held_tickers": s["held_tickers"],
            "crises": crises, "note": P.STRESS_OOS_NOTE}


# ====================================================================== deterministic risk rules
def risk_check(version: dict, drawdown_limit: float) -> dict:
    """The Risk agent's rules, in Python: veto if any weight > MAX_WEIGHT or any replayed crisis
    drawdown is worse than -drawdown_limit. Every number is copied from a tool result or is a
    limit (the 40% rule or the user's input), each in a {value, label, source} block."""
    conc = version["tools"]["concentration"]
    stress = version["tools"]["stress"]
    dds = version["tools"].get("max_drawdown", {})
    top_w, top_t = conc["max_weight"]["value"], conc["max_weight_ticker"]
    lim_w = {"value": MAX_WEIGHT, "label": "largest weight allowed", "source": RULES_SOURCE}
    lim_d = {"value": -abs(drawdown_limit), "label": "user's crisis drawdown limit",
             "source": "user input"}
    reasons, notes = [], []
    if top_w > MAX_WEIGHT:
        reasons.append({"rule": "max_weight", "ticker": top_t, "value": conc["max_weight"],
                        "limit": lim_w,
                        "text": f"{top_t} has a weight of {top_w:.2%}, above the {MAX_WEIGHT:.0%} limit"})
    for name, c in stress["crises"].items():
        if c["status"] == "ok":
            dd = dds[name]["max_drawdown"]
            if dd["value"] < -abs(drawdown_limit):
                reasons.append({"rule": "crisis_drawdown", "crisis": name, "value": dd, "limit": lim_d,
                                "text": (f"the {name} replay has a maximum drawdown of {dd['value']:.2%}, "
                                         f"worse than your limit of {-abs(drawdown_limit):.2%}")})
        elif c["status"] == "skipped":
            notes.append(f"{name}: not checked, the crisis lies after the chosen date")
        else:
            notes.append(f"{name}: not checked, held ticker(s) without data in the window")
    return {"passed": not reasons, "reasons": reasons, "notes": notes,
            "drop_candidate": top_t if reasons else None,
            "max_weight_limit": lim_w, "drawdown_limit": lim_d}


# ====================================================================== state
class GraphState(TypedDict, total=False):
    request: str
    tickers: list[str]
    date: str
    drawdown_limit: float
    llm_available: bool
    intent: str
    reply: dict            # supervisor / answer text {"text", "source", "llm", "guard", "note"}
    portfolios: dict       # method -> portfolio record (see _new_portfolio)
    built_for: dict        # {"tickers", "date"} of the current portfolios
    queue: list            # methods being (re)built in this pass
    events: list           # ordered display log for the app
    done: bool


def _new_portfolio(method: str, tickers: list[str]) -> dict:
    return {"method": method, "status": "building", "vetoes": 0, "next_tickers": list(tickers),
            "dropped": [], "versions": [], "proposal": None, "rejection": None, "decisions": [],
            "error": None}


def _current(p: dict) -> dict:
    return p["versions"][len(p["versions"]) - 1]


def _call(version: dict, name: str, *args) -> dict:
    """Call a tool from app/tools.py and record the call. The result is stored as returned."""
    result = T.TOOLS[name](*args)
    version["tool_calls"].append(name)
    return result


def _valid_limit(x) -> bool:
    try:
        return 0 < abs(float(x)) <= 1
    except (TypeError, ValueError):
        return False


_KEYWORDS = (("backtest", ("backtest", "sharpe", "dsr", "deflated", "study", "out-of-sample",
                           "sub-period", "results tab")),
             ("stress", ("crisis", "stress", "crash", "covid", "2008", "2020", "drawdown", "replay")),
             ("explain", ("why", "explain", "cluster", "dendrogram")),
             ("build", ("build", "portfolio", "weight", "allocat", "construct", "hrp", "nco",
                        "min_var", "minimum variance", "equal weight", "etf")))


def keyword_intent(text: str) -> str:
    """Fallback router used only when the LLM is unavailable."""
    t = text.lower()
    for intent, words in _KEYWORDS:
        if any(w in t for w in words):
            return intent
    return "off_topic"


def parse_intent(text: str) -> str:
    t = text.strip().lower()
    for word in re.findall(r"[a-z_]+", t):
        if word in INTENTS:
            return word
    return "off_topic"


# ====================================================================== graph
def build_graph(llm=None, checkpointer=None):
    """Compile the StateGraph. llm=None: ChatAnthropic if a key is found, else no LLM.
    llm=False: no LLM (deterministic only). Any other object: used as the chat model (tests)."""
    if llm is None:
        llm = make_llm()
    elif llm is False:
        llm = None

    # -------------------------------------------------------------- Supervisor
    def supervisor(state: GraphState) -> dict:
        request = (state.get("request") or "").strip()
        portfolios = state.get("portfolios") or {}
        upd: dict = {"events": [], "reply": None, "queue": [], "done": False,
                     "llm_available": llm is not None}
        if not request:
            intent = "build"  # the app's Build button sends no text
        elif llm is not None:
            summary = {"portfolios_built": sorted(portfolios),
                       "built_for": state.get("built_for"),
                       "chosen_tickers": state.get("tickers"), "chosen_date": state.get("date")}
            try:
                out = llm.invoke(_messages(P.SUPERVISOR, {"session": summary}, request))
                intent = parse_intent(_content(out))
            except Exception:  # noqa: BLE001
                intent = keyword_intent(request)
        else:
            intent = keyword_intent(request)
        same = (state.get("built_for") == {"tickers": state.get("tickers"), "date": state.get("date")})
        if intent in ("explain", "stress") and not (portfolios and same):
            intent = "build"  # nothing to explain yet: build first
        events = [{"type": "route", "intent": intent, "request": request}]
        if intent == "off_topic":
            upd["reply"] = text_record(P.OFF_TOPIC_REPLY)
        elif intent == "backtest":
            upd["reply"] = text_record(P.BACKTEST_REPLY)
        elif intent == "build":
            problems = []
            if not state.get("tickers"):
                problems.append("choose at least 2 ETFs")
            if not state.get("date"):
                problems.append("choose a date")
            if not _valid_limit(state.get("drawdown_limit")):
                problems.append("set a crisis drawdown limit between 0 and 1 (e.g. 0.3 for -30%)")
            if problems:
                intent = "invalid_input"
                upd["reply"] = text_record("Cannot build: " + "; ".join(problems) + ".")
            else:
                upd["portfolios"] = {m: _new_portfolio(m, state["tickers"]) for m in METHODS}
                upd["built_for"] = {"tickers": state["tickers"], "date": state["date"]}
                upd["queue"] = list(METHODS)
        upd["intent"] = intent
        upd["events"] = events
        return upd

    def route_supervisor(state: GraphState) -> str:
        return {"build": "allocation", "explain": "explain_answer",
                "stress": "stress_answer"}.get(state["intent"], END)

    # -------------------------------------------------------------- Allocation agent (build)
    def allocation(state: GraphState) -> dict:
        portfolios = copy.deepcopy(state["portfolios"])
        events = list(state["events"])
        queue = []
        for m in state["queue"]:
            p = portfolios[m]
            version = {"version": len(p["versions"]), "tickers_requested": list(p["next_tickers"]),
                       "dropped": list(p["dropped"]), "tools": {}, "texts": {}, "verdict": None,
                       "tool_calls": [], "notes": []}
            version["tools"]["weights"] = _call(version, m, version["tickers_requested"], state["date"])
            p["versions"].append(version)
            if version["tools"]["weights"].get("status") != "ok":
                p["status"] = "error"
                p["error"] = version["tools"]["weights"].get("message")
                events.append({"type": "error", "method": m, "version": version["version"],
                               "message": p["error"]})
                continue
            p["status"] = "building"
            events.append({"type": "built", "method": m, "version": version["version"]})
            queue.append(m)
        return {"portfolios": portfolios, "events": events, "queue": queue}

    # -------------------------------------------------------------- Stress agent (template, no LLM)
    def stress(state: GraphState) -> dict:
        portfolios = copy.deepcopy(state["portfolios"])
        events = list(state["events"])
        for m in state["queue"]:
            v = _current(portfolios[m])
            s = _call(v, "stress_test", v["tools"]["weights"], state["date"])
            v["tools"]["stress"] = s
            v["tools"]["max_drawdown"] = {
                name: _call(v, "max_drawdown", c["daily_returns"])
                for name, c in s["crises"].items() if c["status"] == "ok"}
            v["notes"].append(P.STRESS_OOS_NOTE)
            v["notes"].extend(c["reason"] for c in s["crises"].values() if c["status"] == "skipped")
            v["texts"]["stress"] = text_record(stress_text(v, m))
            events.append({"type": "stress", "method": m, "version": v["version"]})
        return {"portfolios": portfolios, "events": events}

    # -------------------------------------------------------------- Explainer agent (model chooses, Python writes)
    def explainer(state: GraphState) -> dict:
        portfolios = copy.deepcopy(state["portfolios"])
        events = list(state["events"])
        jobs, order = [], []
        for m in state["queue"]:
            v = _current(portfolios[m])
            v["tools"]["dendrogram"] = _call(v, "dendrogram_data", v["tickers_requested"], state["date"])
            v["tools"]["concentration"] = _call(v, "concentration", v["tools"]["weights"])
            jobs.append((P.EXPLAINER, explainer_facts(v, m), None,
                         {m: explainer_context(v, m)}, m))
            order.append(m)
        for m, text in zip(order, write_explanations(llm, jobs)):
            v = _current(portfolios[m])
            v["texts"]["explainer"] = text
            events.append({"type": "explanation", "method": m, "version": v["version"]})
        return {"portfolios": portfolios, "events": events}

    # -------------------------------------------------------------- Risk agent (critic, template)
    def risk(state: GraphState) -> dict:
        portfolios = copy.deepcopy(state["portfolios"])
        events = list(state["events"])
        limit = abs(float(state["drawdown_limit"]))
        for m in state["queue"]:
            p = portfolios[m]
            v = _current(p)
            v["verdict"] = verdict = risk_check(v, limit)
            if verdict["passed"]:
                p["status"] = "awaiting_approval"
            else:
                p["vetoes"] += 1
                drop = verdict["drop_candidate"]
                reduced = [t for t in v["tickers_requested"] if t != drop]
                eligible_left = [t for t in v["tools"]["weights"]["tickers_used"] if t != drop]
                if p["vetoes"] > MAX_REWORKS:
                    p["status"] = "rejected"
                    p["rejection"] = {"by": "risk", "reason": (
                        f"vetoed {p['vetoes']} times; it was already sent back {MAX_REWORKS} times, the maximum: "
                        + "; ".join(r["text"] for r in verdict["reasons"]))}
                elif len(eligible_left) < MIN_ELIGIBLE:
                    p["status"] = "rejected"
                    p["rejection"] = {"by": "risk", "reason": (
                        "; ".join(r["text"] for r in verdict["reasons"])
                        + f"; dropping {drop} would leave fewer than {MIN_ELIGIBLE} eligible ETFs "
                        f"({eligible_left or 'none'}), so no rebuild is possible")}
                else:
                    p["status"] = "vetoed"
                    p["proposal"] = {"drop": drop, "reduced_tickers": reduced,
                                     "eligible_after_drop": eligible_left,
                                     "for_version": v["version"], "text": None}
            v["texts"]["risk"] = text_record(risk_text(v, p, MAX_WEIGHT, MAX_REWORKS))
            if verdict["passed"]:
                events.append({"type": "risk_pass", "method": m, "version": v["version"]})
            else:
                # step 2 of the flow: the rejected portfolio and the reason come first
                events.append({"type": "veto", "method": m, "version": v["version"],
                               "veto_number": p["vetoes"],
                               "reasons": [r["text"] for r in verdict["reasons"]]})
                if p["status"] == "rejected":
                    events.append({"type": "final_rejection", "method": m, "version": v["version"],
                                   "reason": p["rejection"]["reason"]})
        return {"portfolios": portfolios, "events": events, "queue": []}

    # -------------------------------------------------------------- Allocation agent (proposal, template)
    def proposal(state: GraphState) -> dict:
        portfolios = copy.deepcopy(state["portfolios"])
        events = list(state["events"])
        for m in METHODS:
            p = portfolios.get(m)
            if p and p["status"] == "vetoed" and p["proposal"]["text"] is None:
                v = _current(p)
                p["proposal"]["text"] = text_record(proposal_text(p, v, MAX_WEIGHT, MAX_REWORKS))
                events.append({"type": "proposal", "method": m, "version": p["proposal"]["for_version"],
                               "drop": p["proposal"]["drop"],
                               "reduced_tickers": p["proposal"]["reduced_tickers"]})
        return {"portfolios": portfolios, "events": events}

    # -------------------------------------------------------------- Human approval (interrupt)
    def human(state: GraphState) -> dict:
        portfolios = state["portfolios"]
        pending = pending_decisions(portfolios)
        if not pending:
            return {"done": True}
        answer = interrupt({"pending": pending})  # a real pause: only Command(resume=...) continues
        portfolios = copy.deepcopy(portfolios)
        events = list(state["events"])
        method = answer.get("method") if isinstance(answer, dict) else None
        choice = str(answer.get("choice", "")).lower() if isinstance(answer, dict) else ""
        match = next((d for d in pending if d["method"] == method), None)
        if match is None or choice not in match["choices"]:
            events.append({"type": "invalid_choice", "answer": repr(answer)[:200]})
            return {"events": events}
        p = portfolios[method]
        p["decisions"].append({"kind": match["kind"], "choice": choice,
                               "version": _current(p)["version"]})
        events.append({"type": "decision", "method": method, "kind": match["kind"], "choice": choice})
        if match["kind"] == "proposal":
            prop = p["proposal"]
            if choice == "agree":
                p["dropped"].append(prop["drop"])
                p["next_tickers"] = prop["reduced_tickers"]
                p["status"] = "building"
                p["proposal"] = None
                return {"portfolios": portfolios, "events": events, "queue": [method]}
            p["status"] = "rejected"
            p["rejection"] = {"by": "user", "reason": (
                f"you declined the proposal to drop {prop['drop']}, so the portfolio stays rejected")}
            p["proposal"] = None
        else:
            p["status"] = "approved" if choice == "approve" else "rejected"
            if choice == "reject":
                p["rejection"] = {"by": "user", "reason": "you pressed Reject"}
        return {"portfolios": portfolios, "events": events}

    def route_human(state: GraphState) -> str:
        if state.get("queue"):
            return "allocation"  # agreed proposal: rebuild only that portfolio
        if state.get("done"):
            return END
        return "human"

    # -------------------------------------------------------------- follow-up questions
    def _ready(state: GraphState) -> dict:
        return {m: p for m, p in (state.get("portfolios") or {}).items()
                if p["versions"] and p["status"] != "error" and "stress" in _current(p)["tools"]}

    def explain_answer(state: GraphState) -> dict:
        ready = _ready(state)
        if not ready:
            text = text_record("No portfolio is built yet; press Build first.")
        else:
            facts = {m: explainer_facts(_current(p), m) for m, p in ready.items()}
            ctxs = {m: explainer_context(_current(p), m) for m, p in ready.items()}
            text = write_explanations(llm, [(P.EXPLAINER_ANSWER, facts, state.get("request"),
                                             ctxs, None)])[0]
        events = list(state["events"]) + [{"type": "answer", "intent": state["intent"]}]
        return {"reply": text, "events": events, "done": True}

    def stress_answer(state: GraphState) -> dict:
        # a stress question about existing weights: Python template, no language model
        text = text_record(stress_answer_text(_ready(state), _current))
        events = list(state["events"]) + [{"type": "answer", "intent": state["intent"]}]
        return {"reply": text, "events": events, "done": True}

    g = StateGraph(GraphState)
    for name, fn in [("supervisor", supervisor), ("allocation", allocation), ("stress", stress),
                     ("explainer", explainer), ("risk", risk), ("proposal", proposal),
                     ("human", human), ("explain_answer", explain_answer),
                     ("stress_answer", stress_answer)]:
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route_supervisor,
                            ["allocation", "explain_answer", "stress_answer", END])
    g.add_edge("allocation", "stress")
    g.add_edge("stress", "explainer")
    g.add_edge("explainer", "risk")
    g.add_edge("risk", "proposal")
    g.add_edge("proposal", "human")
    g.add_conditional_edges("human", route_human, ["allocation", "human", END])
    g.add_edge("explain_answer", END)
    g.add_edge("stress_answer", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def pending_decisions(portfolios: dict) -> list[dict]:
    """Decisions waiting for a button press, in the fixed method order."""
    out = []
    for m in METHODS:
        p = (portfolios or {}).get(m)
        if not p:
            continue
        if p["status"] == "vetoed":
            out.append({"method": m, "kind": "proposal", "choices": list(PROPOSAL_CHOICES),
                        "drop": p["proposal"]["drop"],
                        "reduced_tickers": p["proposal"]["reduced_tickers"]})
        elif p["status"] == "awaiting_approval":
            out.append({"method": m, "kind": "approval", "choices": list(APPROVAL_CHOICES)})
    return out


# ====================================================================== app-facing session
class PortfolioSession:
    """What the Streamlit app calls. Keep one instance in st.session_state.

    view = session.start(request, tickers, date, drawdown_limit)   # Build
    view = session.resume(method, choice)  # choice: agree/decline (proposal), approve/reject
    view = session.ask(request)            # follow-up question on the same portfolios
    view["pending"]  -> decisions waiting for a button press (empty when done)
    """

    def __init__(self, llm=None, graph=None):
        self.graph = graph if graph is not None else build_graph(llm)
        self.thread_id: str | None = None

    @property
    def _config(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}}

    def start(self, request: str, tickers: list[str], date: str, drawdown_limit: float) -> dict:
        if not _valid_limit(drawdown_limit):
            raise ValueError("drawdown_limit must be a fraction in (0, 1], e.g. 0.3 for -30%")
        self.thread_id = uuid.uuid4().hex
        self.graph.invoke({"request": request or "", "tickers": list(tickers), "date": str(date),
                           "drawdown_limit": abs(float(drawdown_limit))}, self._config)
        return self.view()

    def ask(self, request: str) -> dict:
        if self.thread_id is None:
            raise ValueError("start a session first")
        if self.view()["pending"]:
            raise ValueError("answer the pending decisions first")
        self.graph.invoke({"request": request}, self._config)
        return self.view()

    def resume(self, method: str, choice: str) -> dict:
        pending = self.view()["pending"]
        match = next((d for d in pending if d["method"] == method), None)
        if match is None:
            raise ValueError(f"no decision is pending for {method!r}")
        if choice not in match["choices"]:
            raise ValueError(f"choice for {method} must be one of {match['choices']}")
        self.graph.invoke(Command(resume={"method": method, "choice": choice}), self._config)
        return self.view()

    def view(self) -> dict:
        if self.thread_id is None:
            return {"pending": [], "done": False}
        snap = self.graph.get_state(self._config)
        values = dict(snap.values)
        pending = []
        for intr in getattr(snap, "interrupts", ()) or ():
            pending = intr.value.get("pending", [])
        values["pending"] = pending
        values["done"] = bool(values.get("done")) and not pending
        return values
