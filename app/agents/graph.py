"""Portfolio Builder multi-agent graph (spec: app/agents.md, "Veto and rework flow").

Design (rule 5 by construction):
- Python calls every tool and stores its result unchanged in the state, per portfolio and per
  version (`portfolios[m]["versions"][k]["tools"]`). The app renders numbers only from there.
- Python makes every decision: the 40% and drawdown rules, the round counter, the "fewer than
  2 eligible ETFs" stop, the crisis-after-date skip (done by the stress_test tool), and which
  ticker to drop. Human choices come only from interrupt/resume values (button presses).
- The LLM writes words only: the routing label, the stress / explainer / risk / proposal
  wording and answers to follow-up questions, with no numbers: each text is checked by
  `number_guard`, which allows only whole dates / years present in that turn's facts; flagged
  text is replaced.
- Without an API key the graph runs the same deterministic steps and every text is the
  "LLM unavailable" message.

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


# ====================================================================== number guard
# Strict rule 5 guard (gate C rounds 1-2): LLM prose may contain NO numbers in any form. The only
# numerals allowed are whole ISO dates (YYYY-MM-DD) and whole 4-digit years that occur in that
# turn's facts as string values (or as the year of such a date), and only when they are not next
# to a number word or unit. Nothing is drawn from dict keys, labels, sources or names
# (cluster_N, config ids, crisis keys such as gfc_2008). Checks, in order:
#   1. any non-ASCII numeric character in the raw text (superscripts, fractions, circled,
#      Roman-numeral characters, full-width, other scripts): unicodedata.numeric is not None;
#   2. NFKC-normalise; strip allowed whole dates / years; then any numeric character left;
#   3. number words (cardinals, fractions, multiples, hyphenated compounds), whole words;
#   4. units and signs (% permille pct bp bps basis points percentage points pts points);
#   5. ASCII Roman numerals as whole uppercase tokens, except ROMAN_ALLOWLIST (tickers).
_DATE_RE = re.compile(r"(?<![\w-])\d{4}-\d{2}-\d{2}(?![\w-])")
_YEAR_RE = re.compile(r"(?<![\w.,/-])(?:19|20)\d{2}(?![\w.,/%-])")
_TOKEN_RE = re.compile(r"\S+")
_CARDINALS = ("zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
              "fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
              "twenty|thirty|forty|fourty|fifty|sixty|seventy|eighty|ninety")
_NUMBER_WORD_RE = re.compile(
    r"\b(?:"
    rf"(?:{_CARDINALS})"                                                   # cardinals
    r"|(?:twent|thirt|fort|fift|sixt|sevent|eight|ninet)ies"               # the twenties ...
    r"|(?:twent|thirt|fort|fift|sixt|sevent|eight|ninet)ieths?"            # twentieth(s) ...
    r"|(?:eleven|twelf|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)ths?"
    r"|(?:hundred|thousand|million|billion|trillion)(?:th)?s?"             # scales and -ths
    r"|half|halves|halved|halving|thirds?|quarters?|quartered"
    r"|(?:fif|six|seven|eigh|nin|ten)ths?"                                 # fifth(s) .. tenth(s)
    r"|dozens?|double[sd]?|doubling|triple[sd]?|tripling|quadruple[sd]?|twice|thrice"
    r"|single-digit|double-digit|triple-digit"
    r")\b", re.IGNORECASE)
_UNIT_RE = re.compile(
    r"[%\u2030\u2031]"                                                     # % per mille ‱
    r"|\bper\s*(?:cent|mille|mil)\b|\bpercent(?:age)?s?\b|\bpermille\b"
    r"|\bpct\b|\bbps?\b|\bbasis\s+points?\b|\bpercentage\s+points?\b|\bpts?\b|\bpoints\b",
    re.IGNORECASE)
_ROMAN_TOKEN_RE = re.compile(r"(?<![A-Za-z])[IVXLCDM]{2,}(?![A-Za-z])")
_ROMAN_VALID_RE = re.compile(r"^M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$")
# Uppercase tokens that are valid Roman numerals but are names here. Of the 20 project tickers
# only XLI (41) and XLV (45) are valid Roman numerals; no other all-caps word in prompts.py is.
ROMAN_ALLOWLIST = frozenset({"XLI", "XLV"})
_SKIP_KEYS = {"label", "source", "config_id", "tool", "method", "cluster", "left", "right", "note"}


def allowed_numbers(*sources: Any) -> set[str]:
    """Whole ISO dates and 4-digit years found in the string VALUES of the sources (not in keys,
    and not under label / source / name-like keys), plus the year of each such date."""
    allowed: set[str] = set()

    def take(text: str) -> None:
        text = unicodedata.normalize("NFKC", text)
        for d in _DATE_RE.findall(text):
            allowed.add(d)
            allowed.add(d[:4])
        allowed.update(_YEAR_RE.findall(text))

    def walk(o) -> None:
        if isinstance(o, str):
            take(o)
        elif isinstance(o, dict):
            for k, v in o.items():
                if k not in _SKIP_KEYS:
                    walk(v)
        elif isinstance(o, (list, tuple, set)):
            for v in o:
                walk(v)
    for src in sources:
        walk(src)
    return allowed


def _is_numeric_char(ch: str) -> bool:
    return unicodedata.numeric(ch, None) is not None


def _quantity_word(word: str) -> bool:
    return bool(word) and bool(_NUMBER_WORD_RE.fullmatch(word) or _UNIT_RE.fullmatch(word)
                               or any(_is_numeric_char(c) for c in word))


def _neighbour_words(text: str, start: int, end: int) -> tuple[str, str]:
    before = re.findall(r"[^\s]+", text[:start])
    after = re.findall(r"[^\s]+", text[end:])
    strip = ".,;:!?()[]{}\"'"
    return ((before[len(before) - 1].strip(strip) if before else ""),
            (after[0].strip(strip) if after else ""))


def _token_at(text: str, i: int) -> str:
    for m in _TOKEN_RE.finditer(text):
        if m.start() <= i < m.end():
            return m.group(0).strip(".,;:!?()[]{}\"'") or m.group(0)
    return text[i]


def number_guard(text: str, *sources: Any) -> dict:
    """Flag any number in `text`, in any script or spelling. Only whole ISO dates and whole
    4-digit years that appear in the sources (that turn's facts), and are not next to a number
    word or unit, are allowed. Returns {"ok": bool, "flagged": [offending tokens]}."""
    if not text:
        return {"ok": True, "flagged": []}
    flagged: list[str] = []

    def flag(tok: str) -> None:
        if tok and tok not in flagged:
            flagged.append(tok)

    # 1. non-ASCII numerals in the raw text (before NFKC can turn them into allowed digits)
    for i, ch in enumerate(text):
        if not ("0" <= ch <= "9") and _is_numeric_char(ch):
            flag(_token_at(text, i))
    # 2. normalise, strip allowed whole dates / years that are not used as quantities
    norm = unicodedata.normalize("NFKC", text)
    allowed = allowed_numbers(*sources)

    def strip_allowed(m: re.Match) -> str:
        if m.group(0) not in allowed:
            return m.group(0)
        prev, nxt = _neighbour_words(m.string, m.start(), m.end())
        if _quantity_word(prev) or _quantity_word(nxt):
            return m.group(0)  # e.g. "2020 thousandths": a fact year used as an amount
        return " "
    scan = _DATE_RE.sub(strip_allowed, norm)
    scan = _YEAR_RE.sub(strip_allowed, scan)
    for i, ch in enumerate(scan):
        if _is_numeric_char(ch):
            flag(_token_at(scan, i))
    # 3-5. number words, units, ASCII Roman numerals
    for m in _NUMBER_WORD_RE.finditer(scan):
        flag(_token_at(scan, m.start()))
    for m in _UNIT_RE.finditer(scan):
        if not any(m.group(0) in f for f in flagged):
            flag(m.group(0))
    for m in _ROMAN_TOKEN_RE.finditer(scan):
        tok = m.group(0)
        if tok not in ROMAN_ALLOWLIST and _ROMAN_VALID_RE.match(tok):
            flag(tok)
    return {"ok": not flagged, "flagged": flagged}


# ====================================================================== LLM writing
def _content(msg) -> str:
    c = getattr(msg, "content", msg)
    if isinstance(c, list):
        c = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
    return str(c).strip()


def _messages(system: str, facts: dict, question: str | None = None) -> list:
    body = "FACTS (from Python tools; the only numbers you may use):\n" + json.dumps(facts, indent=1)
    if question:
        body += "\n\nQUESTION:\n" + question
    return [SystemMessage(content=system), HumanMessage(content=body)]


def _unavailable(reason: str = "") -> dict:
    return {"text": P.LLM_UNAVAILABLE, "llm": False, "raw": None,
            "guard": {"ok": True, "flagged": []}, "note": reason}


def _finish(raw: str, facts: dict) -> dict:
    guard = number_guard(raw, facts)
    text = raw if guard["ok"] else P.GUARD_REPLACEMENT
    return {"text": text, "llm": True, "raw": raw, "guard": guard, "note": ""}


def write_texts(llm, jobs: list[tuple[str, dict, str | None]]) -> list[dict]:
    """Run LLM writing jobs (system prompt, facts, question) and guard each output against its
    own facts. Never raises: a missing or failing LLM gives the LLM-unavailable text."""
    if not jobs:
        return []
    if llm is None:
        return [_unavailable("no API key") for _ in jobs]
    inputs = [_messages(s, f, q) for s, f, q in jobs]
    try:
        if hasattr(llm, "batch"):
            outs = llm.batch(inputs, return_exceptions=True)
        else:
            outs = [llm.invoke(m) for m in inputs]
    except Exception as e:  # noqa: BLE001
        return [_unavailable(type(e).__name__) for _ in jobs]
    result = []
    for out, (_, facts, _) in zip(outs, jobs):
        if isinstance(out, Exception):
            result.append(_unavailable(type(out).__name__))
        else:
            result.append(_finish(_content(out), facts))
    return result


# ====================================================================== facts (copies of tool values)
def _v(block):
    return block.get("value") if isinstance(block, dict) else block


def weights_facts(w: dict) -> dict:
    if w.get("status") != "ok":
        return {"status": "error", "message": w.get("message")}
    return {"method": w["tool"], "label": w["label"], "date": w["date"], "date_note": w["date_note"],
            "tickers_used": w["tickers_used"], "tickers_excluded": w["tickers_excluded"],
            "weights": _v(w["weights"])}


def stress_facts(version: dict) -> dict:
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


def explainer_facts(version: dict) -> dict:
    d, c = version["tools"]["dendrogram"], version["tools"]["concentration"]
    out = {"weights": weights_facts(version["tools"]["weights"])}
    if d.get("status") == "ok":
        corr = _v(d["correlation"])
        merges = _v(d["merges"])
        out["leaf_order"] = _v(d["leaf_order"])
        out["merges"] = merges
        out["correlation_of_directly_merged_pairs"] = [
            {"pair": [m["left"], m["right"]], "correlation": corr[m["left"]][m["right"]]}
            for m in merges if m["left"] in corr and m["right"] in corr]
    if c.get("status") == "ok":
        out["concentration"] = {"max_weight": _v(c["max_weight"]),
                                "max_weight_ticker": c["max_weight_ticker"],
                                "effective_n": _v(c["effective_n"])}
    return out


def risk_facts(version: dict, p: dict) -> dict:
    v = version["verdict"]
    w = version["tools"]["weights"]
    return {"method": p["method"], "requested_date": w.get("requested_date"), "date": w.get("date"),
            "passed": v["passed"], "final": p["status"] == "rejected",
            "final_reason": (p.get("rejection") or {}).get("reason"),
            "veto_number": p["vetoes"] if not v["passed"] else None, "max_reworks": MAX_REWORKS,
            "reasons": [r["text"] for r in v["reasons"]], "notes": v["notes"],
            "max_weight_limit": _v(v["max_weight_limit"]), "drawdown_limit": _v(v["drawdown_limit"])}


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
    reply: dict            # supervisor / answer text {"text", "llm", "guard", ...}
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
            upd["reply"] = {"text": P.OFF_TOPIC_REPLY, "llm": False, "guard": {"ok": True, "flagged": []}}
        elif intent == "backtest":
            upd["reply"] = {"text": P.BACKTEST_REPLY, "llm": False, "guard": {"ok": True, "flagged": []}}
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
                upd["reply"] = {"text": "Cannot build: " + "; ".join(problems) + ".", "llm": False,
                                "guard": {"ok": True, "flagged": []}}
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

    # -------------------------------------------------------------- Stress agent
    def stress(state: GraphState) -> dict:
        portfolios = copy.deepcopy(state["portfolios"])
        events = list(state["events"])
        jobs, order = [], []
        for m in state["queue"]:
            v = _current(portfolios[m])
            s = _call(v, "stress_test", v["tools"]["weights"], state["date"])
            v["tools"]["stress"] = s
            v["tools"]["max_drawdown"] = {
                name: _call(v, "max_drawdown", c["daily_returns"])
                for name, c in s["crises"].items() if c["status"] == "ok"}
            v["notes"].append(P.STRESS_OOS_NOTE)
            v["notes"].extend(c["reason"] for c in s["crises"].values() if c["status"] == "skipped")
            jobs.append((P.STRESS, stress_facts(v), None))
            order.append(m)
        for m, text in zip(order, write_texts(llm, jobs)):
            v = _current(portfolios[m])
            v["texts"]["stress"] = text
            events.append({"type": "stress", "method": m, "version": v["version"]})
        return {"portfolios": portfolios, "events": events}

    # -------------------------------------------------------------- Explainer agent
    def explainer(state: GraphState) -> dict:
        portfolios = copy.deepcopy(state["portfolios"])
        events = list(state["events"])
        jobs, order = [], []
        for m in state["queue"]:
            v = _current(portfolios[m])
            v["tools"]["dendrogram"] = _call(v, "dendrogram_data", v["tickers_requested"], state["date"])
            v["tools"]["concentration"] = _call(v, "concentration", v["tools"]["weights"])
            jobs.append((P.EXPLAINER, explainer_facts(v), None))
            order.append(m)
        for m, text in zip(order, write_texts(llm, jobs)):
            v = _current(portfolios[m])
            v["texts"]["explainer"] = text
            events.append({"type": "explanation", "method": m, "version": v["version"]})
        return {"portfolios": portfolios, "events": events}

    # -------------------------------------------------------------- Risk agent (critic)
    def risk(state: GraphState) -> dict:
        portfolios = copy.deepcopy(state["portfolios"])
        events = list(state["events"])
        limit = abs(float(state["drawdown_limit"]))
        jobs, order = [], []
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
            jobs.append((P.RISK, risk_facts(v, p), None))
            order.append(m)
        for m, text in zip(order, write_texts(llm, jobs)):
            p = portfolios[m]
            v = _current(p)
            v["texts"]["risk"] = text
            if v["verdict"]["passed"]:
                events.append({"type": "risk_pass", "method": m, "version": v["version"]})
            else:
                # step 2 of the flow: the rejected portfolio and the reason come first
                events.append({"type": "veto", "method": m, "version": v["version"],
                               "veto_number": p["vetoes"],
                               "reasons": [r["text"] for r in v["verdict"]["reasons"]]})
                if p["status"] == "rejected":
                    events.append({"type": "final_rejection", "method": m, "version": v["version"],
                                   "reason": p["rejection"]["reason"]})
        return {"portfolios": portfolios, "events": events, "queue": []}

    # -------------------------------------------------------------- Allocation agent (proposal)
    def proposal(state: GraphState) -> dict:
        portfolios = copy.deepcopy(state["portfolios"])
        events = list(state["events"])
        jobs, order = [], []
        for m in METHODS:
            p = portfolios.get(m)
            if p and p["status"] == "vetoed" and p["proposal"]["text"] is None:
                v = _current(p)
                facts = {"method": m, "requested_date": v["tools"]["weights"].get("requested_date"),
                         "date": v["tools"]["weights"].get("date"), "drop": p["proposal"]["drop"],
                         "reduced_tickers": p["proposal"]["reduced_tickers"],
                         "veto_reasons": [r["text"] for r in v["verdict"]["reasons"]],
                         "rework_number": p["vetoes"], "max_reworks": MAX_REWORKS}
                jobs.append((P.ALLOCATION_PROPOSAL, facts, None))
                order.append(m)
        for m, text in zip(order, write_texts(llm, jobs)):
            p = portfolios[m]
            p["proposal"]["text"] = text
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
    def _answer(state: GraphState, system: str, facts_fn) -> dict:
        facts = {}
        for m, p in (state.get("portfolios") or {}).items():
            if p["versions"] and p["status"] != "error" and "stress" in _current(p)["tools"]:
                facts[m] = facts_fn(_current(p))
        text = write_texts(llm, [(system, facts, state.get("request"))])[0]
        events = list(state["events"]) + [{"type": "answer", "intent": state["intent"]}]
        return {"reply": text, "events": events, "done": True}

    def explain_answer(state: GraphState) -> dict:
        return _answer(state, P.EXPLAINER_ANSWER, explainer_facts)

    def stress_answer(state: GraphState) -> dict:
        return _answer(state, P.STRESS_ANSWER, stress_facts)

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
