"""Tests for the Portfolio Builder graph (app/agents/graph.py). No API key, no network:
the LLM is a fake chat model, or disabled (llm=False)."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from app import tools as T
from app.agents import graph as G
from app.agents import prompts as P
from src.data import TICKERS

ROOT = Path(__file__).resolve().parents[1]
DATE = "2025-12-31"
ALL = list(TICKERS)
INVENTED = "47.31"


class FakeLLM:
    """Stands in for ChatAnthropic. Routes with a fixed label; writes text that quotes the
    facts (or, with invent=True, adds a number no tool returned)."""

    def __init__(self, route="build", invent=False, fail=False, extra_text="", say=None):
        self.route, self.invent, self.fail, self.extra_text = route, invent, fail, extra_text
        self.say = say  # if set, every writing role returns exactly this text
        self.calls: list[str] = []

    def invoke(self, messages):
        system, human = messages[0].content, messages[1].content
        role = next((k for k in ("SUPERVISOR", "STRESS", "EXPLAINER", "RISK", "ALLOCATION_PROPOSAL",
                                 "STRESS_ANSWER", "EXPLAINER_ANSWER") if getattr(P, k) == system), "?")
        self.calls.append(role)
        if self.fail:
            raise RuntimeError("simulated outage")
        if role == "SUPERVISOR":
            return AIMessage(content=self.route)
        if self.say is not None:
            return AIMessage(content=self.say)
        facts = json.loads(human.split("\n", 1)[1].split("\n\nQUESTION:")[0])
        text = f"Fake {role} text."
        if role == "RISK" and facts.get("reasons"):
            text += " Vetoed: the largest weight is above the limit; see the table."
        if role == "ALLOCATION_PROPOSAL":
            text += f" Drop {facts['drop']} and rebuild on the reduced list, if you agree."
        if self.invent:
            text += f" Its weight is {INVENTED}%."
        return AIMessage(content=text + self.extra_text)

    def batch(self, inputs, return_exceptions=False):
        out = []
        for m in inputs:
            try:
                out.append(self.invoke(m))
            except Exception as e:  # noqa: BLE001
                if not return_exceptions:
                    raise
                out.append(e)
        return out


@pytest.fixture
def spy(monkeypatch):
    """Record every tool call made by the graph: (name, args, result copy)."""
    calls = []
    for name, fn in list(T.TOOLS.items()):
        def wrapped(*args, _fn=fn, _name=name):
            result = _fn(*args)
            calls.append((_name, copy.deepcopy(args), copy.deepcopy(result)))
            return result
        monkeypatch.setitem(T.TOOLS, name, wrapped)
    return calls


def events_of(view, method=None):
    return [e for e in view["events"] if method is None or e.get("method") == method]


def idx(view, etype, method):
    return next(i for i, e in enumerate(view["events"]) if e["type"] == etype and e.get("method") == method)


def statuses(view):
    return {m: p["status"] for m, p in view["portfolios"].items()}


@pytest.fixture
def default_session():
    s = G.PortfolioSession(llm=FakeLLM())
    v = s.start("Build portfolios for my ETFs", ALL, DATE, 0.5)
    return s, v


# ---------------------------------------------------------------- Supervisor
def test_off_topic_rejected_with_llm(spy):
    llm = FakeLLM(route="off_topic")
    s = G.PortfolioSession(llm=llm)
    v = s.start("What will the weather be in Paris tomorrow?", ALL, DATE, 0.5)
    assert v["intent"] == "off_topic"
    assert v["reply"]["text"] == P.OFF_TOPIC_REPLY
    assert "only help" in v["reply"]["text"].lower()
    assert not v.get("portfolios") and v["pending"] == [] and spy == []
    assert llm.calls == ["SUPERVISOR"]  # it routed; it did not answer


def test_off_topic_rejected_without_llm():
    v = G.PortfolioSession(llm=False).start("Tell me a joke about cats", ALL, DATE, 0.5)
    assert v["intent"] == "off_topic" and v["reply"]["text"] == P.OFF_TOPIC_REPLY


def test_unparseable_route_is_off_topic_and_backtest_redirect():
    v = G.PortfolioSession(llm=FakeLLM(route="I think you should buy gold")).start("x", ALL, DATE, 0.5)
    assert v["intent"] == "off_topic"
    v = G.PortfolioSession(llm=FakeLLM(route="backtest")).start("What was the Sharpe of HRP?", ALL, DATE, 0.5)
    assert v["intent"] == "backtest" and v["reply"]["text"] == P.BACKTEST_REPLY and not v.get("portfolios")


# ---------------------------------------------------------------- default veto
def test_default_selection_vetoed_for_shy_and_order(default_session):
    s, v = default_session
    st = statuses(v)
    assert st == {"hrp": "vetoed", "nco": "vetoed", "min_var": "vetoed", "equal_weight": "awaiting_approval"}
    for m in ("hrp", "nco", "min_var"):
        p = v["portfolios"][m]
        ver = p["versions"][0]
        verdict = ver["verdict"]
        assert not verdict["passed"] and verdict["drop_candidate"] == "SHY"
        assert [r["rule"] for r in verdict["reasons"]] == ["max_weight"]
        assert verdict["reasons"][0]["ticker"] == "SHY"
        shy = ver["tools"]["weights"]["weights"]["value"]["SHY"]
        assert shy > 0.40 and verdict["reasons"][0]["value"]["value"] == shy
        # order: rejected portfolio + reason first, then the proposal
        i_veto, i_prop = idx(v, "veto", m), idx(v, "proposal", m)
        assert i_veto < i_prop
        veto = v["events"][i_veto]
        assert veto["version"] == 0 and "SHY" in veto["reasons"][0] and "40%" in veto["reasons"][0]
        assert v["events"][i_prop]["drop"] == "SHY"
        assert "SHY" not in v["events"][i_prop]["reduced_tickers"]
        assert p["proposal"]["drop"] == "SHY" and "Drop SHY" in p["proposal"]["text"]["text"]
        assert ver["texts"]["risk"]["guard"]["ok"]  # echoing tool numbers passes the guard
    kinds = {d["method"]: d["kind"] for d in v["pending"]}
    assert kinds == {"hrp": "proposal", "nco": "proposal", "min_var": "proposal", "equal_weight": "approval"}


def test_graph_really_pauses_at_human_step(default_session):
    s, v = default_session
    snap = s.graph.get_state(s._config)
    assert snap.next == ("human",) and snap.interrupts
    # the LLM text says "if you agree", yet nothing was rebuilt or approved
    assert all(len(p["versions"]) == 1 for p in v["portfolios"].values())
    assert v["portfolios"]["equal_weight"]["status"] == "awaiting_approval"
    assert not v["done"]


# ---------------------------------------------------------------- rebuild only after agree
def test_rebuild_only_after_agree_and_skipped_after_decline(default_session):
    s, v0 = default_session
    before = copy.deepcopy(v0["portfolios"])
    v1 = s.resume("nco", "decline")
    assert len(v1["portfolios"]["nco"]["versions"]) == 1
    assert v1["portfolios"]["nco"]["status"] == "rejected"
    assert v1["portfolios"]["nco"]["rejection"]["by"] == "user"
    assert not any(e["type"] == "built" and e["method"] == "nco" and e["version"] == 1 for e in v1["events"])

    v2 = s.resume("hrp", "agree")
    hrp = v2["portfolios"]["hrp"]
    assert len(hrp["versions"]) == 2
    new = hrp["versions"][1]
    assert "SHY" not in new["tickers_requested"] and "SHY" not in new["tools"]["weights"]["weights"]["value"]
    assert new["dropped"] == ["SHY"]
    assert new["tools"]["weights"] == T.hrp([t for t in ALL if t != "SHY"], DATE)  # same frozen method
    assert new["tool_calls"][:1] == ["hrp"] and {"stress_test", "dendrogram_data", "concentration"} <= set(new["tool_calls"])
    assert new["verdict"]["passed"] and hrp["status"] == "awaiting_approval"
    assert hrp["versions"][0] == before["hrp"]["versions"][0]  # rejected version kept, unchanged
    for m in ("min_var", "equal_weight"):  # other portfolios unchanged
        assert v2["portfolios"][m]["versions"] == before[m]["versions"]
    # rebuilt portfolio goes through Stress, Explainer and Risk again, in that order
    tail = [(e["type"], e.get("version")) for e in v2["events"] if e.get("method") == "hrp"]
    assert tail[-5:] == [("decision", None), ("built", 1), ("stress", 1), ("explanation", 1), ("risk_pass", 1)]


def _veto_indices(v, m):
    return [i for i, e in enumerate(v["events"]) if e["type"] == "veto" and e["method"] == m]


def test_two_reworks_allowed_third_veto_rejects(default_session):
    s, _ = default_session
    assert G.MAX_REWORKS == 2 and G.MAX_REVIEWS == 3
    # rework 1 for nco: drop SHY -> HYG above 40% -> 2nd veto, a 2nd proposal is still offered
    v = s.resume("nco", "agree")
    nco = v["portfolios"]["nco"]
    assert len(nco["versions"]) == 2 and nco["vetoes"] == 2 and nco["status"] == "vetoed"
    assert nco["proposal"]["drop"] == "HYG" and nco["versions"][1]["dropped"] == ["SHY"]
    assert _veto_indices(v, "nco")[-1] < max(i for i, e in enumerate(v["events"])
                                             if e["type"] == "proposal" and e["method"] == "nco")
    assert {"method": "nco", "kind": "proposal"}.items() <= next(
        d for d in v["pending"] if d["method"] == "nco").items()
    # rework 2: drop HYG -> IEF above 40% -> 3rd veto -> rejected, no 3rd proposal
    v = s.resume("nco", "agree")
    nco = v["portfolios"]["nco"]
    assert len(nco["versions"]) == 3 and nco["vetoes"] == 3
    assert nco["versions"][2]["dropped"] == ["SHY", "HYG"]
    assert nco["status"] == "rejected" and nco["rejection"]["by"] == "risk" and nco["proposal"] is None
    assert "IEF" in nco["rejection"]["reason"] and "sent back 2 times" in nco["rejection"]["reason"]
    assert idx(v, "final_rejection", "nco") > _veto_indices(v, "nco")[-1]
    assert "nco" not in {d["method"] for d in v["pending"]}
    with pytest.raises(ValueError):
        s.resume("nco", "agree")
    # min_var: drop SHY -> IEF vetoed -> drop IEF -> HYG vetoed (3rd) -> rejected
    v = s.resume("min_var", "agree")
    assert v["portfolios"]["min_var"]["status"] == "vetoed" and v["portfolios"]["min_var"]["proposal"]["drop"] == "IEF"
    v = s.resume("min_var", "agree")
    mv = v["portfolios"]["min_var"]
    assert mv["status"] == "rejected" and len(mv["versions"]) == 3 and mv["vetoes"] == 3
    # hrp passes after one rework; finish the session
    v = s.resume("hrp", "agree")
    assert v["portfolios"]["hrp"]["status"] == "awaiting_approval" and v["portfolios"]["hrp"]["vetoes"] == 1
    v = s.resume("hrp", "approve")
    v = s.resume("equal_weight", "approve")
    assert v["done"] and v["pending"] == []
    assert statuses(v) == {"hrp": "approved", "nco": "rejected", "min_var": "rejected", "equal_weight": "approved"}
    for p in v["portfolios"].values():  # never sent back more than 2 times
        assert len(p["versions"]) - 1 <= G.MAX_REWORKS and p["vetoes"] <= G.MAX_REVIEWS


def test_fewer_than_two_eligible_after_drop_is_rejected():
    v = G.PortfolioSession(llm=False).start("", ["SHY", "IEF"], DATE, 0.5)
    for m in G.METHODS:  # two assets: the largest weight is at least 50%
        p = v["portfolios"][m]
        assert p["status"] == "rejected" and "fewer than 2 eligible" in p["rejection"]["reason"]
        assert len(p["versions"]) == 1 and p["vetoes"] == 1
    assert v["pending"] == [] and v["done"]


def test_fewer_than_two_eligible_stops_before_third_veto():
    s = G.PortfolioSession(llm=False)
    v = s.start("", ["SHY", "IEF", "TLT"], DATE, 0.9)
    hrp = v["portfolios"]["hrp"]
    assert hrp["status"] == "vetoed"
    v = s.resume("hrp", "agree")  # 2 ETFs left: vetoed again, and a drop would leave 1
    hrp = v["portfolios"]["hrp"]
    assert hrp["vetoes"] == 2 < G.MAX_REVIEWS and len(hrp["versions"]) == 2
    assert hrp["status"] == "rejected" and "fewer than 2 eligible" in hrp["rejection"]["reason"]
    assert "hrp" not in {d["method"] for d in v["pending"]}


def test_human_choice_never_from_llm_and_invalid_choices(default_session):
    s, v = default_session
    with pytest.raises(ValueError):
        s.resume("equal_weight", "agree")  # agree is not a choice for an approval
    with pytest.raises(ValueError):
        s.resume("hrp", "approve")
    # a malformed resume sent straight to the graph is ignored and the pause repeats
    s.graph.invoke(Command(resume={"method": "hrp", "choice": "yes please"}), s._config)
    v2 = s.view()
    assert statuses(v2) == statuses(v) and len(v2["pending"]) == 4
    assert v2["events"][len(v2["events"]) - 1]["type"] == "invalid_choice"


# ---------------------------------------------------------------- crisis skip and drawdown rule
def test_crisis_after_date_is_skipped():
    v = G.PortfolioSession(llm=False).start("", ["SPY", "TLT", "GLD", "IEF"], "2015-06-30", 0.9)
    for p in v["portfolios"].values():
        ver = p["versions"][0]
        crises = ver["tools"]["stress"]["crises"]
        assert crises["covid_2020"]["status"] == "skipped" and crises["gfc_2008"]["status"] == "ok"
        assert set(ver["tools"]["max_drawdown"]) == {"gfc_2008"}
        assert "max_drawdown" not in G.stress_facts(ver)["crises"]["covid_2020"]
        assert any("after the chosen date" in n for n in ver["verdict"]["notes"])
        assert P.STRESS_OOS_NOTE in ver["notes"]
    v = G.PortfolioSession(llm=False).start("", ["SPY", "TLT", "GLD"], "2008-12-31", 0.9)
    ver = v["portfolios"]["hrp"]["versions"][0]
    assert {c["status"] for c in ver["tools"]["stress"]["crises"].values()} == {"skipped"}
    assert ver["tools"]["max_drawdown"] == {}


def test_drawdown_limit_veto_drops_largest_weight():
    v = G.PortfolioSession(llm=False).start("", ALL, DATE, 0.30)
    ew = v["portfolios"]["equal_weight"]
    verdict = ew["versions"][0]["verdict"]
    assert not verdict["passed"]
    gfc = next(r for r in verdict["reasons"] if r["rule"] == "crisis_drawdown")
    assert gfc["crisis"] == "gfc_2008" and gfc["value"]["value"] < -0.30
    assert gfc["value"] == ew["versions"][0]["tools"]["max_drawdown"]["gfc_2008"]["max_drawdown"]
    conc = ew["versions"][0]["tools"]["concentration"]
    assert verdict["drop_candidate"] == conc["max_weight_ticker"] == ew["proposal"]["drop"]


# ---------------------------------------------------------------- number guard
AUDITOR_STRINGS = ["lost 30% in 2008 and recovered 12% by April; SHY alone fell 31%",
                   "SHY's weight is about 22%", "Drawdown 0.34%", "SHY weight 0.9%"]


def test_number_guard_unit():
    tool = T.concentration({"SHY": 0.8986, "IEF": 0.1014})
    # strict: no number in prose, not even one a tool returned
    for text in ["SHY has 89.86%.", "SHY 0.8986", "effective N 1.2", "SHY is 3x IEF",
                 "S&P 500 style", "a weight of ninety percent", "five bp of costs", "1/N"]:
        assert G.number_guard(text, tool)["ok"] is False, text
    bad = G.number_guard(f"SHY has a weight of {INVENTED}%.", tool)
    assert bad == {"ok": False, "flagged": [f"{INVENTED}%"]}
    assert G.number_guard("SHY has by far the largest weight; see the table.", tool) == {"ok": True, "flagged": []}


def _stress_facts_for(weights):
    st = T.stress_test(weights, DATE)
    dds = {n: T.max_drawdown(c["daily_returns"]) for n, c in st["crises"].items() if c["status"] == "ok"}
    return G.stress_facts({"tools": {"stress": st, "max_drawdown": dds}})


def test_number_guard_auditor_strings():
    facts = _stress_facts_for({"SPY": 0.5, "SHY": 0.5})
    assert facts["crises"]["gfc_2008"]["max_drawdown"] < 0  # a fact the prose must not quote
    for text in AUDITOR_STRINGS:
        g = G.number_guard(text, facts)
        assert g["ok"] is False and g["flagged"], text


def test_number_guard_fact_dates_and_years():
    facts = _stress_facts_for({"SPY": 1.0})
    assert G.number_guard("As of 2025-12-31 the replay is illustrative.", facts)["ok"]
    assert G.number_guard("In the 2008 crisis SPY fell more than in 2020; see the table.", facts)["ok"]
    assert G.number_guard("The window ran from 2008-09-01 to 2009-03-31.", facts)["ok"]
    for text in ["As of 2024-06-30 nothing changed.", "Unlike the 2015 sell-off.", "In 1987 too.",
                 "Around 2008-10-10 it fell.", "In 2008, SPY lost 2008-ish"]:
        assert G.number_guard(text, facts)["ok"] is False, text


def test_number_guard_ignores_keys_and_labels():
    facts = {"merges": [{"cluster": "cluster_20", "left": "SPY", "right": "cluster_38"}],
             "crises": {"gfc_2008": {"status": "ok"}}, "label": "as of 2019",
             "source": "file up to 2021-01-04", "config_id": "hrp_none_w252_2c28a4c1"}
    assert G.allowed_numbers(facts) == set()
    for text in ["cluster 20 groups SPY", "the 2008 crisis", "in 2019", "on 2021-01-04", "the 252-day window"]:
        assert G.number_guard(text, facts)["ok"] is False, text


def _all_texts(p):
    ver = p["versions"][0]
    texts = [ver["texts"][k] for k in ("stress", "explainer", "risk")]
    if p["proposal"]:
        texts.append(p["proposal"]["text"])
    return texts


@pytest.mark.parametrize("text", AUDITOR_STRINGS)
def test_number_guard_auditor_strings_full_graph(text):
    v = G.PortfolioSession(llm=FakeLLM(say=text)).start("Build portfolios", ALL, DATE, 0.35)
    n = 0
    for p in v["portfolios"].values():
        for t in _all_texts(p):
            assert t["guard"]["ok"] is False and t["text"].startswith("Text withheld"), (p["method"], t)
            assert t["raw"] == text
            n += 1
    assert n >= 12


def test_numberless_text_with_fact_date_passes_full_graph():
    say = "As of 2025-12-31 these are current weights; see the table for every figure."
    v = G.PortfolioSession(llm=FakeLLM(say=say)).start("Build portfolios", ALL, DATE, 0.5)
    for p in v["portfolios"].values():
        for t in _all_texts(p):
            assert t["guard"] == {"ok": True, "flagged": []} and t["text"] == say
        # a crisis year in the stress facts passes; a year that is not in the facts does not
        sf = G.stress_facts(p["versions"][0])
        assert G.number_guard("The 2008 and 2020 replays are illustrative.", sf)["ok"]
        assert G.number_guard("Unlike 2022, the replay is illustrative.", sf)["ok"] is False


# ---------------------------------------------------------------- number guard, gate C round 2
AUDITOR_R2 = [
    "SHY's weight is \u2070\u00b7\u00b3\u2074 and the portfolio lost thirty pct, roughly half; "
    "XLE holds \u00bd and SHY \u2473 hundredths.",
    "\u00be", "\u00b2\u2044\u2085", "\u2462", "\u216b", "thirty pct", "fell by thirty points",
    "twenty-two hundredths", "weight is forty", "a fall of thirty", "roughly half",
    "about a third", "dropped by one-third", "two thousand eight", "XXXIV hundredths", "MMVIII",
    "SHY weight 2020 thousandths",
]
MORE_NUMERALS = ["\uff12\uff10\uff10\uff18 crisis", "\u2473\u2473", "\u4e09 ETFs", "\u0663 ETFs",
                 "\u217b", "SHY holds 2020 bp", "the 2008 pct drop", "weights doubled", "XLIV",
                 "twice as large", "a dozen ETFs", "an eighth of it", "the twenties", "1.5\u2030",
                 "two clusters"]
NUMBERLESS_OK = ["XLV and XLI cluster together", "in 2008", "as of 2025-12-31, see the table"]
REALISTIC = ("The single-linkage tree puts the bond funds IEF, TLT, LQD and SHY close together, "
             "while the sector funds XLK, XLV, XLI and XLY join SPY in a separate equity branch; "
             "GLD and DBC sit on their own. HRP splits the current weights between these "
             "branches by risk, so the calm short-term Treasury fund SHY receives by far the "
             "largest weight and the volatile equity funds receive small weights. As of "
             "2025-12-31 this reflects the past year of returns only; see the table for every "
             "figure, and note that the stress replay in 2008 and 2020 is illustrative.")


# the same explanation without the crisis years: only the date is in every path's facts
REALISTIC_ANY_PATH = REALISTIC.split("; see the table")[0] + "; see the table for every figure."


def _r2_facts():
    return _stress_facts_for({"SPY": 0.5, "SHY": 0.5})


@pytest.mark.parametrize("text", AUDITOR_R2 + MORE_NUMERALS)
def test_guard_r2_flags_every_numeral_form(text):
    g = G.number_guard(text, _r2_facts())
    assert g["ok"] is False and g["flagged"], text


@pytest.mark.parametrize("text", NUMBERLESS_OK + [REALISTIC])
def test_guard_r2_numberless_text_passes(text):
    assert G.number_guard(text, _r2_facts()) == {"ok": True, "flagged": []}


def test_guard_r2_roman_allowlist_is_only_tickers():
    roman_tickers = {t for t in TICKERS if G._ROMAN_VALID_RE.match(t)}
    assert roman_tickers == {"XLI", "XLV"} == set(G.ROMAN_ALLOWLIST)
    assert G.number_guard("XLI XLV XLY XLB DBC LQD GLD", {})["ok"]
    for tok in ("XLIV", "MMVIII", "XXXIV", "CD", "IX"):
        assert G.number_guard(f"{tok} matters", {})["ok"] is False, tok
    assert G.number_guard("I think it is fine", {})["ok"]  # single letters are not flagged


def test_guard_r2_fact_year_not_usable_as_amount():
    f = _r2_facts()
    assert G.number_guard("in 2008 and in 2020", f)["ok"]
    for text in ("SHY weight 2020 thousandths", "2008 pct", "thirty 2020", "2020 \u00bd"):
        assert G.number_guard(text, f)["ok"] is False, text


def _every_text(v):
    out = []
    for p in v["portfolios"].values():
        for ver in p["versions"]:
            out += [ver["texts"][k] for k in ("stress", "explainer", "risk") if k in ver["texts"]]
        if p["proposal"]:
            out.append(p["proposal"]["text"])
    return out


@pytest.mark.parametrize("text", AUDITOR_R2)
def test_guard_r2_full_graph_every_path(text):
    llm = FakeLLM(say=text)
    s = G.PortfolioSession(llm=llm)
    v = s.start("Build portfolios", ALL, DATE, 0.35)
    texts = _every_text(v)
    assert len(texts) >= 12
    for d in list(v["pending"]):  # finish so the follow-up paths can run
        s.resume(d["method"], "decline" if d["kind"] == "proposal" else "approve")
    for route in ("explain", "stress"):
        llm.route = route
        texts.append(s.ask("Why these weights, and how did they do in the crises?")["reply"])
    for t in texts:
        assert t["guard"]["ok"] is False and t["text"] == P.GUARD_REPLACEMENT, t
        assert t["raw"] == text


def test_guard_r2_realistic_text_passes_full_graph():
    # crisis years are facts of the stress turn only, so elsewhere they are flagged (per turn)
    ver = G.PortfolioSession(llm=False).start("", ALL, DATE, 0.5)["portfolios"]["hrp"]["versions"][0]
    assert G.number_guard(REALISTIC, G.stress_facts(ver))["ok"]
    assert G.number_guard(REALISTIC, G.explainer_facts(ver))["flagged"] == ["2008", "2020"]
    llm = FakeLLM(say=REALISTIC_ANY_PATH)
    s = G.PortfolioSession(llm=llm)
    v = s.start("Build portfolios", ALL, DATE, 0.5)
    texts = _every_text(v)
    for d in list(v["pending"]):
        s.resume(d["method"], "decline" if d["kind"] == "proposal" else "approve")
    llm.route = "explain"
    texts.append(s.ask("Why these weights?")["reply"])
    assert len(texts) >= 12
    for t in texts:
        assert t["guard"] == {"ok": True, "flagged": []} and t["text"] == REALISTIC_ANY_PATH


def test_number_guard_replaces_invented_text():
    s = G.PortfolioSession(llm=FakeLLM(invent=True))
    v = s.start("Build portfolios", ALL, DATE, 0.5)
    for p in v["portfolios"].values():
        for key in ("stress", "explainer", "risk"):
            t = p["versions"][0]["texts"][key]
            assert t["guard"]["ok"] is False and f"{INVENTED}%" in t["guard"]["flagged"]
            assert INVENTED not in t["text"] and not re.search(r"\d", t["text"])
            assert t["text"].startswith("Text withheld") and INVENTED in t["raw"]


# ---------------------------------------------------------------- tool outputs unaltered
def test_tool_outputs_stored_unaltered(spy):
    s = G.PortfolioSession(llm=FakeLLM())
    s.start("Build portfolios", ALL, DATE, 0.5)
    v = s.resume("hrp", "agree")
    stored = []
    for p in v["portfolios"].values():
        for ver in p["versions"]:
            tl = ver["tools"]
            stored += [tl["weights"], tl["stress"], tl["dendrogram"], tl["concentration"],
                       *tl["max_drawdown"].values()]
    recorded = [r for _, _, r in spy]
    # 5 versions x 6 calls (weights, stress_test, 2 x max_drawdown, dendrogram_data, concentration)
    assert len(stored) == len(recorded) == 5 * 6
    for res in stored:
        assert any(res == r for r in recorded)
    for name, args, result in spy:  # each recorded output equals a fresh direct call
        assert T.TOOLS[name].__wrapped__(*args) == result if hasattr(T.TOOLS[name], "__wrapped__") \
            else getattr(T, name)(*args) == result
    # weights equal the direct tool call (which test_tools.py ties to models/ on this date)
    for m in G.METHODS:
        assert v["portfolios"][m]["versions"][0]["tools"]["weights"] == getattr(T, m)(ALL, DATE)


# ---------------------------------------------------------------- no LLM / LLM failure / key
def test_runs_without_llm_with_numbers_and_message():
    v = G.PortfolioSession(llm=False).start("", ALL, DATE, 0.5)
    assert v["llm_available"] is False
    ver = v["portfolios"]["hrp"]["versions"][0]
    assert ver["texts"]["stress"]["text"] == P.LLM_UNAVAILABLE
    assert "LLM unavailable" in ver["texts"]["risk"]["text"]
    assert ver["tools"]["weights"]["status"] == "ok" and ver["verdict"]["reasons"]  # numbers still there
    assert v["portfolios"]["hrp"]["proposal"]["text"]["text"] == P.LLM_UNAVAILABLE


def test_llm_failure_falls_back():
    v = G.PortfolioSession(llm=FakeLLM(fail=True)).start("build my portfolios", ALL, DATE, 0.5)
    assert v["intent"] == "build"  # keyword fallback
    t = v["portfolios"]["nco"]["versions"][0]["texts"]["explainer"]
    assert t["text"] == P.LLM_UNAVAILABLE and t["note"] == "RuntimeError"
    assert statuses(v)["nco"] == "vetoed"


def test_make_llm_key_handling(monkeypatch):
    monkeypatch.setattr(G, "_load_dotenv", lambda: None)
    monkeypatch.setattr(G, "_secret_from_streamlit", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert G.make_llm() is None
    assert G.build_graph() is not None  # compiles and would run without an LLM
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder-for-test")  # not a real key, no call made
    llm = G.make_llm()
    assert llm.model == G.MODEL_ID == "claude-sonnet-5-5" and llm.temperature == 0


def test_follow_up_question_routes_to_explainer():
    llm = FakeLLM(route="build")
    s = G.PortfolioSession(llm=llm)
    s.start("Build", ["SPY", "TLT", "GLD", "IEF", "XLK"], DATE, 0.9)
    for d in list(s.view()["pending"]):
        s.resume(d["method"], "approve" if d["kind"] == "approval" else "decline")
    llm.route = "explain"
    v = s.ask("Why does HRP put these weights on TLT?")
    assert v["intent"] == "explain" and v["reply"]["text"].startswith("Fake EXPLAINER_ANSWER")
    assert llm.calls[len(llm.calls) - 1] == "EXPLAINER_ANSWER"


# ---------------------------------------------------------------- static (rule 4)
def test_no_backtest_or_fit_in_app():
    for f in (ROOT / "app").rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert "run_backtest" not in text, f
        assert not re.search(r"\.fit\(", text), f
        assert "sk-ant-" not in text, f
