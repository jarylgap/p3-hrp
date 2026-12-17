"""Gate C round 5 fixes (03_leakage-auditor_verdict_r5.json).
F1: a malformed model choice (wrong types, deeply nested JSON, any error while checking it) never
raises and always gives the default fixed sentences, on the build and the follow-up paths.
F2: sentences checked on tickers_used say "the funds in this portfolio", never "chosen funds".
No API key, no network: the language model is faked."""
from __future__ import annotations

import json
import re

import pytest

from app.agents import catalogue as CAT
from app.agents import graph as G
from tests.test_agents import FakeLLM
from tests.test_agents_guard import R3_DATE, R3_TICKERS

LIMIT = 0.35
DIGIT = re.compile(r"\d")
SECRET = "SECRET model text 4711"


def j(*items, **top):
    return json.dumps({"sentences": list(items), **top}, ensure_ascii=False)


def _dump(obj):
    return json.dumps(obj, default=str, ensure_ascii=False)


def _texts_have_no_digit(view_or_reply):
    """No digit in any shown text field of the Explainer records."""
    recs = []
    if "portfolios" in view_or_reply:
        recs = [ver["texts"]["explainer"] for p in view_or_reply["portfolios"].values()
                for ver in p["versions"]]
    else:
        recs = [view_or_reply]
    for r in recs:
        for k in ("text", "source", "note"):
            assert not DIGIT.search(str(r[k])), (k, r[k])
        assert all(not DIGIT.search(c) for c in r["guard"]["reasons"])


def _build(say):
    llm = FakeLLM(say=say)
    sess = G.PortfolioSession(llm=llm)
    v = sess.start("build", R3_TICKERS, R3_DATE, LIMIT)
    return llm, sess, v


def _assert_build_defaults(v, reason=None):
    for m, p in v["portfolios"].items():
        ver = p["versions"][0]
        t = ver["texts"]["explainer"]
        assert t["text"] == G.default_text({m: G.explainer_context(ver, m)}, False)
        assert t["source"] == "template" and t["guard"]["ok"] is False
        if reason:
            assert t["guard"]["reasons"] == [reason]
    _texts_have_no_digit(v)


def _to_follow_up(llm, sess, v, say):
    for d in list(v["pending"]):
        sess.resume(d["method"], "decline" if d["kind"] == "proposal" else "approve")
    llm.route, llm.say = "explain", say
    view = sess.view()
    return {m: G.explainer_context(p["versions"][len(p["versions"]) - 1], m)
            for m, p in view["portfolios"].items()}


def _assert_follow_up_default(r, ctxs, reason=None):
    assert r["text"] == G.default_text(ctxs, True)
    assert r["source"] == "template" and r["guard"]["ok"] is False
    if reason:
        assert r["guard"]["reasons"] == [reason]
    _texts_have_no_digit(r)


# ---------------------------------------------------------------- F1: wrong portfolio types
BAD_PORTS = [["hrp", "nco"], [], {"hrp": "nco"}, {}, 3, 0.5, True, False]
GENERAL = ["table_figures", "out_of_scope"]


@pytest.mark.parametrize("port", BAD_PORTS, ids=repr)
@pytest.mark.parametrize("sid", GENERAL + ["no_clustering", "method_hrp"])
def test_validate_items_wrong_portfolio_type_is_ignored_not_raised(port, sid):
    ctxs = {"hrp": {"method": "hrp", "ok": True, "tickers": ["SPY"], "weights": {"SPY": 1.0},
                    "clusters": [], "members": {}, "root": None}}
    for method in (None, "hrp"):
        accepted, reasons = CAT.validate_items([{"id": sid, "slots": [], "portfolio": port}], ctxs, method)
        assert accepted == [] and reasons == [CAT.R_PORTFOLIO]


@pytest.mark.parametrize("port", BAD_PORTS, ids=repr)
def test_wrong_portfolio_type_on_the_build_path_gives_defaults(port):
    say = j({"id": "table_figures", "slots": [], "portfolio": port},
            {"id": "method_hrp", "slots": [], "portfolio": port})
    _, _, v = _build(say)
    _assert_build_defaults(v)
    for p in v["portfolios"].values():
        assert p["versions"][0]["texts"]["explainer"]["guard"]["reasons"] == [CAT.R_PORTFOLIO]


# None is tested on non-general items only: a null portfolio on a general item is the same as no
# portfolio key and is a valid choice by design.
FOLLOW_CASES = ([(sid, port) for sid in GENERAL + ["method_hrp", "largest_weight"] for port in BAD_PORTS]
                + [(sid, None) for sid in ("method_hrp", "largest_weight")])


@pytest.mark.parametrize("sid,port", FOLLOW_CASES, ids=repr)
def test_wrong_portfolio_type_in_follow_ups_gives_defaults(sid, port):
    slots = ["SHY"] if sid == "largest_weight" else []
    say = j({"id": sid, "slots": slots, "portfolio": port})
    llm, sess, v = _build(None)
    ctxs = _to_follow_up(llm, sess, v, say)
    r = sess.ask("Why these weights?")["reply"]
    assert llm.calls[len(llm.calls) - 1] == "EXPLAINER_ANSWER"
    _assert_follow_up_default(r, ctxs)


def test_wrong_portfolio_type_next_to_a_valid_item_keeps_the_valid_item():
    say = j({"id": "table_figures", "slots": [], "portfolio": ["hrp", "nco"]},
            {"id": "largest_weight", "slots": ["SHY"], "portfolio": "hrp"})
    llm, sess, v = _build(None)
    _to_follow_up(llm, sess, v, say)
    r = sess.ask("Which fund carries the largest weight?")["reply"]
    assert r["text"] == ("For the hierarchical risk parity portfolio: SHY carries the largest current "
                         "weight in this portfolio.")
    assert r["source"] == "llm_choice" and r["guard"]["reasons"] == [CAT.R_PORTFOLIO]


# ---------------------------------------------------------------- F1: deep nesting
DEEP = ["[" * 3000 + "]" * 3000,
        '{"a":' * 3000 + "null" + "}" * 3000,
        '{"sentences": [' + "[" * 3000 + "]" * 3000 + "]}",
        '{"sentences": [{"id": "table_figures", "slots": ' + "[" * 3000 + "]" * 3000 + "}]}",
        '{"sentences": [{"id": "table_figures", "slots": [], "portfolio": ' + '{"a":' * 3000 + "null"
        + "}" * 3000 + "}]}",
        "```json\n" + "[" * 3000 + "]" * 3000 + "\n```"]


@pytest.mark.parametrize("raw", DEEP, ids=range(len(DEEP)))
def test_parse_choice_deep_nesting_returns_none(raw):
    assert CAT.parse_choice(raw) is None


@pytest.mark.parametrize("raw", [None, 3, ["a"], {"sentences": []}, b"{}"], ids=repr)
def test_parse_choice_non_string_returns_none(raw):
    assert CAT.parse_choice(raw) is None


@pytest.mark.parametrize("raw", DEEP, ids=range(len(DEEP)))
def test_deep_nesting_on_the_build_path_gives_defaults(raw):
    _, _, v = _build(raw)
    _assert_build_defaults(v, CAT.R_NOT_JSON)


@pytest.mark.parametrize("raw", DEEP, ids=range(len(DEEP)))
def test_deep_nesting_in_follow_ups_gives_defaults(raw):
    llm, sess, v = _build(None)
    ctxs = _to_follow_up(llm, sess, v, raw)
    r = sess.ask("Why these weights?")["reply"]
    _assert_follow_up_default(r, ctxs, CAT.R_NOT_JSON)


def test_moderately_deep_slots_are_ignored_not_raised():
    """Nesting that json can parse (below the recursion limit) reaches validation and is ignored."""
    say = j({"id": "largest_weight", "slots": [json.loads("[" * 400 + "]" * 400)], "portfolio": "hrp"})
    llm, sess, v = _build(None)
    ctxs = _to_follow_up(llm, sess, v, say)
    _assert_follow_up_default(sess.ask("Why?")["reply"], ctxs, CAT.R_SLOT_NAME)


# ---------------------------------------------------------------- F1: any error inside choice_record
ERRORS = [RuntimeError(SECRET), RecursionError(SECRET), TypeError(SECRET), KeyError(SECRET),
          ValueError(SECRET)]


@pytest.mark.parametrize("err", ERRORS, ids=lambda e: type(e).__name__)
def test_error_inside_choice_record_gives_defaults_on_both_paths(err, monkeypatch):
    def boom(*a, **k):
        raise err
    monkeypatch.setattr(G, "choice_record", boom)
    llm, sess, v = _build(None)
    _assert_build_defaults(v, CAT.R_CHOICE_ERROR)
    for p in v["portfolios"].values():
        assert p["versions"][0]["texts"]["explainer"]["note"] == G.P.NOTE_CHOICE_REJECTED
    ctxs = _to_follow_up(llm, sess, v, None)
    r = sess.ask("Why these weights?")["reply"]
    _assert_follow_up_default(r, ctxs, CAT.R_CHOICE_ERROR)
    dump = _dump(sess.view())
    assert SECRET not in dump and "SECRET" not in dump
    assert type(err).__name__ not in _dump(r)


@pytest.mark.parametrize("target", ["parse_choice", "validate_items", "render"])
def test_error_inside_catalogue_functions_gives_defaults(target, monkeypatch):
    def boom(*a, **k):
        raise RecursionError(SECRET)
    if target != "render":
        monkeypatch.setattr(CAT, target, boom)
    else:
        # render is also used by default_text; break it only for the model's choice
        real = CAT.render

        def render(accepted, follow_up):
            if any(sid == "pair_close" for _, sid, _ in accepted) and len(accepted) == 2:
                raise RecursionError(SECRET)
            return real(accepted, follow_up)
        monkeypatch.setattr(CAT, "render", render)
    llm, sess, v = _build(None)
    _assert_build_defaults(v, CAT.R_CHOICE_ERROR)
    assert SECRET not in _dump(v)


def test_write_explanations_never_raises_even_if_defaults_fail(monkeypatch):
    """If the default sentences themselves failed, the fixed last-resort sentence is shown."""
    def boom(*a, **k):
        raise RuntimeError(SECRET)
    _, _, v = _build(None)
    ver = v["portfolios"]["hrp"]["versions"][0]
    job = (G.P.EXPLAINER, G.explainer_facts(ver, "hrp"), None, {"hrp": G.explainer_context(ver, "hrp")}, "hrp")
    monkeypatch.setattr(G, "choice_record", boom)
    monkeypatch.setattr(G, "default_text", boom)
    for llm in (None, FakeLLM()):
        out = G.write_explanations(llm, [job])
        assert len(out) == 1 and out[0]["text"] == G.SAFE_LAST_RESORT
        assert SECRET not in _dump(out)


# ---------------------------------------------------------------- F2: "the funds in this portfolio"
F2_TICKERS, F2_DATE = ["DBC", "SPY", "TLT", "GLD"], "2006-06-30"
F2_SAY = j({"id": "tree_groups", "slots": []}, {"id": "equal_weights", "slots": []},
           {"id": "method_equal_weight", "slots": []}, {"id": "table_figures", "slots": []})
F2_IDS = ("tree_groups", "equal_weights", "method_equal_weight")


def test_catalogue_never_says_chosen_funds():
    for sid, e in CAT.CATALOGUE.items():
        assert "chosen fund" not in e["text"].lower(), sid
    for sid in F2_IDS:
        assert "the funds in this portfolio" in CAT.CATALOGUE[sid]["text"].lower(), sid
    assert "chosen fund" not in G.P.EXPLAINER.lower() + G.P.EXPLAINER_ANSWER.lower()


@pytest.mark.parametrize("use_llm", [False, True], ids=["no_llm", "fake_llm"])
def test_excluded_etf_text_says_funds_in_this_portfolio(use_llm):
    llm = FakeLLM(say=F2_SAY) if use_llm else False
    v = G.PortfolioSession(llm=llm).start("build", F2_TICKERS, F2_DATE, LIMIT)
    ver = v["portfolios"]["equal_weight"]["versions"][0]
    used = ver["tools"]["weights"]["tickers_used"]
    assert "DBC" not in used and set(used) == {"SPY", "TLT", "GLD"}
    t = ver["texts"]["explainer"]
    assert "the funds in this portfolio" in t["text"].lower()
    if use_llm:
        assert t["source"] == "llm_choice"
        assert t["text"] == CAT.render([("equal_weight", s, ()) for s in F2_IDS + ("table_figures",)], False)
    ctxs = {"equal_weight": G.explainer_context(ver, "equal_weight")}
    assert G.rendered_check(t["text"], ctxs)["ok"]
    assert "chosen funds" not in _dump(v).lower()
    _texts_have_no_digit(v)


def test_excluded_etf_follow_up_says_funds_in_this_portfolio():
    say = j({"id": "tree_groups", "slots": [], "portfolio": "equal_weight"},
            {"id": "equal_weights", "slots": [], "portfolio": "equal_weight"},
            {"id": "method_equal_weight", "slots": [], "portfolio": "equal_weight"})
    llm = FakeLLM()
    sess = G.PortfolioSession(llm=llm)
    v = sess.start("build", F2_TICKERS, F2_DATE, LIMIT)
    ctxs = _to_follow_up(llm, sess, v, say)
    r = sess.ask("Why equal weights?")["reply"]
    assert r["source"] == "llm_choice"
    assert r["text"].lower().count("the funds in this portfolio") == 3
    assert "chosen funds" not in r["text"]
    assert G.rendered_check(r["text"], ctxs)["ok"]
    _texts_have_no_digit(r)
