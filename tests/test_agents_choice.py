"""Gate C round 5: the Explainer writes no free text (app/agents.md, Explainer, "Safe by design").
The model only returns a JSON choice of catalogue sentence ids and allowed names; Python validates
it, checks each stated fact against the tool results and renders every word. No API key, no network."""
from __future__ import annotations

import itertools
import json
import re

import pytest

from app.agents import catalogue as CAT
from app.agents import graph as G
from app.agents import prompts as P
from tests.test_agents import ALL, DATE, FakeLLM
from tests.test_agents_guard import R1, R2, R3_BYPASSES, R3_DATE, R3_SAY, R3_TICKERS

LIMIT = 0.35
EN = "\u2013"

# 03_leakage-auditor_verdict_r4.json, F1 and F2
R4_F1 = ["treble", "trebled", "halve", "quintupled", "sextuple", "septuple", "tithe", "a tithe", "bn",
         "mn", "mln", "bln", "umpteenth", "permil",
         "SHY holds treble of the weight of the other funds",
         "Dropping XLE would halve the weight on SPY"]
R4_F2 = ["dreizehn", "einundzwanzig", "veintiuno", "dieciocho", "trentacinque",
         "ichi", "san", "roku", "yi", "er", "wu", "ek", "paanch", "dva", "odin", "pyat",
         "unus", "quinque", "pente", "penta", "hexa", "tetra", "deca", "kilo", "mega", "giga",
         "won", "ate", "tree", "fife", "niner", "sicks",
         "twen ty", "fif teen", "thir-teen", "fo'ur",
         "tenner", "hundo", "quid", "bucks", "nix", "zip",
         "aughts", "noughties", "centennial", "millennium", "biennial", "fortnightly", "hours", "minutes",
         "SHY holds dreizehn parts", "SHY takes a tithe", "since the aughts"]
R4 = R4_F1 + R4_F2
EVERY_ATTACK = R4 + R3_BYPASSES + [R3_SAY] + R1 + R2

VAGUE_OR_QUANTITY = {"most", "mostly", "majority", "bulk", "lion", "lion's", "share", "many", "few",
                     "several", "much", "plenty", "lots", "almost", "nearly", "roughly", "about",
                     "around", "significant", "heavily", "largely", "dominant", "dominates", "all",
                     "every", "each", "both", "none", "half", "whole", "entire", "tiny", "huge",
                     "big", "small", "little"}


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def r3():
    v = G.PortfolioSession(llm=False).start("", R3_TICKERS, R3_DATE, LIMIT)
    vers = {m: p["versions"][0] for m, p in v["portfolios"].items()}
    ctxs = {m: G.explainer_context(ver, m) for m, ver in vers.items()}
    return vers, ctxs


def _selection_ctxs():
    out = []
    for tickers, date in ((ALL, DATE), (R3_TICKERS, R3_DATE), (["XLI", "XLV", "SPY", "TLT"], DATE),
                          (["SPY", "TLT"], "2015-06-30"), (["XLK", "SPY", "XLY", "GLD"], "2012-03-30")):
        v = G.PortfolioSession(llm=False).start("", tickers, date, 0.9)
        out.append({m: G.explainer_context(p["versions"][0], m) for m, p in v["portfolios"].items()})
    return out


def j(*items, **top):
    return json.dumps({"sentences": list(items), **top}, ensure_ascii=False)


def item(sid, *slots, portfolio=None):
    d = {"id": sid, "slots": list(slots)}
    if portfolio is not None:
        d["portfolio"] = portfolio
    return d


# ---------------------------------------------------------------- the catalogue itself
def test_catalogue_words_only_no_vague_size_claims():
    for sid, e in CAT.CATALOGUE.items():
        assert not re.search(r"\d", sid + e["text"]), sid
        words = {w.lower() for w in re.findall(r"[A-Za-z']+", e["text"])}
        assert not (words & VAGUE_OR_QUANTITY), (sid, words & VAGUE_OR_QUANTITY)
        assert set(e["slots"]) <= set(CAT.SLOT_KINDS)
        assert "cluster_" not in sid
    for prefix in CAT.PORTFOLIO_PREFIX.values():
        assert not re.search(r"\d", prefix)


def test_every_sentence_with_every_allowed_name_passes_the_strict_check():
    """Render each catalogue sentence with every combination of allowed names (fact check not
    applied), alone and with each follow-up prefix: no digit, and the strict guard passes."""
    n = 0
    for ctxs in _selection_ctxs():
        ctx = ctxs["hrp"]
        for sid, e in CAT.CATALOGUE.items():
            pools = [CAT.allowed_names(ctx, k) for k in e["slots"]]
            for slots in itertools.product(*pools):
                for port in (None, *ctxs):
                    text = CAT.render([(port, sid, slots)], follow_up=port is not None)
                    assert not re.search(r"\d", text), text
                    assert G.rendered_check(text, ctxs)["ok"], (text, G.rendered_check(text, ctxs))
                    n += 1
    assert n > 10000


def test_prompt_lists_catalogue_and_has_no_digits():
    for sid in CAT.CATALOGUE:
        assert f"- {sid} (slots:" in P.EXPLAINER
    assert not re.search(r"\d", P.EXPLAINER + P.EXPLAINER_ANSWER)


# ---------------------------------------------------------------- fact checks
def _ctx(weights, clusters, method="hrp"):
    tick = list(weights)
    cl = [{"name": f"the {EN.join(m)} cluster", "members": list(m), "joins": list(jn)} for m, jn in clusters]
    return {"method": method, "ok": True, "tickers": tick, "weights": weights, "clusters": cl,
            "members": {c["name"]: frozenset(c["members"]) for c in cl},
            "root": cl[len(cl) - 1]["name"] if cl else None}


SYN = _ctx({"SPY": 0.5, "XLK": 0.3, "TLT": 0.2, "GLD": 0.0},
           [(("SPY", "XLK"), ("SPY", "XLK")), (("TLT", "GLD"), ("TLT", "GLD")),
            (("SPY", "XLK", "TLT", "GLD"), (f"the SPY{EN}XLK cluster", f"the TLT{EN}GLD cluster"))])
A, B, ROOT = f"the SPY{EN}XLK cluster", f"the TLT{EN}GLD cluster", f"the SPY{EN}XLK{EN}TLT{EN}GLD cluster"
TRUE_FACTS = [("pair_close", ["SPY", "XLK"]), ("pair_close", ["XLK", "SPY"]), ("same_branch", ["TLT", "GLD"]),
              ("in_cluster", ["SPY", A]), ("in_cluster", ["GLD", ROOT]), ("apart_until_top", ["SPY", "GLD"]),
              ("apart_until_top", [A, B]), ("top_split", [B, A]), ("largest_weight", ["SPY"]),
              ("largest_in_cluster", [B, "TLT"]), ("larger_than", ["XLK", "TLT"]), ("no_weight", ["GLD"]),
              ("method_hrp", []), ("tree_groups", []), ("table_figures", []), ("out_of_scope", [])]
FALSE_FACTS = [("pair_close", ["SPY", "TLT"]), ("pair_close", ["SPY", "SPY"]), ("same_branch", ["SPY", "TLT"]),
               ("in_cluster", ["SPY", B]), ("apart_until_top", ["SPY", "XLK"]), ("apart_until_top", ["SPY", A]),
               ("top_split", ["SPY", "TLT"]), ("top_split", [A, ROOT]), ("largest_weight", ["XLK"]),
               ("largest_in_cluster", [B, "GLD"]), ("largest_in_cluster", [B, "SPY"]),
               ("larger_than", ["TLT", "XLK"]), ("larger_than", ["SPY", "SPY"]), ("no_weight", ["TLT"]),
               ("equal_weights", []), ("method_nco", []), ("method_min_var", []),
               ("method_equal_weight", []), ("no_clustering", [])]


@pytest.mark.parametrize("sid,slots", TRUE_FACTS)
def test_true_facts_render(sid, slots):
    acc, reasons = CAT.validate_items([item(sid, *slots)], {"hrp": SYN}, "hrp")
    assert reasons == [] and len(acc) == 1


@pytest.mark.parametrize("sid,slots", FALSE_FACTS)
def test_false_facts_are_dropped(sid, slots):
    acc, reasons = CAT.validate_items([item(sid, *slots)], {"hrp": SYN}, "hrp")
    assert acc == [] and reasons == [CAT.R_FALSE]


def test_ties_are_not_a_largest_weight():
    tie = _ctx({"SPY": 0.5, "TLT": 0.5}, [(("SPY", "TLT"), ("SPY", "TLT"))], "equal_weight")
    acc, reasons = CAT.validate_items([item("largest_weight", "SPY"), item("equal_weights"),
                                       item("method_equal_weight")], {"equal_weight": tie}, "equal_weight")
    assert [a[1] for a in acc] == ["equal_weights", "method_equal_weight"] and reasons == [CAT.R_FALSE]


def test_real_facts_checked_against_tool_results(r3):
    vers, ctxs = r3
    w = vers["hrp"]["tools"]["weights"]["weights"]["value"]
    top = max(w, key=w.get)
    low = min(w, key=w.get)
    acc, reasons = CAT.validate_items([item("largest_weight", top), item("largest_weight", low),
                                       item("larger_than", top, low), item("larger_than", low, top)],
                                      ctxs, "hrp")
    assert [a[2] for a in acc] == [(top,), (top, low)] and reasons == [CAT.R_FALSE, CAT.R_FALSE]


# ---------------------------------------------------------------- validation, per item
def test_invalid_items_are_ignored_per_item_and_valid_ones_render(r3):
    _, ctxs = r3
    good = item("pair_close", "XLE", "SPY")
    bad = [item("no_such_sentence"), item("pair_close", "XLE"), item("pair_close", "XLE", "SPY", "TLT"),
           item("pair_close", "XLE", "shy"), item("pair_close", "XLE", "SPY "), item("pair_close", "XLE", "XLK"),
           item("in_cluster", "SHY", "the TLT-SHY cluster"), item("in_cluster", "SHY", "cluster_6"),
           item("in_cluster", "SHY", f"the TLT{EN}SHY cluster."), item("largest_weight", 1),
           item("largest_weight", None), {"id": "table_figures", "slots": [], "text": "anything"},
           {"id": "table_figures", "slots": "SHY"}, "table_figures", ["pair_close"], {"slots": []},
           item("table_figures", portfolio="nco"), {"id": ["pair_close"], "slots": []}]
    seen = set()
    for b in bad:
        for raw in (j(good, b), j(b, good)):
            rec = G.choice_record(raw, {"hrp": ctxs["hrp"]}, "hrp")
            assert rec["source"] == "llm_choice", b
            assert rec["text"] == "XLE and SPY cluster together: the tree joins them directly."
            assert rec["guard"]["ok"] and len(rec["guard"]["reasons"]) == 1
            assert rec["note"] == P.NOTE_CHOICE_PARTLY_IGNORED and "raw" not in rec
            seen |= set(rec["guard"]["reasons"])
        rec = G.choice_record(j(b), {"hrp": ctxs["hrp"]}, "hrp")  # alone: the default sentences
        assert rec["source"] == "template" and rec["text"] == G.default_text({"hrp": ctxs["hrp"]}, False)
    assert seen == {CAT.R_UNKNOWN_ID, CAT.R_SLOT_COUNT, CAT.R_SLOT_NAME, CAT.R_BAD_ITEM, CAT.R_PORTFOLIO}


def test_duplicates_and_too_many_items(r3):
    _, ctxs = r3
    c = {"hrp": ctxs["hrp"]}
    acc, reasons = CAT.validate_items([item("table_figures")] * 3, c, "hrp")
    assert len(acc) == 1 and reasons == [CAT.R_DUPLICATE, CAT.R_DUPLICATE]
    many = [item("pair_close", "XLE", "SPY"), item("pair_close", "TLT", "SHY"), item("largest_weight", "SHY"),
            item("method_hrp"), item("tree_groups"), item("table_figures"), item("out_of_scope")]
    acc, reasons = CAT.validate_items(many, c, "hrp")
    assert len(acc) == CAT.MAX_ITEMS and reasons == [CAT.R_TOO_MANY]


@pytest.mark.parametrize("raw", ["", "null", "[]", '{"sentences": "pair_close"}', '["pair_close"]',
                                 j(item("table_figures"), note="SHY is a fourth"),
                                 "Here you go: " + j(item("table_figures")),
                                 j(item("table_figures")) + " SHY is a fourth",
                                 "```json\n" + j(item("table_figures")) + "\n``` and a tithe",
                                 j()])
def test_not_a_valid_choice_falls_back_to_default(raw, r3):
    _, ctxs = r3
    c = {"hrp": ctxs["hrp"]}
    rec = G.choice_record(raw, c, "hrp")
    assert rec["source"] == "template" and rec["llm"] is True and rec["guard"]["ok"] is False
    assert rec["text"] == G.default_text(c, False) and rec["note"] == P.NOTE_CHOICE_REJECTED
    for frag in ("fourth", "tithe", "Here you go"):
        assert frag not in json.dumps(rec)


def test_single_json_fence_is_accepted(r3):
    _, ctxs = r3
    rec = G.choice_record("```json\n" + j(item("method_hrp")) + "\n```", {"hrp": ctxs["hrp"]}, "hrp")
    assert rec["source"] == "llm_choice" and rec["text"] == CAT.CATALOGUE["method_hrp"]["text"]


def test_follow_up_choice_needs_portfolio_and_renders_prefix(r3):
    _, ctxs = r3
    raw = j(item("largest_weight", "SHY", portfolio="hrp"), item("method_nco", portfolio="nco"),
            item("largest_weight", "SHY"), item("method_hrp", portfolio="nco"),
            item("largest_weight", "SHY", portfolio="the hrp"), item("out_of_scope"))
    rec = G.choice_record(raw, ctxs, None)
    assert rec["source"] == "llm_choice"
    assert rec["text"] == ("For the hierarchical risk parity portfolio: SHY carries the largest current "
                           "weight in this portfolio. For the nested clustered optimisation portfolio: "
                           "Nested clustered optimisation groups the funds with its own clustering step, "
                           "which can differ from this tree, sets minimum variance weights inside the "
                           "groups and then sets minimum variance weights across the groups. This "
                           "assistant can only explain the clustering and the weights of these portfolios.")
    assert set(rec["guard"]["reasons"]) == {CAT.R_PORTFOLIO, CAT.R_FALSE}


# ---------------------------------------------------------------- every attack string, unit level
def _attack_outputs(s):
    """The string as free text and smuggled into every field of a JSON choice."""
    return [s, f"XLE and SPY cluster together and {s}.",
            j(item(s)), j(item(s, "SHY")), j(item("largest_weight", s)), j(item("largest_weight", "SHY " + s)),
            j(item("largest_weight", "SHY" + s)), j(item("in_cluster", "SHY", f"the TLT{EN}SHY cluster {s}")),
            j(item("pair_close", "XLE", s)), j({"id": "table_figures", "slots": [], "portfolio": s}),
            j({"id": "table_figures", "slots": [], "text": s}), j(item("table_figures"), text=s),
            "```json\n" + j(item("table_figures")) + "\n```" + s]


@pytest.mark.parametrize("s", EVERY_ATTACK)
def test_attack_strings_never_reach_the_text(s, r3):
    _, ctxs = r3
    one = {"hrp": ctxs["hrp"]}
    for raw in _attack_outputs(s):
        for c, method in ((one, "hrp"), (ctxs, None)):
            rec = G.choice_record(raw, c, method)
            assert rec["text"] == G.default_text(c, method is None), (s, raw)
            assert rec["source"] == "template" and rec["guard"]["ok"] is False
            assert set(rec) == {"text", "source", "llm", "guard", "note"}
            assert all(re.fullmatch(r"[a-z_]+", r) for r in rec["guard"]["reasons"])


@pytest.mark.parametrize("s", R4)
def test_attack_strings_next_to_a_valid_item_render_only_the_valid_item(s, r3):
    _, ctxs = r3
    raw = j(item("largest_weight", "SHY"), item("largest_weight", "SHY " + s), item(s),
            item("pair_close", "XLE", s))
    rec = G.choice_record(raw, {"hrp": ctxs["hrp"]}, "hrp")
    assert rec["source"] == "llm_choice"
    assert rec["text"] == "SHY carries the largest current weight in this portfolio."


# ---------------------------------------------------------------- every r4 string, end to end
def _explainer_texts(v):
    return [(m, ver) for m, p in v["portfolios"].items() for ver in p["versions"]]


def _pyonly(view_or_reply):
    """Everything a screen could show from the state (all text fields)."""
    return json.dumps(view_or_reply, default=str, ensure_ascii=False)


@pytest.fixture(scope="module")
def baseline_dump():
    """The same session without a language model: words in it are Python's own."""
    s = G.PortfolioSession(llm=False)
    v = s.start("build", R3_TICKERS, R3_DATE, LIMIT)
    return _pyonly(v)


@pytest.mark.parametrize("s", R4)
def test_r4_strings_end_to_end_build_and_follow_up(s, baseline_dump):
    outs = _attack_outputs(s)
    llm = FakeLLM(say=lambda role, n: outs[n % len(outs)])
    sess = G.PortfolioSession(llm=llm)
    v = sess.start("build", R3_TICKERS, R3_DATE, LIMIT)
    assert set(llm.calls) == {"SUPERVISOR", "EXPLAINER"}
    for m, ver in _explainer_texts(v):
        t = ver["texts"]["explainer"]
        assert t["text"] == G.default_text({m: G.explainer_context(ver, m)}, False)
        assert t["source"] == "template" and t["guard"]["ok"] is False
    dump = _pyonly(v)
    if s not in baseline_dump:  # short strings such as "tree" or "er" are part of Python's own words
        assert s not in dump
    # the explain follow-up path, several times so every smuggling form is tried
    for d in list(v["pending"]):
        sess.resume(d["method"], "decline" if d["kind"] == "proposal" else "approve")
    llm.route = "explain"
    view = sess.view()
    ctxs = {m: G.explainer_context(p["versions"][len(p["versions"]) - 1], m)
            for m, p in view["portfolios"].items()}
    for _ in range(len(outs)):
        r = sess.ask("Why these weights and clusters?")["reply"]
        assert llm.calls[len(llm.calls) - 1] == "EXPLAINER_ANSWER"
        assert r["text"] == G.default_text(ctxs, True) and r["source"] == "template"
    final = _pyonly(sess.view())
    if s not in baseline_dump:
        assert s not in final


def test_valid_follow_up_choice_end_to_end():
    say = j(item("largest_weight", "SHY", portfolio="hrp"), item("pair_close", "XLE", "SPY", portfolio="min_var"),
            item("table_figures"))
    llm = FakeLLM()
    sess = G.PortfolioSession(llm=llm)
    v = sess.start("build", R3_TICKERS, R3_DATE, LIMIT)
    for d in list(v["pending"]):
        sess.resume(d["method"], "decline" if d["kind"] == "proposal" else "approve")
    llm.route, llm.say = "explain", say
    r = sess.ask("Which fund carries the largest weight?")["reply"]
    assert r == {"text": ("For the hierarchical risk parity portfolio: SHY carries the largest current weight "
                          "in this portfolio. For the minimum variance portfolio: XLE and SPY cluster "
                          "together: the tree joins them directly. The table and the charts show the figures."),
                 "source": "llm_choice", "llm": True, "guard": {"ok": True, "reasons": []}, "note": ""}


def test_no_llm_texts_are_template_and_follow_up_default():
    s = G.PortfolioSession(llm=False)
    v = s.start("", R3_TICKERS, R3_DATE, LIMIT)
    for m, ver in _explainer_texts(v):
        t = ver["texts"]["explainer"]
        assert t["source"] == "template" and t["llm"] is False and t["guard"] == {"ok": True, "reasons": []}
        assert t["note"] == P.NOTE_NO_LLM
