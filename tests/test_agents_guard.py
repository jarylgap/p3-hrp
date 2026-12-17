"""Gate C round 5: the strict guard (app/agents/guard.py) is now defence in depth only. The Explainer
writes no free text: the model chooses fixed catalogue sentences and names, Python renders every word
(tests/test_agents_choice.py). These tests keep the guard's unit checks (rounds 1 to 3 strings), check
that Python-rendered Explainer text always passes it, keep the prompt-facts checks, and run the r3
strings end to end through the new design. No API key, no network."""
from __future__ import annotations

import json
import re

import pytest

from app.agents import graph as G
from app.agents import prompts as P
from app.agents import templates as TPL
from app.agents.guard import explainer_guard
from src.data import TICKERS
from tests.test_agents import ALL, DATE, INVENTED, FakeLLM

R3_TICKERS = ["XLE", "SHY", "TLT", "GLD", "SPY"]
R3_DATE = "2020-06-30"
R3_SAY = ("SHY holds a fourth of the portfolio and the crisis loss was threefold that of the "
          "other replay.")

# every bypass in 03_leakage-auditor_verdict_r3.json, plus the "fact year as an amount" note
R3_BYPASSES = ["a fourth", "fourths", "twofold", "threefold", "tenfold", "hundredfold", "thirtyfour",
               "twentytwo", "fortyfive", "xxxiv", "mmviii", "nil", "nought", "naught",
               "veinte por ciento", "zwanzig Prozent", "trente pour cent", "a couple", "a pair",
               "a trio", "a score", "fourscore", "a handful", "weights 2020", "lost 2009 dollars"]
# rounds 1 and 2 (previously in test_agents.py), now checked by the Explainer guard
R1 = ["lost 30% in 2008 and recovered 12% by April; SHY alone fell 31%", "SHY's weight is about 22%",
      "Drawdown 0.34%", "SHY weight 0.9%", f"SHY has a weight of {INVENTED}%.", "SHY has 89.86%.",
      "SHY 0.8986", "effective N 1.2", "SHY is 3x IEF", "S&P 500 style", "a weight of ninety percent",
      "five bp of costs", "1/N"]
R2 = ["SHY's weight is \u2070\u00b7\u00b3\u2074 and the portfolio lost thirty pct, roughly half; "
      "XLE holds \u00bd and SHY \u2473 hundredths.",
      "\u00be", "\u00b2\u2044\u2085", "\u2462", "\u216b", "thirty pct", "fell by thirty points",
      "twenty-two hundredths", "weight is forty", "a fall of thirty", "roughly half",
      "about a third", "dropped by one-third", "two thousand eight", "XXXIV hundredths", "MMVIII",
      "SHY weight 2020 thousandths", "\uff12\uff10\uff10\uff18 crisis", "\u2473\u2473", "\u4e09 ETFs",
      "\u0663 ETFs", "\u217b", "SHY holds 2020 bp", "the 2008 pct drop", "weights doubled", "XLIV",
      "twice as large", "a dozen ETFs", "an eighth of it", "the twenties", "1.5\u2030", "two clusters",
      "cluster 20 groups SPY", "the 252-day window"]
# dates and years are not needed by the Explainer: none is allowed, even one in the tool results
NO_DATES = ["in 2008", "as of 2025-12-31", "As of 2025-12-31 these are current weights",
            "the March sell-off", "over the past year", "during the crisis days"]
MORE = ["a quarter of the weight", "the first cluster", "half of it", "once again", "both bond funds",
        "single fund", "zero weight", "a hundred", "sixtyish", "eighth", "ninety", "nineteen",
        "the gold fund is tops by a mile, i.e. large",  # "i" is a Roman numeral
        "per cent", "basis points", "cinquanta per cento", "dois por cento", "sei", "mix of funds",
        "a brace of funds", "twain", "umpteen", "a zillion", "sesquicentennial", "unity", "tien procent",
        "k of it", "n funds", "x times", "a gross", "a fifth", "one-and-a-half", "t-w-o"]
FOREIGN = ["XLE y SPY forman un grupo y TLT con SHY forman otro grupo distinto",
           "XLE et SPY sont ensemble dans le groupe des actions avec les autres",
           "XLE und SPY sind in der gleichen Gruppe, nicht mit TLT und SHY",
           "XLE e SPY sono nello stesso gruppo, non con TLT",
           "XLE \u00e9 parecido com SPY"]
IDENTIFIERS = ["HRP gives SHY most of the weight", "the ETFs XLE and SPY move together",
               "cluster_6 holds SPY", "XLK and SPY move together",  # XLK was not chosen
               "the XLE\u2013TLT cluster is tight",  # not a real cluster
               "the gold fund GLD and IEF move together", "iShares funds", "xli is large",
               "XLI and XLV are close"]  # neither chosen here


def r3_names():
    v = G.PortfolioSession(llm=False).start("", R3_TICKERS, R3_DATE, 0.35)
    ver = v["portfolios"]["hrp"]["versions"][0]
    return G.explainer_facts(ver, "hrp")


@pytest.fixture(scope="module")
def r3_facts():
    return r3_names()


def wrap(fragment: str) -> str:
    """Put a fragment inside otherwise clean English, so only the fragment can fail."""
    return f"The funds SPY and XLE cluster together and {fragment} in the tree of the chosen funds."


def guard(text, facts):
    """The strict guard with the tickers and cluster members of one portfolio's facts."""
    return explainer_guard(text, facts.get("chosen_tickers") or [],
                           [c["members"] for c in facts.get("clusters_from_tightest_to_loosest") or []])


# ---------------------------------------------------------------- guard unit tests
@pytest.mark.parametrize("fragment", R3_BYPASSES)
def test_guard_rejects_every_r3_bypass(fragment, r3_facts):
    assert guard(wrap(fragment), r3_facts)["ok"] is False, fragment
    assert guard(fragment, r3_facts)["ok"] is False, fragment


@pytest.mark.parametrize("text", R1 + R2 + NO_DATES + MORE)
def test_guard_rejects_r1_r2_numbers_dates_and_quantity_words(text, r3_facts):
    assert guard(wrap(text), r3_facts)["ok"] is False, text


@pytest.mark.parametrize("text", FOREIGN)
def test_guard_rejects_non_english_prose(text, r3_facts):
    g = guard(text, r3_facts)
    assert g["ok"] is False and ({"not_english", "character_not_allowed", "quantity_word"} & set(g["reasons"]))


@pytest.mark.parametrize("text", IDENTIFIERS)
def test_guard_rejects_unknown_identifiers_and_cluster_names(text, r3_facts):
    assert guard(wrap(text), r3_facts)["ok"] is False, text


CLEAN = [
    "XLE and SPY cluster together, while TLT and SHY sit close to each other on the bond side of the "
    "tree; hierarchical risk parity therefore gives the calm bond funds most of the current weight, "
    "and the volatile equity funds receive smaller weights.",
    "The single-linkage tree puts the XLE\u2013SPY cluster apart from the GLD\u2013TLT\u2013SHY cluster, so "
    "the method splits the current weights between these groups before it looks inside each of them. "
    "SHY carries the largest current weight because it is the calmest fund in its group.",
]


@pytest.mark.parametrize("text", CLEAN)
def test_guard_passes_clean_english_with_allowed_names(text, r3_facts):
    assert guard(text, r3_facts) == {"ok": True, "reasons": [], "flagged": []}


def test_roman_tickers_allowed_only_in_uppercase_and_only_when_chosen():
    roman_tickers = {t for t in TICKERS if re.match(r"^M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$", t)}
    assert roman_tickers == {"XLI", "XLV"}
    ok = "XLI and XLV cluster together and the method treats them as a group of funds."
    assert explainer_guard(ok, ["XLI", "XLV", "SPY"], [["XLI", "XLV"]])["ok"]
    assert explainer_guard(ok, ["SPY", "XLV"], [])["ok"] is False  # XLI not chosen
    low = "xli and xlv cluster together and the method treats them as a group of funds."
    assert explainer_guard(low, ["XLI", "XLV"], [["XLI", "XLV"]])["reasons"] == ["roman_numeral"]


def test_default_sentences_pass_the_guard_for_several_selections():
    for tickers, date in ((ALL, DATE), (R3_TICKERS, R3_DATE), (["XLI", "XLV", "SPY", "TLT"], DATE),
                          (["SPY", "TLT"], "2015-06-30")):
        v = G.PortfolioSession(llm=False).start("", tickers, date, 0.9)
        ctxs = {}
        for m, p in v["portfolios"].items():
            ver = p["versions"][0]
            ctxs[m] = G.explainer_context(ver, m)
            tpl = G.default_text({m: ctxs[m]}, False)
            assert tpl != G.SAFE_LAST_RESORT, (tickers, m)  # the defaults themselves passed
            assert G.rendered_check(tpl, {m: ctxs[m]})["ok"], (tickers, m, tpl)
            assert tpl == ver["texts"]["explainer"]["text"]
            assert not re.search(r"\d|cluster_", tpl)
        both = G.default_text(ctxs, True)  # follow-up default over every portfolio
        assert both != G.SAFE_LAST_RESORT and G.rendered_check(both, ctxs)["ok"]


# ---------------------------------------------------------------- Explainer prompt facts
FACT_KEYS = {"method", "chosen_tickers", "leaf_order", "clusters_from_tightest_to_loosest",
             "all_weights_equal", "largest_weight_ticker", "tickers_by_weight_largest_first",
             "tickers_without_weight"}


def _facts_bodies(llm):
    out = []
    for role, body in llm.bodies:
        if role in ("EXPLAINER", "EXPLAINER_ANSWER"):
            out.append(body.split("\n", 1)[1].split("\n\nQUESTION:")[0])
    return out


def test_no_digit_or_cluster_id_reaches_the_explainer_prompt():
    llm = FakeLLM()
    s = G.PortfolioSession(llm=llm)
    s.start("Build portfolios", ALL, DATE, 0.5)
    s.resume("hrp", "agree")  # a rebuild runs the Explainer again
    for d in list(s.view()["pending"]):
        s.resume(d["method"], "decline" if d["kind"] == "proposal" else "approve")
    llm.route = "explain"
    s.ask("Why does it put most weight on SHY?")
    bodies = _facts_bodies(llm)
    assert len(bodies) >= 6
    for b in bodies:
        assert not re.search(r"\d", b), b[:300]
        assert "cluster_" not in b and "\\u" not in b
        facts = json.loads(b)
        blocks = [facts] if "chosen_tickers" in facts else list(facts.values())
        for blk in blocks:  # names and orderings only: no weights, correlations, distances, dates
            assert set(blk) <= FACT_KEYS, set(blk) - FACT_KEYS
    # the explainer prompt itself has no digits either
    assert not re.search(r"\d", P.EXPLAINER + P.EXPLAINER_ANSWER)


def test_has_digit_detects_numbers_and_cluster_ids():
    assert G.has_digit({"a": "cluster_x"}) and G.has_digit({"a": 0.5}) and G.has_digit({"x\u00b2": "y"})
    assert not G.has_digit({"name": "the XLK\u2013SPY cluster", "flag": True})


def test_facts_with_digits_never_reach_the_llm():
    llm = FakeLLM()
    v = G.PortfolioSession(llm=False).start("", R3_TICKERS, R3_DATE, 0.35)
    ctx = {"hrp": G.explainer_context(v["portfolios"]["hrp"]["versions"][0], "hrp")}
    out = G.write_explanations(llm, [(P.EXPLAINER, {"chosen_tickers": ["SPY"], "x": 1}, None, ctx, "hrp")])
    assert out[0]["text"] == G.default_text(ctx, False) and out[0]["source"] == "template" and llm.calls == []


# ---------------------------------------------------------------- full graph
def _all_texts(v):
    out = []
    for p in v["portfolios"].values():
        for ver in p["versions"]:
            out += [(k, ver, ver["texts"][k]) for k in ("stress", "explainer", "risk") if k in ver["texts"]]
        if p["proposal"]:
            out.append(("proposal", None, p["proposal"]["text"]))
    return out


def _default(vv):
    m = vv["tools"]["weights"]["tool"]
    return G.default_text({m: G.explainer_context(vv, m)}, False)


def test_r3_end_to_end_texts_are_templates_and_llm_text_never_kept():
    llm = FakeLLM(say=R3_SAY)
    s = G.PortfolioSession(llm=llm)
    v = s.start("build", R3_TICKERS, R3_DATE, 0.35)
    assert set(llm.calls) == {"SUPERVISOR", "EXPLAINER"}  # no LLM call for stress, risk, proposal
    hrp = v["portfolios"]["hrp"]
    assert hrp["status"] == "vetoed" and hrp["proposal"]["drop"] == "SHY"
    ver = hrp["versions"][0]
    assert ver["texts"]["stress"] == TPL.text_record(TPL.stress_text(ver, "hrp"))
    assert ver["texts"]["risk"]["source"] == "template" and "vetoed" in ver["texts"]["risk"]["text"]
    assert hrp["proposal"]["text"]["source"] == "template" and "Drop SHY" in hrp["proposal"]["text"]["text"]
    texts = _all_texts(v)
    assert len(texts) >= 12
    for kind, vv, t in texts:
        assert R3_SAY not in t["text"] and "fourth" not in t["text"] and "threefold" not in t["text"]
        if kind == "explainer":
            assert t["text"] == _default(vv) and t["source"] == "template"
            assert t["llm"] is True and t["guard"] == {"ok": False, "reasons": ["not_a_json_choice"]}
        else:
            assert t["source"] == "template" and t["llm"] is False
    # the model's output is not kept anywhere in the state the app receives
    dump = json.dumps(v, default=str)
    assert R3_SAY not in dump and "threefold" not in dump and "a fourth" not in dump
    # stress answer: a template; the explain answer: the default sentences
    for d in list(v["pending"]):
        s.resume(d["method"], "decline" if d["kind"] == "proposal" else "approve")
    llm.route = "stress"
    r = s.ask("How did these weights do in the 2020 crisis?")["reply"]
    assert r["source"] == "template" and r["llm"] is False and "illustrative replay" in r["text"]
    assert llm.calls[len(llm.calls) - 1] == "SUPERVISOR"  # nothing else was asked of the LLM
    llm.route = "explain"
    r = s.ask("Why these weights?")["reply"]
    assert r["source"] == "template" and r["guard"]["ok"] is False and R3_SAY not in r["text"]
    assert r["text"].startswith("For the hierarchical risk parity portfolio: ")
    assert R3_SAY not in json.dumps(s.view(), default=str)


def _modes(fragment):
    """The fragment as raw prose, as a sentence id, as a slot value and glued to a real name."""
    return [wrap(fragment),
            json.dumps({"sentences": [{"id": fragment, "slots": []}]}, ensure_ascii=False),
            json.dumps({"sentences": [{"id": "largest_weight", "slots": [fragment]}]}, ensure_ascii=False),
            json.dumps({"sentences": [{"id": "largest_weight", "slots": ["SHY " + fragment]}]},
                       ensure_ascii=False)]


@pytest.mark.parametrize("fragment", R3_BYPASSES)
def test_r3_bypass_full_graph_replaced_by_default(fragment):
    modes = _modes(fragment)
    llm = FakeLLM(say=lambda role, n: modes[n % len(modes)])
    s = G.PortfolioSession(llm=llm)
    v = s.start("build", R3_TICKERS, R3_DATE, 0.35)
    n = 0
    for kind, vv, t in _all_texts(v):
        assert fragment not in t["text"]
        if kind == "explainer":
            assert t["source"] == "template" and t["guard"]["ok"] is False
            assert t["text"] == _default(vv)
            n += 1
    assert n == 4 and llm.n_explainer == 4
    assert fragment not in json.dumps(v, default=str)


def test_valid_choice_is_rendered_by_python_with_source_llm_choice():
    say = json.dumps({"sentences": [{"id": "pair_close", "slots": ["XLE", "SPY"]},
                                    {"id": "largest_weight", "slots": ["SHY"]},
                                    {"id": "table_figures", "slots": []}]})
    v = G.PortfolioSession(llm=FakeLLM(say=say)).start("build", R3_TICKERS, R3_DATE, 0.35)
    expected = ("XLE and SPY cluster together: the tree joins them directly. SHY carries the largest "
                "current weight in this portfolio. The table and the charts show the figures.")
    for m in ("hrp", "nco", "min_var"):  # SHY is the largest weight in these three
        t = v["portfolios"][m]["versions"][0]["texts"]["explainer"]
        assert t == {"text": expected, "source": "llm_choice", "llm": True,
                     "guard": {"ok": True, "reasons": []}, "note": ""}
    # equal weight: no unique largest weight, so that item is dropped as a false fact
    t = v["portfolios"]["equal_weight"]["versions"][0]["texts"]["explainer"]
    assert t["source"] == "llm_choice" and t["guard"]["reasons"] == ["fact_not_true_for_this_data"]
    assert t["text"] == ("XLE and SPY cluster together: the tree joins them directly. The table and the "
                         "charts show the figures.") and t["note"] == P.NOTE_CHOICE_PARTLY_IGNORED


def test_invented_number_replaced_and_not_kept():
    v = G.PortfolioSession(llm=FakeLLM(invent=True)).start("Build portfolios", ALL, DATE, 0.5)
    for p in v["portfolios"].values():
        t = p["versions"][0]["texts"]["explainer"]
        assert t["source"] == "template" and t["guard"]["ok"] is False
        assert t["guard"]["reasons"] == ["slot_not_an_allowed_name"]
    assert INVENTED not in json.dumps(v, default=str)


def test_stress_template_labels_skip_and_no_data():
    v = G.PortfolioSession(llm=False).start("", ["SPY", "TLT", "GLD", "IEF"], "2015-06-30", 0.9)
    t = v["portfolios"]["hrp"]["versions"][0]["texts"]["stress"]["text"]
    assert "illustrative replay (not a backtest)" in t and "not an out-of-sample result" in t
    assert "2020 crisis (2020-02-01 to 2020-04-30): skipped, because the crisis lies after the chosen date" in t
    assert "Tickers with no data in this window: none." in t
    ver = v["portfolios"]["hrp"]["versions"][0]
    cr = ver["tools"]["stress"]["crises"]["gfc_2008"]["cumulative_return"]["value"]
    dd = ver["tools"]["max_drawdown"]["gfc_2008"]["max_drawdown"]["value"]
    assert f"cumulative return {cr:.2%}" in t and f"maximum drawdown {dd:.2%}" in t  # tool values


def test_risk_and_proposal_templates_after_rejection():
    s = G.PortfolioSession(llm=False)
    s.start("", ALL, DATE, 0.5)
    s.resume("nco", "agree")
    v = s.resume("nco", "agree")
    nco = v["portfolios"]["nco"]
    t = nco["versions"][2]["texts"]["risk"]["text"]
    assert nco["status"] == "rejected" and "marked rejected" in t and "sent back 2 times" in t
    p1 = v["portfolios"]["hrp"]["proposal"]["text"]["text"]
    assert "Nothing is rebuilt unless you agree" in p1 and "252-day window, single linkage, no tuning" in p1
