"""Tests for app/tools.py (spec app/agents.md; CLAUDE.md rules 1, 4 and 5). No API key needed."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app import tools
from src.backtest import _estimate, make_config, window_slice
from src.data import TICKERS
from src.portfolio import hrp_order

ROOT = Path(__file__).resolve().parents[1]
END = "2025-12-31"
WEIGHT_TOOLS = ("hrp", "nco", "min_var", "equal_weight")


@pytest.fixture(scope="module")
def rets():
    return tools.load_returns()


def _numbers_have_source(obj, path="") -> list[str]:
    """Paths of numbers that are not inside a {"value", "label", "source"} block."""
    bad = []
    if isinstance(obj, dict):
        if {"value", "label", "source"} <= set(obj):
            return bad
        for k, v in obj.items():
            bad += _numbers_have_source(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += _numbers_have_source(v, f"{path}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        bad.append(path)
    return bad


# ------------------------------------------------------------------ rule 4: reproduce saved weights
@pytest.mark.parametrize("tool", WEIGHT_TOOLS)
def test_reproduces_saved_model_weights_on_2025_12_31(tool):
    cfg = make_config(tools.TOOL_TO_METHOD[tool], "none", 252, "primary")
    manifest = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
    entry = next(e for e in manifest["files"] if e["config_id"] == cfg["config_id"])
    saved = joblib.load(ROOT / "models" / entry["file"])["weights"]
    out = getattr(tools, tool)(list(TICKERS), END)
    assert out["status"] == "ok" and out["label"] == "current weights"
    assert out["config_id"] == cfg["config_id"] and out["date"] == END and not out["date_snapped"]
    assert out["tickers_used"] == TICKERS and out["tickers_excluded"] == []
    got = pd.Series(out["weights"]["value"]).reindex(TICKERS)
    np.testing.assert_allclose(got.to_numpy(), saved.reindex(TICKERS).to_numpy(), rtol=0, atol=1e-12)


# ------------------------------------------------------------------ rule 1: no look-ahead
@pytest.mark.parametrize("tool", WEIGHT_TOOLS)
@pytest.mark.parametrize("date", ["2008-10-15", "2016-06-30"])
def test_no_lookahead_future_returns_replaced_by_noise(rets, tool, date):
    base = tools.compute_weights(tool, TICKERS, date, rets)
    noisy = rets.copy()
    after = noisy.index > pd.Timestamp(date)
    rng = np.random.default_rng(42)
    noisy.loc[after] = rng.normal(0.0, 0.05, size=(int(after.sum()), noisy.shape[1]))
    alt = tools.compute_weights(tool, TICKERS, date, noisy)
    assert alt["weights"]["value"] == base["weights"]["value"]
    assert alt["tickers_excluded"] == base["tickers_excluded"]


def test_dendrogram_no_lookahead(rets):
    date = "2012-03-30"
    base = tools.dendrogram_core(TICKERS, date, rets)
    noisy = rets.copy()
    after = noisy.index > pd.Timestamp(date)
    noisy.loc[after] = np.random.default_rng(42).normal(0.0, 0.05, size=(int(after.sum()), 20))
    alt = tools.dendrogram_core(TICKERS, date, noisy)
    assert alt["linkage"]["value"] == base["linkage"]["value"]


# ------------------------------------------------------------------ subsets and eligibility
@pytest.mark.parametrize("tool", WEIGHT_TOOLS)
def test_subset_weights_only_on_chosen_eligible(tool):
    chosen = ["SPY", "TLT", "GLD", "HYG", "XLE"]
    out = getattr(tools, tool)(chosen, "2008-03-31")
    assert out["status"] == "ok"
    w = out["weights"]["value"]
    assert set(w) == {"SPY", "TLT", "GLD", "XLE"}
    assert all(v >= 0 for v in w.values())
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-10)
    assert [e["ticker"] for e in out["tickers_excluded"]] == ["HYG"]
    assert "fewer than 252" in out["tickers_excluded"][0]["reason"]


def test_hyg_eligible_from_2008_04_10():
    before = tools.hrp(["SPY", "HYG"], "2008-04-09")
    after = tools.hrp(["SPY", "HYG"], "2008-04-10")
    assert before["status"] == "error" and "HYG" in before["message"]
    assert after["status"] == "ok" and after["tickers_used"] == ["SPY", "HYG"]


def test_subset_input_order_and_case_do_not_matter():
    a = tools.hrp(["tlt", "SPY", "gld"], "2015-06-30")
    b = tools.hrp(["GLD", "TLT", "SPY", "SPY"], "2015-06-30")
    assert a["weights"]["value"] == b["weights"]["value"]


def test_nan_inside_window_excludes_ticker(rets):
    r = rets.copy()
    r.loc[pd.Timestamp("2015-03-02"), "GLD"] = np.nan
    out = tools.compute_weights("hrp", ["SPY", "TLT", "GLD"], "2015-06-30", r)
    assert out["tickers_used"] == ["SPY", "TLT"]
    assert "missing return" in out["tickers_excluded"][0]["reason"]


def test_date_snapping():
    out = tools.hrp(["SPY", "TLT"], "2015-07-04")  # Saturday, US holiday weekend
    assert out["status"] == "ok"
    assert out["requested_date"] == "2015-07-04" and out["date"] == "2015-07-02" and out["date_snapped"]
    assert "2015-07-02" in out["date_note"]


@pytest.mark.parametrize("tickers,date,needle", [
    (["SPY", "TLT"], "2004-12-31", "outside the allowed range"),
    (["SPY", "TLT"], "2026-01-02", "outside the allowed range"),
    (["SPY", "QQQ"], "2015-06-30", "unknown ticker"),
    (["SPY"], "2015-06-30", "fewer than 2 eligible"),
    (["SPY", "DBC"], "2006-06-30", "fewer than 2 eligible"),
    ([], "2015-06-30", "no ETF was chosen"),
    (["SPY", "TLT"], "not a date", "cannot read the date"),
])
def test_rejections(tickers, date, needle):
    for tool in WEIGHT_TOOLS + ("dendrogram_data",):
        out = getattr(tools, tool)(tickers, date)
        assert out["status"] == "error" and needle in out["message"], (tool, out)


def test_numbers_carry_source_and_label():
    w = tools.hrp(TICKERS, "2020-06-30")
    outs = [w, tools.stress_test(w, "2020-06-30"), tools.dendrogram_data(TICKERS, "2020-06-30"),
            tools.concentration(w), tools.max_drawdown([0.01, -0.02])]
    for o in outs:
        assert o["status"] == "ok"
        assert _numbers_have_source(o) == [], o["tool"]


# ------------------------------------------------------------------ stress test
def _toy_returns():
    idx = pd.DatetimeIndex(["2008-08-29", "2008-09-02", "2008-09-03", "2008-09-04",
                            "2009-04-01", "2020-02-03", "2020-02-04"], name="date")
    r = pd.DataFrame(0.0, index=idx, columns=TICKERS)
    r.loc["2008-09-02", ["SPY", "TLT"]] = [0.10, -0.05]
    r.loc["2008-09-03", ["SPY", "TLT"]] = [-0.20, 0.02]
    r.loc["2008-09-04", ["SPY", "TLT"]] = [0.05, 0.01]
    r.loc["2008-08-29", "SPY"] = 0.5   # outside the window: must be ignored
    r.loc["2009-04-01", "SPY"] = -0.5  # outside the window: must be ignored
    r["HYG"] = np.nan                  # no data in either window
    r.loc["2020-02-03", "TLT"] = np.nan  # partial data in the 2020 window
    return r


def test_stress_cumulative_return_hand_calculation():
    out = tools.stress_core({"SPY": 0.6, "TLT": 0.4}, "2025-12-31", _toy_returns())
    g = out["crises"]["gfc_2008"]
    spy = 1.10 * 0.80 * 1.05
    tlt = 0.95 * 1.02 * 1.01
    expected = 0.6 * spy + 0.4 * tlt - 1.0
    assert g["status"] == "ok" and g["label"] == "illustrative replay"
    assert g["cumulative_return"]["value"] == pytest.approx(expected, abs=1e-14)
    # daily path: day 1 = 0.6*0.10 + 0.4*(-0.05); then drifted weights
    d = list(g["daily_returns"]["value"].values())
    assert d[0] == pytest.approx(0.04, abs=1e-14)
    w1 = np.array([0.6 * 1.10, 0.4 * 0.95]) / 1.04
    assert d[1] == pytest.approx(w1 @ np.array([-0.20, 0.02]), abs=1e-14)
    assert np.prod(1 + np.array(d)) - 1 == pytest.approx(expected, abs=1e-14)
    assert list(g["wealth_path"]["value"])[-1] == "2008-09-04"
    assert "No transaction costs" in out["note"]


def test_stress_lists_missing_tickers_and_excludes_crisis():
    r = _toy_returns()
    out = tools.stress_core({"SPY": 0.5, "TLT": 0.3, "HYG": 0.2}, "2025-12-31", r)
    g, c = out["crises"]["gfc_2008"], out["crises"]["covid_2020"]
    assert g["status"] == "excluded" and g["tickers_no_data"] == ["HYG"]
    assert c["status"] == "excluded" and c["tickers_no_data"] == ["HYG"]
    assert c["tickers_partial_data"] == ["TLT"]
    assert "cumulative_return" not in g and "not renormalised" in g["reason"]


def test_stress_skips_crisis_after_date():
    out = tools.stress_test({"SPY": 0.5, "TLT": 0.5}, "2019-12-31")
    assert out["crises"]["gfc_2008"]["status"] == "ok"
    assert out["crises"]["covid_2020"]["status"] == "skipped"
    assert "after the chosen date" in out["crises"]["covid_2020"]["reason"]
    early = tools.stress_test({"SPY": 0.5, "TLT": 0.5}, "2009-03-30")
    assert early["crises"]["gfc_2008"]["status"] == "skipped"
    assert tools.stress_test({"SPY": 0.5, "TLT": 0.5}, "2009-03-31")["crises"]["gfc_2008"]["status"] == "ok"


def test_stress_real_data_matches_direct_calculation(rets):
    w = {"SPY": 0.5, "TLT": 0.3, "GLD": 0.2}
    out = tools.stress_test(w, END)
    win = rets.loc[pd.Timestamp("2020-02-01"):pd.Timestamp("2020-04-30"), list(w)]
    expected = float((1 + win).prod().to_numpy() @ np.array(list(w.values())) - 1)
    assert out["crises"]["covid_2020"]["cumulative_return"]["value"] == pytest.approx(expected, abs=1e-12)
    assert out["crises"]["covid_2020"]["tickers_no_data"] == []


def test_stress_accepts_weight_tool_output_and_rejects_bad_weights():
    w = tools.equal_weight(["SPY", "TLT"], END)
    assert tools.stress_test(w, END)["status"] == "ok"
    assert tools.stress_test({"SPY": 0.7, "TLT": 0.7}, END)["status"] == "error"
    assert tools.stress_test({"SPY": 1.2, "TLT": -0.2}, END)["status"] == "error"
    assert tools.stress_test({"FOO": 1.0}, END)["status"] == "error"


# ------------------------------------------------------------------ concentration, drawdown
def test_concentration_known_inputs():
    out = tools.concentration({"SPY": 0.5, "TLT": 0.25, "GLD": 0.25})
    assert out["max_weight"]["value"] == 0.5 and out["max_weight_ticker"] == "SPY"
    assert out["effective_n"]["value"] == pytest.approx(1 / (0.25 + 0.0625 + 0.0625))
    assert list(out["weights"]["value"]) == ["SPY", "TLT", "GLD"]
    eq = tools.concentration({t: 1 / 20 for t in TICKERS})
    assert eq["effective_n"]["value"] == pytest.approx(20.0)


def test_max_drawdown_known_inputs():
    # wealth 1 -> 1.1 -> 0.88 -> 0.968: peak 1.1, trough 0.88 -> -20%
    assert tools.max_drawdown([0.10, -0.20, 0.10])["max_drawdown"]["value"] == pytest.approx(-0.2)
    # loss on day one counts from the start value
    assert tools.max_drawdown([-0.10, 0.05])["max_drawdown"]["value"] == pytest.approx(-0.10)
    assert tools.max_drawdown([0.01, 0.02])["max_drawdown"]["value"] == 0.0
    # dict input is ordered by date
    d = {"2020-01-03": 0.10, "2020-01-02": -0.10}
    assert tools.max_drawdown(d)["max_drawdown"]["value"] == pytest.approx(-0.10)
    assert tools.max_drawdown([])["status"] == "error"


def test_max_drawdown_matches_audited_subperiod_definition():
    from src.analysis import period_drawdown
    r = np.random.default_rng(42).normal(0, 0.01, 100)
    assert tools.max_drawdown(list(r))["max_drawdown"]["value"] == period_drawdown(r)


# ------------------------------------------------------------------ dendrogram
@pytest.mark.parametrize("date", ["2008-10-15", "2025-12-31"])
def test_dendrogram_leaf_order_equals_hrp_order(rets, date):
    out = tools.dendrogram_data(TICKERS, date)
    names = out["tickers_used"]
    d = pd.Timestamp(out["date"])
    win = window_slice(rets.loc[:d], d, 252)[names].to_numpy(dtype=float)
    _, corr, _ = _estimate(win, "none")
    assert out["leaf_order"]["value"] == [names[i] for i in hrp_order(corr)]
    assert len(out["linkage"]["value"]) == len(names) - 1


def test_dendrogram_matches_hrp_tool_order():
    out = tools.dendrogram_data(["SPY", "TLT", "GLD", "XLK", "IEF"], "2015-06-30")
    assert sorted(out["leaf_order"]["value"]) == sorted(["SPY", "TLT", "GLD", "XLK", "IEF"])
    assert out["merges"]["value"][0]["size"] == 2


# ------------------------------------------------------------------ rule 4 static guard
def test_tools_never_train_or_backtest():
    text = (ROOT / "app/tools.py").read_text(encoding="utf-8")
    for pat in (r"\.fit\(", "run_" + r"backtest", r"partial_fit\(", r"requests|urllib|yfinance|http"):
        assert not re.search(pat, text), pat
