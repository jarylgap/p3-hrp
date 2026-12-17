"""Tests for the analysis tables (src/analysis.py): sub-periods, Sharpe/DSR, concentration."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import analysis as an

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ sub-periods
def test_period_bounds_inclusive():
    dates = pd.Series(pd.to_datetime(["2008-08-29", "2008-09-01", "2008-09-02", "2009-03-30",
                                      "2009-03-31", "2009-04-01"]))
    m = an.slice_period(dates, "2008-09-01", "2009-03-31")
    assert m.tolist() == [False, True, True, True, True, False]


def test_subperiod_table_uses_inclusive_bounds_and_only_in_period_days():
    dates = pd.to_datetime(["2020-01-31", "2020-02-01", "2020-02-03", "2020-04-30", "2020-05-01"])
    r = [-0.5, 0.10, -0.20, 0.05, -0.5]  # the -50% days lie outside the period
    ret = pd.DataFrame({"config_id": "x", "date": dates, "net_return": r})
    t = an.table_subperiods(ret, {"p": ("2020-02-01", "2020-04-30")})
    row = t.iloc[0]
    assert row["n_days"] == 3
    assert row["first_day"] == "2020-02-01" and row["last_day"] == "2020-04-30"
    assert row["cum_return_net"] == pytest.approx(1.1 * 0.8 * 1.05 - 1)
    assert row["worst_day_net"] == pytest.approx(-0.20)
    assert row["max_drawdown_net"] == pytest.approx(0.88 / 1.1 - 1)  # -0.2


def test_period_drawdown_known_answers():
    # rise, then fall: peak 1.1, trough 0.88 -> -20%
    assert an.period_drawdown([0.10, -0.20, 0.05]) == pytest.approx(-0.20)
    # loss on the first day counts (start value 1 is the first peak): trough 0.9*1.05*0.8 = 0.756
    assert an.period_drawdown([-0.10, 0.05, -0.20, 0.30]) == pytest.approx(0.756 - 1)
    # only gains -> no drawdown
    assert an.period_drawdown([0.01, 0.02]) == pytest.approx(0.0)


# ------------------------------------------------------------------ Sharpe / DSR
def test_expected_max_sr_hand_computed():
    # V = 0.0004 -> sqrt(V) = 0.02; Phi^-1(1 - 1/19) = 1.61986, Phi^-1(1 - 1/(19e)) = 2.06711,
    # gamma = 0.57722: 0.02 * (0.42278 * 1.61986 + 0.57722 * 2.06711) = 0.037560
    assert an.expected_max_sr(0.0004, 19) == pytest.approx(0.037560, abs=2e-6)


def test_dsr_hand_computed():
    # sr = 0.1, sr0 = 0.05, T = 101, normal (skew 0, kurt 3):
    # z = 0.05 * 10 / sqrt(1 + 2/4 * 0.01) = 0.5 / 1.0024969 = 0.498755 -> Phi(z) = 0.691024
    assert an.deflated_sharpe(0.1, 0.05, 101, 0.0, 3.0) == pytest.approx(0.691024, abs=1e-5)
    # skew -1, kurt 5: den = 1 + 0.1 + 1 * 0.01 = 1.11 -> z = 0.5 / 1.053565 = 0.474579 -> 0.682456
    assert an.deflated_sharpe(0.1, 0.05, 101, -1.0, 5.0) == pytest.approx(0.682456, abs=1e-5)
    # sr == sr0 -> 0.5
    assert an.deflated_sharpe(0.03, 0.03, 5000, 0.2, 12.0) == pytest.approx(0.5)


def test_excess_uses_rf_from_same_row_date():
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    rf = pd.Series([1e-4, 2e-4, 3e-4, 4e-4, 5e-4],
                   index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07",
                                         "2020-01-08"]))
    e = np.array([0.01, -0.02, 0.005, 0.0])
    ret = pd.DataFrame({"date": dates[::-1], "net_return": (e + rf.iloc[:4].to_numpy())[::-1]})
    ex = an.excess_returns(ret, rf.sample(frac=1.0, random_state=42))  # rf order must not matter
    np.testing.assert_allclose(ex.to_numpy(), e[::-1], atol=1e-15)
    # rf missing on a return date -> error, never silently filled
    with pytest.raises(ValueError):
        an.excess_returns(ret, rf.drop(pd.Timestamp("2020-01-06")))


def test_sharpe_dsr_table_on_synthetic_trials():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=300)
    rf = pd.Series(np.linspace(1e-5, 2e-4, len(dates)), index=dates)
    rows, summ = [], []
    for k in range(19):
        e = rng.normal(0.0002 * k, 0.01, len(dates))
        rows.append(pd.DataFrame({"config_id": f"c{k:02d}", "date": dates, "net_return": e + rf.to_numpy()}))
        summ.append({"config_id": f"c{k:02d}", "sharpe_net_rf0": 0.0})
    t = an.table_sharpe_dsr(pd.concat(rows), rf, pd.DataFrame(summ))
    exp_sr = [an.sharpe(r["net_return"].to_numpy() - rf.to_numpy(), annualise=False) for r in rows]
    np.testing.assert_allclose(t["sr_daily"], exp_sr)
    np.testing.assert_allclose(t["sharpe_net_excess"], np.array(exp_sr) * np.sqrt(252))
    v = np.var(exp_sr, ddof=1)
    assert t["var_sr_daily_trials"].iloc[0] == pytest.approx(v)
    assert t["sr0_daily"].iloc[0] == pytest.approx(an.expected_max_sr(v, 19))
    assert (t["n_trials"] == 19).all()
    with pytest.raises(ValueError):  # trial count must be 19
        an.table_sharpe_dsr(pd.concat(rows[:18]), rf, pd.DataFrame(summ))


# ------------------------------------------------------------------ concentration
def test_effective_n_known_weights():
    assert an.effective_n([0.5, 0.5, 0, 0]) == pytest.approx(2.0)
    assert an.effective_n([0.25] * 4) == pytest.approx(4.0)
    assert an.effective_n([1.0] + [0.0] * 19) == pytest.approx(1.0)
    assert an.effective_n([0.7, 0.1, 0.1, 0.1]) == pytest.approx(1 / 0.52)


def test_concentration_table_known_weights():
    d1, d2 = pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")
    w = pd.DataFrame({"config_id": "x", "date": [d1] * 3 + [d2] * 3, "ticker": ["SHY", "SPY", "TLT"] * 2,
                      "weight": [0.5, 0.5, 0.0, 0.7, 0.2, 0.1]})
    r = an.table_concentration(w).iloc[0]
    assert r["avg_max_weight"] == pytest.approx(0.6) and r["peak_max_weight"] == pytest.approx(0.7)
    assert r["avg_effective_n"] == pytest.approx((2.0 + 1 / 0.54) / 2)
    assert r["min_effective_n"] == pytest.approx(1 / 0.54)
    assert r["avg_shy_weight"] == pytest.approx(0.6)
    assert r["min_shy_weight"] == pytest.approx(0.5) and r["max_shy_weight"] == pytest.approx(0.7)
    assert r["share_rebalances_shy_largest"] == pytest.approx(0.5)  # tie on d1 does not count


# ------------------------------------------------------------------ audited configs only
@pytest.fixture(scope="module")
def inputs():
    return an.load_inputs()


@pytest.fixture(scope="module")
def tables(inputs):
    return an.build_tables(inputs)


def test_every_table_config_has_pass(inputs, tables):
    trials = inputs["trials"]
    passed = set(trials.loc[trials["audit_verdict"] == "PASS", "config_id"])
    for name, t in tables.items():
        assert set(t["config_id"]) <= passed, name
        assert t["config_id"].nunique() == 19, name
    # tables already written to any run folder must also contain PASS configs only
    for p in (ROOT / "_workspace/runs").glob("*/02_ml-modeler_table_*.csv"):
        assert set(pd.read_csv(p)["config_id"]) <= passed, p


def test_non_pass_config_is_rejected(inputs):
    with pytest.raises(ValueError):
        an.check_all_passed(["not_a_passed_config"], inputs["trials"])
    with pytest.raises(ValueError):  # the abandoned design note is not a passed trial
        an.check_all_passed(["design_rmt_kde_mp_fit"], inputs["trials"])


def test_sharpe_rf0_matches_summary_and_n_trials(inputs, tables):
    t = tables["sharpe_dsr"].set_index("config_id")
    s = inputs["summary"].set_index("config_id")
    np.testing.assert_allclose(t["sharpe_net_rf0"], s.loc[t.index, "sharpe_net_rf0"])
    assert (t["n_trials"] == 19).all()
    np.testing.assert_array_equal(t["n_days"], s.loc[t.index, "n_days"])


def test_subperiods_real_dates(tables):
    t = tables["subperiods"]
    assert len(t) == 38
    g = t[t["period"] == "gfc_2008"]
    assert (g["first_day"] >= "2008-09-01").all() and (g["last_day"] <= "2009-03-31").all()
    c = t[t["period"] == "covid_2020"]
    assert (c["first_day"] >= "2020-02-01").all() and (c["last_day"] <= "2020-04-30").all()
    assert (t["n_days"] > 0).all()
