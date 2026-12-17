"""Tests for the walk-forward backtest, portfolio methods and RMT denoising."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest import (COST_PER_SIDE, make_config, metrics, month_ends, run_backtest,
                          stationary_bootstrap_indices, usable_tickers, vol_diff_test, weights_at)
from src.data import TICKERS, eligible
from src.denoise import denoise_corr, mp_bounds, mp_pdf
from src.portfolio import hrp, hrp_order, min_variance, nco, nco_clusters

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [make_config(m, d, 252, "primary") for m, d in
           [("equal_weight", "none"), ("min_variance", "none"), ("min_variance", "rmt"),
            ("hrp", "none"), ("hrp", "rmt"), ("nco", "none"), ("nco", "rmt")]]
IDS = [c["config_id"] for c in CONFIGS]


@pytest.fixture(scope="module")
def rets():
    return pd.read_parquet(ROOT / "data/clean/returns.parquet")


@pytest.fixture(scope="module")
def dates(rets):
    me = month_ends(rets.index)
    # first month-end of the backtest, one where DBC/HYG are not yet eligible, a crisis month, the end
    return [pd.Timestamp(d) for d in ("2005-01-31", "2006-06-30", "2008-10-31", "2020-03-31")] + [me[-2]]


@pytest.fixture(scope="module")
def short_rets(rets):
    """2004-2007 only: enough for a short backtest while keeping the tests fast."""
    return rets.loc[:"2007-06-29"]


# ------------------------------------------------------------------ weights
@pytest.mark.parametrize("cfg", CONFIGS, ids=IDS)
def test_weights_long_only_sum_to_one(rets, dates, cfg):
    for t in dates:
        w = weights_at(rets, t, cfg)
        assert list(w.index) == TICKERS
        assert (w >= 0).all()
        assert w.sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("cfg", CONFIGS, ids=IDS)
def test_ineligible_get_zero(rets, dates, cfg):
    for t in dates:
        w = weights_at(rets, t, cfg)
        inelig = set(TICKERS) - set(eligible(rets, t))
        assert all(w[c] == 0.0 for c in inelig)
    # 2006-06-30: DBC (first price 2006-02-06) and HYG (2007-04-11) are not eligible
    w = weights_at(rets, pd.Timestamp("2006-06-30"), cfg)
    assert w["DBC"] == 0.0 and w["HYG"] == 0.0


def test_nan_inside_window_not_usable(rets):
    t = pd.Timestamp("2006-06-30")
    # VNQ is eligible (>= 252 obs) but its first returns fall inside a 504-day window
    assert "VNQ" in eligible(rets, t)
    assert "VNQ" not in usable_tickers(rets, t, 504)
    assert "VNQ" in usable_tickers(rets, t, 252)
    w = weights_at(rets, t, make_config("hrp", "none", 504, "sensitivity"))
    assert w["VNQ"] == 0.0


@pytest.mark.parametrize("cfg", CONFIGS + [make_config("nco", "rmt", 504, "sensitivity"),
                                           make_config("min_variance", "none", 126, "sensitivity")],
                         ids=IDS + ["nco_rmt_w504", "min_variance_none_w126"])
def test_weights_at_ignores_data_after_t(rets, dates, cfg):
    rng = np.random.default_rng(42)
    for t in dates:
        if t < pd.Timestamp("2006-01-31") and cfg["window"] > 252:
            continue  # before the first full 504-day window
        full = weights_at(rets, t, cfg)
        trunc = weights_at(rets.loc[:t], t, cfg)
        noisy = rets.copy()
        after = noisy.index > t
        noisy.loc[after] = rng.normal(0, 0.02, size=noisy.loc[after].shape)
        nz = weights_at(noisy, t, cfg)
        np.testing.assert_array_equal(full.values, trunc.values)
        np.testing.assert_array_equal(full.values, nz.values)


def test_weights_at_changes_with_data_in_window(rets):
    """Sanity check that the invariance test above is not trivially true."""
    cfg = make_config("hrp", "none", 252, "primary")
    t = pd.Timestamp("2010-06-30")
    alt = rets.copy()
    alt.loc[t, "SPY"] = alt.loc[t, "SPY"] + 0.05
    assert not np.allclose(weights_at(rets, t, cfg).values, weights_at(alt, t, cfg).values)


# ------------------------------------------------------------------ backtest accounting
@pytest.fixture(scope="module")
def bt(short_rets):
    return run_backtest(short_rets, make_config("hrp", "rmt", 252, "primary"))


def test_net_equals_gross_minus_cost(bt):
    r = bt["returns"]
    np.testing.assert_allclose(r["net_return"], r["gross_return"] - r["cost"], atol=1e-15)
    np.testing.assert_allclose(r["cost"], COST_PER_SIDE * r["turnover"], atol=1e-15)


def test_costs_only_on_first_day_of_holding_month(bt, short_rets):
    r = bt["returns"].set_index("date")
    reb = bt["weights"].index
    first_days = [short_rets.index[short_rets.index > t].min() for t in reb]
    charged = r.index[r["turnover"] > 0]
    assert set(charged) <= set(first_days)
    assert r.loc[first_days[0], "turnover"] == pytest.approx(1.0)  # first build from cash


def test_timing_first_return_after_rebalance(bt, short_rets):
    reb = bt["weights"].index
    assert reb[0] == pd.Timestamp("2005-01-31")
    r = bt["returns"]
    assert r["date"].min() == short_rets.index[short_rets.index > reb[0]].min()
    # gross return on the first holding day = target weights at t times that day's returns
    d0 = r["date"].min()
    exp = float((bt["weights"].loc[reb[0]] * short_rets.loc[d0, TICKERS].fillna(0)).sum())
    assert r.loc[r["date"] == d0, "gross_return"].item() == pytest.approx(exp, abs=1e-15)


def test_weights_in_backtest_match_weights_at(bt, short_rets):
    cfg = make_config("hrp", "rmt", 252, "primary")
    for t in bt["weights"].index[[0, 5, -1]]:
        np.testing.assert_array_equal(bt["weights"].loc[t].values, weights_at(short_rets, t, cfg).values)


# ------------------------------------------------------------------ portfolio units (synthetic)
def _block_corr(n_blocks=3, size=4, rho_in=0.8, rho_out=0.1):
    n = n_blocks * size
    c = np.full((n, n), rho_out)
    for b in range(n_blocks):
        c[b * size:(b + 1) * size, b * size:(b + 1) * size] = rho_in
    np.fill_diagonal(c, 1.0)
    return c


def test_hrp_uncorrelated_is_inverse_variance():
    var = np.array([0.01, 0.04, 0.02, 0.05, 0.03])
    w, _ = hrp(np.diag(var), np.eye(5))
    ivp = (1 / var) / (1 / var).sum()
    np.testing.assert_allclose(w, ivp, atol=1e-12)


def test_hrp_groups_correlated_blocks():
    c = _block_corr()
    order = hrp_order(c)
    blocks = [i // 4 for i in order]
    # each block is contiguous in the quasi-diagonal order
    assert all(len(set(blocks[k * 4:(k + 1) * 4])) == 1 for k in range(3))
    w, _ = hrp(c * 0.01, c)
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all()


def test_hrp_two_assets_is_inverse_variance_whatever_the_correlation():
    s1, s2 = 0.1, 0.2
    for rho in (-0.5, 0.0, 0.9):
        cov = np.array([[s1 ** 2, rho * s1 * s2], [rho * s1 * s2, s2 ** 2]])
        corr = np.array([[1.0, rho], [rho, 1.0]])
        w, _ = hrp(cov, corr)
        np.testing.assert_allclose(w, [0.8, 0.2], atol=1e-12)


def test_min_variance_two_assets_closed_form():
    s1, s2, rho = 0.1, 0.2, 0.3
    cov = np.array([[s1 ** 2, rho * s1 * s2], [rho * s1 * s2, s2 ** 2]])
    w, info = min_variance(cov)
    w1 = (s2 ** 2 - rho * s1 * s2) / (s1 ** 2 + s2 ** 2 - 2 * rho * s1 * s2)
    assert not info["fallback"]
    np.testing.assert_allclose(w, [w1, 1 - w1], atol=1e-6)


def test_nco_finds_blocks():
    c = _block_corr()
    labels, k, _ = nco_clusters(c)
    assert k == 3
    assert all(len(set(labels[b * 4:(b + 1) * 4])) == 1 for b in range(3))
    w, info = nco(c * 0.01, c)
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all() and info["k"] == 3


# ------------------------------------------------------------------ denoise units (synthetic)
def test_mp_pdf_integrates_to_one():
    q = 10.0
    lo, hi = mp_bounds(1.0, q)
    x = np.linspace(lo, hi, 200_001)
    assert np.trapezoid(mp_pdf(1.0, q, x), x) == pytest.approx(1.0, abs=1e-3)


def test_denoise_recovers_factor_structure():
    rng = np.random.default_rng(42)
    T, N = 500, 20
    true = _block_corr(n_blocks=2, size=10, rho_in=0.6, rho_out=0.2)[:N, :N]
    x = rng.multivariate_normal(np.zeros(N), true, size=T)
    emp = np.corrcoef(x, rowvar=False)
    den, info = denoise_corr(emp, T)
    assert np.allclose(np.diag(den), 1.0)
    assert np.allclose(den, den.T)
    assert np.linalg.eigvalsh(den).min() > 0
    assert info["n_facts"] == 2  # market + block factor
    # denoised matrix is closer to the truth than the raw sample matrix
    assert np.linalg.norm(den - true) < np.linalg.norm(emp - true)
    # trace preserved before rescaling -> eigenvalues still sum to N
    assert np.linalg.eigvalsh(den).sum() == pytest.approx(N)


def test_denoise_pure_noise_is_near_identity():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1000, 10))
    emp = np.corrcoef(x, rowvar=False)
    den, info = denoise_corr(emp, 1000)
    # without a market mode the moment fit sigma^2 = 1 - lambda_max/N is biased low, so a few
    # noise eigenvalues can be kept; the result must still be close to the identity
    assert 1 <= info["n_facts"] <= 3
    assert np.abs(den - np.eye(10)).max() < 0.1


# ------------------------------------------------------------------ metrics and bootstrap
def test_metrics_basic():
    r = pd.Series([0.01, -0.02, 0.01, 0.0, -0.01] * 50)
    m = metrics(r, pd.Series([1.0, 0.2, 0.4]))
    assert m["ann_vol_net"] == pytest.approx(r.std() * np.sqrt(252))
    assert m["max_drawdown_net"] < 0
    assert m["avg_monthly_turnover"] == pytest.approx(0.3)


def test_bootstrap_indices_and_seed():
    rng = np.random.default_rng(42)
    ii = stationary_bootstrap_indices(100, 50, 21, rng)
    assert ii.shape == (50, 100) and ii.min() >= 0 and ii.max() < 100
    a = pd.Series(np.random.default_rng(42).normal(0, 0.01, 300))
    b = pd.Series(np.random.default_rng(42).normal(0, 0.02, 300))
    r1, r2 = vol_diff_test(a, b, n_draws=200), vol_diff_test(a, b, n_draws=200)
    assert r1 == r2
    assert r1["ci_low"] <= r1["vol_diff"] <= r1["ci_high"] and r1["vol_diff"] < 0
