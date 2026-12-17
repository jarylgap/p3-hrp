import numpy as np
import pandas as pd
import pytest

from src.data import TICKERS, eligible

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def prices():
    return pd.read_parquet(ROOT / "data/clean/prices.parquet")


@pytest.fixture(scope="module")
def rets():
    return pd.read_parquet(ROOT / "data/clean/returns.parquet")


def test_index_sorted_unique(prices, rets):
    for df in (prices, rets):
        assert df.index.is_monotonic_increasing and df.index.is_unique
        assert df.index.tz is None and df.index.name == "date"
    assert list(prices.columns) == TICKERS


def test_no_value_before_first_valid(prices, rets):
    raw = pd.read_parquet(ROOT / "data/raw/prices_raw.parquet")["Close"]
    for t in TICKERS:
        assert prices[t].first_valid_index() == raw[t].first_valid_index()
        f = prices[t].first_valid_index()
        assert prices.loc[prices.index < f, t].isna().all()
        assert rets.loc[:f, t].isna().all()


def test_eligible_ignores_future(rets):
    rng = np.random.default_rng(42)
    for t in rets.index[[300, len(rets) // 2, -30]]:
        base = eligible(rets, t)
        assert base == eligible(rets.loc[:t], t)
        noisy = rets.copy()
        noisy.loc[noisy.index > t] = rng.normal(0, 0.02, size=noisy.loc[noisy.index > t].shape)
        assert base == eligible(noisy, t)


# ---- risk-free rate (^IRX) ----
from src.data import make_rf_daily, load_rf  # noqa: E402


@pytest.fixture(scope="module")
def irx_raw():
    return pd.read_parquet(ROOT / "data/raw/irx_raw.parquet")


def test_rf_index_equals_returns_index(rets):
    rf = pd.read_parquet(ROOT / "data/clean/rf_daily.parquet")
    assert list(rf.columns) == ["rf_daily"]
    assert rf.index.equals(rets.index)
    assert load_rf().index.equals(rets.index)


def test_rf_no_nan_after_first_quote(irx_raw, rets):
    rf = load_rf()
    first_quote = irx_raw["Close"].iloc[:, 0].dropna().index[0]
    assert rf.loc[rf.index <= first_quote].isna().all()  # no back-fill
    assert rf.loc[rf.index > first_quote].notna().all()


def test_rf_plausible_range():
    rf = load_rf().dropna()
    ann = rf * 252 * 100  # percent per year
    assert ann.min() > -1.0 and ann.max() < 10.0
    assert 0.0 < ann.mean() < 5.0


def test_rf_value_matches_previous_quote(irx_raw, rets):
    q = irx_raw["Close"].iloc[:, 0].dropna()
    rf = make_rf_daily(irx_raw, rets.index)["rf_daily"]
    for d in rets.index[[10, 1000, 3000, -1]]:
        prev = q.loc[q.index < d].iloc[-1]
        assert rf.loc[d] == pytest.approx(prev / 100 / 252)


def test_rf_ignores_quotes_from_d_onwards(irx_raw, rets):
    base = make_rf_daily(irx_raw, rets.index)["rf_daily"]
    rng = np.random.default_rng(42)
    for d in rets.index[[300, len(rets) // 2, -30]]:
        alt = irx_raw.copy()
        mask = alt.index >= d
        cc = alt.columns[[c[0] == "Close" for c in alt.columns]]
        alt.loc[mask, cc] = rng.uniform(0, 20, size=(int(mask.sum()), len(cc)))
        new = make_rf_daily(alt, rets.index)["rf_daily"]
        assert new.loc[d] == base.loc[d]
        assert new.loc[:d].equals(base.loc[:d])
