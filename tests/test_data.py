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
