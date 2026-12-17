"""Tests for the saved models in models/ (rule 4): they load, are valid, reproduce the audited code
and data, and every saved config passed the leakage audit."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.backtest import weights_at
from src.data import TICKERS

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MANIFEST = MODELS / "manifest.json"
ESTIMATION_DATE = pd.Timestamp("2025-12-31")
LAST_REBALANCE = pd.Timestamp("2025-11-28")

if not MANIFEST.exists():
    pytest.skip("models/manifest.json not found; run python -m src.save_models first",
                allow_module_level=True)

MANIFEST_DATA = json.loads(MANIFEST.read_text(encoding="utf-8"))
ENTRIES = MANIFEST_DATA["files"]
IDS = [e["config_id"] for e in ENTRIES]


@pytest.fixture(scope="module")
def rets():
    return pd.read_parquet(ROOT / "data/clean/returns.parquet")


@pytest.fixture(scope="module")
def weights_monthly():
    return pd.read_csv(ROOT / "report/weights_monthly.csv", parse_dates=["date"])


def _load(entry):
    return joblib.load(MODELS / entry["file"])


# ------------------------------------------------------------------ manifest
def test_manifest_lists_the_seven_primaries():
    summ = pd.read_csv(ROOT / "report/results_summary.csv")
    prim = summ[(summ["role"] == "primary") & (summ["window"] == 252)]["config_id"]
    assert sorted(IDS) == sorted(prim)
    assert len(IDS) == 7
    assert all(e["role"] == "primary" and e["window"] == 252 for e in ENTRIES)
    assert all(e["run_id"] == "20261217-2139-backtest" for e in ENTRIES)
    assert all(e["estimation_date"] == "2025-12-31" for e in ENTRIES)


def test_manifest_ids_passed_audit():
    trials = pd.read_csv(ROOT / "report/trials_log.csv").set_index("config_id")
    for cid in IDS:
        assert trials.loc[cid, "audit_verdict"] == "PASS", cid


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_manifest_sha256_matches_file(entry):
    data = (MODELS / entry["file"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    assert len(data) == entry["size_bytes"]


# ------------------------------------------------------------------ saved files
@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_file_loads_with_expected_keys(entry):
    obj = _load(entry)
    assert isinstance(obj, dict)
    assert set(obj) == {"config_id", "config", "estimation_date", "weights", "last_backtest_rebalance",
                        "weights_last_backtest_rebalance", "git_commit", "run_id"}
    assert obj["config_id"] == entry["config_id"] == obj["config"]["config_id"]
    assert obj["config"]["method"] == entry["method"]
    assert obj["config"]["denoise"] == entry["denoise"]
    assert obj["estimation_date"] == ESTIMATION_DATE
    assert obj["last_backtest_rebalance"] == LAST_REBALANCE
    assert obj["git_commit"] == MANIFEST_DATA["git_commit"] == entry["git_commit"]
    assert obj["run_id"] == entry["run_id"]


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_config_equals_audited_config_json(entry):
    obj = _load(entry)
    path = ROOT / "_workspace/runs" / entry["run_id"] / "02_ml-modeler_results" / entry["config_id"]
    if not path.exists():
        pytest.skip("run folder not available")
    assert obj["config"] == json.loads((path / "config.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_weights_long_only_sum_to_one(entry):
    obj = _load(entry)
    for key in ("weights", "weights_last_backtest_rebalance"):
        w = obj[key]
        assert isinstance(w, pd.Series)
        assert list(w.index) == TICKERS
        assert (w >= 0).all()
        assert w.sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_weights_equal_weights_at_estimation_date(rets, entry):
    assert rets.index.max() == ESTIMATION_DATE
    obj = _load(entry)
    expected = weights_at(rets, ESTIMATION_DATE, obj["config"])
    pd.testing.assert_series_equal(obj["weights"], expected, check_names=False, check_exact=True)


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_last_rebalance_equals_report(weights_monthly, entry):
    obj = _load(entry)
    sub = weights_monthly[(weights_monthly["config_id"] == entry["config_id"])
                          & (weights_monthly["date"] == LAST_REBALANCE)]
    assert len(sub) > 0
    rep = sub.set_index("ticker")["weight"].reindex(TICKERS).fillna(0.0)
    np.testing.assert_allclose(obj["weights_last_backtest_rebalance"].to_numpy(), rep.to_numpy(),
                               rtol=0, atol=1e-12)
