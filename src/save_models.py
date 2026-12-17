"""Step 2, model saving (rule 4): save the 7 audited primary configurations to models/.

Run from the project root:
    .venv/Scripts/python -m src.save_models --run _workspace/runs/20261217-2139-backtest

For every primary (window-252) configuration in report/results_summary.csv that passed gate B,
this writes models/<config_id>.joblib holding a plain dict:
    config_id, config (the audited config.json), estimation_date, weights (pd.Series, 20 tickers),
    last_backtest_rebalance, weights_last_backtest_rebalance (row of the audited weights.csv),
    git_commit, run_id
and models/manifest.json with the SHA-256 of each file. The "current" weights are computed with
the audited, unchanged src.backtest.weights_at on the last date of data/clean/returns.parquet,
so they use only returns dated on or before that date (rule 8). Nothing is re-estimated in the app.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.backtest import make_config, weights_at
from src.data import TICKERS

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RETURNS = ROOT / "data/clean/returns.parquet"
PRIMARY_WINDOW = 252
LAST_BACKTEST_REBALANCE = pd.Timestamp("2025-11-28")
ESTIMATION_DATE = pd.Timestamp("2025-12-31")
SEED = 42
# Weights read back from CSV differ from the in-memory floats only by text round-off.
CSV_ATOL = 1e-12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def primary_config_ids(run_id: str, run: Path) -> list[str]:
    """Primary w252 configs from report/results_summary.csv, each with a PASS verdict for this run."""
    summ = pd.read_csv(ROOT / "report/results_summary.csv")
    prim = summ[(summ["role"] == "primary") & (summ["window"] == PRIMARY_WINDOW)]
    ids = prim["config_id"].tolist()
    if len(ids) != 7:
        raise RuntimeError(f"expected 7 primary w{PRIMARY_WINDOW} configs, found {len(ids)}")
    if (prim["audit_run_id"] != run_id).any():
        raise RuntimeError("results_summary.csv primaries come from a different audit run")

    trials = pd.read_csv(ROOT / "report/trials_log.csv").set_index("config_id")
    verdict = json.loads((run / "02_leakage-auditor_verdict.json").read_text(encoding="utf-8-sig"))
    if verdict.get("gate") != "B" or verdict.get("run_id") != run_id:
        raise RuntimeError("verdict file is not the gate-B verdict of this run")
    gate_b = {it["id"]: it["verdict"] for it in verdict["items"]}
    for cid in ids:
        if trials.loc[cid, "audit_verdict"] != "PASS" or trials.loc[cid, "audit_run_id"] != run_id:
            raise RuntimeError(f"{cid}: no PASS for run {run_id} in report/trials_log.csv")
        if gate_b.get(cid) != "PASS":
            raise RuntimeError(f"{cid}: not PASS in {run.name}/02_leakage-auditor_verdict.json")
    return ids


def load_config(res_dir: Path, cid: str, run_id: str) -> dict:
    cfg = json.loads((res_dir / cid / "config.json").read_text(encoding="utf-8"))
    if cfg["config_id"] != cid or cfg["run_id"] != run_id or cfg["role"] != "primary":
        raise RuntimeError(f"{cid}: config.json does not match (id/run/role)")
    # The config_id hash must still describe the audited implementation (method, denoise, window,
    # costs, seed, impl_version): rebuild it with the unchanged make_config and compare.
    rebuilt = make_config(cfg["method"], cfg["denoise"], cfg["window"], cfg["role"])
    if rebuilt["config_id"] != cid or rebuilt["impl_version"] != cfg["impl_version"]:
        raise RuntimeError(f"{cid}: make_config now gives {rebuilt['config_id']}; code changed?")
    return cfg


def audited_row(res_dir: Path, cid: str, date: pd.Timestamp) -> pd.Series:
    w = pd.read_csv(res_dir / cid / "weights.csv", index_col="date", parse_dates=["date"])
    if w.index.max() != date:
        raise RuntimeError(f"{cid}: last audited rebalance is {w.index.max().date()}, not {date.date()}")
    row = w.loc[date, TICKERS].astype(float)
    row.name = date
    return row


def report_row(cid: str, date: pd.Timestamp) -> pd.Series:
    wm = pd.read_csv(ROOT / "report/weights_monthly.csv", parse_dates=["date"])
    sub = wm[(wm["config_id"] == cid) & (wm["date"] == date)].set_index("ticker")["weight"]
    return sub.reindex(TICKERS).fillna(0.0).astype(float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    run = ap.parse_args().run
    run = run if run.is_absolute() else ROOT / run
    run_id = run.name
    res_dir = run / "02_ml-modeler_results"

    random.seed(SEED)
    np.random.seed(SEED)

    # Provenance: the code and data must be the ones hashed at backtest time and audited.
    meta = json.loads((run / "run_meta.json").read_text(encoding="utf-8-sig"))
    src_hashes = {p.name: sha256(p) for p in sorted((ROOT / "src").glob("*.py"))
                  if p.name in meta["hashes"]["src"]}
    for name, h in meta["hashes"]["src"].items():
        if src_hashes.get(name) != h:
            raise RuntimeError(f"src/{name} differs from the audited version (run_meta.json)")
    data_hash = sha256(RETURNS)
    if data_hash != meta["hashes"]["data_clean"]["returns.parquet"]:
        raise RuntimeError("data/clean/returns.parquet differs from the audited data")

    git_commit = git("rev-parse", "HEAD")
    # The audited src/*.py may be untracked/uncommitted; record that rather than hide it.
    git_untracked_or_modified = [ln[3:] for ln in git("status", "--porcelain", "--", "src").splitlines()]

    returns = pd.read_parquet(RETURNS)
    if returns.index.max() != ESTIMATION_DATE:
        raise RuntimeError(f"last date in returns is {returns.index.max().date()}, "
                           f"expected {ESTIMATION_DATE.date()}")

    ids = primary_config_ids(run_id, run)
    MODELS.mkdir(exist_ok=True)
    entries = []
    for cid in ids:
        cfg = load_config(res_dir, cid, run_id)

        # Check first that weights_at reproduces the audited last rebalance exactly as stored.
        last_row = audited_row(res_dir, cid, LAST_BACKTEST_REBALANCE)
        rep = report_row(cid, LAST_BACKTEST_REBALANCE)
        if not np.allclose(last_row.to_numpy(), rep.to_numpy(), atol=CSV_ATOL, rtol=0):
            raise RuntimeError(f"{cid}: weights.csv and report/weights_monthly.csv disagree")
        recomputed = weights_at(returns, LAST_BACKTEST_REBALANCE, cfg)
        if not np.allclose(recomputed.to_numpy(), last_row.to_numpy(), atol=CSV_ATOL, rtol=0):
            raise RuntimeError(f"{cid}: weights_at no longer reproduces the audited "
                               f"{LAST_BACKTEST_REBALANCE.date()} weights")

        w = weights_at(returns, ESTIMATION_DATE, cfg)
        if list(w.index) != TICKERS or (w < 0).any() or abs(w.sum() - 1.0) > 1e-10:
            raise RuntimeError(f"{cid}: invalid weights at {ESTIMATION_DATE.date()}")
        w.name = ESTIMATION_DATE

        obj = {
            "config_id": cid,
            "config": cfg,
            "estimation_date": ESTIMATION_DATE,
            "weights": w,
            "last_backtest_rebalance": LAST_BACKTEST_REBALANCE,
            "weights_last_backtest_rebalance": last_row,
            "git_commit": git_commit,
            "run_id": run_id,
        }
        path = MODELS / f"{cid}.joblib"
        joblib.dump(obj, path)
        entries.append({
            "file": path.name,
            "config_id": cid,
            "role": cfg["role"],
            "method": cfg["method"],
            "denoise": cfg["denoise"],
            "window": int(cfg["window"]),
            "estimation_date": str(ESTIMATION_DATE.date()),
            "last_backtest_rebalance": str(LAST_BACKTEST_REBALANCE.date()),
            "run_id": run_id,
            "git_commit": git_commit,
            "audit_verdict": "PASS",
            "sha256": sha256(path),
            "size_bytes": path.stat().st_size,
        })
        print(f"saved {path.relative_to(ROOT)} ({path.stat().st_size} bytes); "
              f"top weight {w.idxmax()} {w.max():.4f}")

    manifest = {
        "run_id": run_id,
        "git_commit": git_commit,
        "git_untracked_or_modified_src": git_untracked_or_modified,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "estimation_date": str(ESTIMATION_DATE.date()),
        "estimation_rule": ("weights = src.backtest.weights_at(returns, estimation_date, config): "
                            "last `window` trading days ending at estimation_date, inclusive"),
        "seed": SEED,
        "data_sha256": {"data/clean/returns.parquet": data_hash},
        "src_sha256": src_hashes,
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__,
                     "numpy": np.__version__, "joblib": joblib.__version__},
        "files": entries,
    }
    (MODELS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote models/manifest.json ({len(entries)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
