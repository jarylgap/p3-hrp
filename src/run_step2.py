"""P3 step 2: run the 19 pre-registered configurations and write the staging files.

    .venv/Scripts/python -m src.run_step2 --run _workspace/runs/<run_id>

Input: data/clean/returns.parquet only. Writes only inside the run folder:
02_ml-modeler_results/<config_id>/{config.json, weights.csv, returns.csv, diagnostics.csv},
02_ml-modeler_trials.csv, 02_ml-modeler_summary.csv, 02_ml-modeler_risk_tests.csv.
A trial row is written (status=abandoned) before each configuration starts and updated to ok or
failed when it ends, so a crash still leaves a row.
"""
from __future__ import annotations

import argparse
import json
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import COST_BPS_PER_SIDE, make_config, metrics, run_backtest, vol_diff_test

ROOT = Path(__file__).resolve().parents[1]
TRIAL_COLS = ["trial_id", "timestamp_utc", "run_id", "config_id", "method", "denoise", "window",
              "cost_bps_per_side", "seed", "role", "status", "notes"]
NON_EW = [("min_variance", "none"), ("min_variance", "rmt"), ("hrp", "none"), ("hrp", "rmt"),
          ("nco", "none"), ("nco", "rmt")]

METHOD_NOTES = {
    "equal_weight": "1/N over tickers eligible at t (252 non-NaN returns on or before t, no NaN in "
                    "the 252-day window). Does not use the window otherwise.",
    "min_variance": "Long-only min w'Sw, sum 1, scipy SLSQP (ftol 1e-12, maxiter 1000, start 1/N, "
                    "objective scaled by 1/mean(diag S)); on solver failure fall back to 1/N (logged in "
                    "diagnostics.csv). S = sample covariance (ddof=1) of the window ending at t.",
    "hrp": "Lopez de Prado HRP: distance sqrt(0.5(1-rho)), scipy single linkage, leaf order, recursive "
           "bisection into halves with inverse-variance cluster variances. Window ending at t only.",
    "nco": "NCO: KMeans (n_init=10, random_state=42) on rows of the distance matrix sqrt(0.5(1-rho)); "
           "k in 2..floor(N/2) chosen INSIDE EACH WINDOW by max mean silhouette (ties -> smaller k); "
           "long-only SLSQP min-variance within clusters and across clusters.",
}
DENOISE_NOTES = {
    "none": "",
    "rmt": " Correlation denoised before use (constant residual eigenvalue); MP noise variance fit on "
           "the window's own eigenvalues, sigma^2 = 1 - lambda_max/N, lambda_+ = sigma^2(1+sqrt(N/T))^2; "
           "covariance rebuilt as D C_denoised D with the window's std devs.",
}


def all_configs() -> list[dict]:
    cfgs = [make_config("equal_weight", "none", 252, "primary")]
    cfgs += [make_config(m, d, 252, "primary") for m, d in NON_EW]
    cfgs += [make_config(m, d, w, "sensitivity") for w in (126, 504) for m, d in NON_EW]
    return cfgs


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    run = ap.parse_args().run
    run = run if run.is_absolute() else ROOT / run
    run_id = run.name
    res_dir = run / "02_ml-modeler_results"
    res_dir.mkdir(parents=True, exist_ok=True)
    trials_path = run / "02_ml-modeler_trials.csv"
    trials = pd.read_csv(trials_path) if trials_path.exists() else pd.DataFrame(columns=TRIAL_COLS)

    returns = pd.read_parquet(ROOT / "data/clean/returns.parquet")
    configs = all_configs()
    assert len(configs) == 19 and len({c["config_id"] for c in configs}) == 19

    results: dict[str, dict] = {}
    for cfg in configs:
        n = len(trials) + 1
        row = {"trial_id": f"{run_id}-{n:03d}", "timestamp_utc": now_utc(), "run_id": run_id,
               "config_id": cfg["config_id"], "method": cfg["method"], "denoise": cfg["denoise"],
               "window": cfg["window"], "cost_bps_per_side": COST_BPS_PER_SIDE, "seed": 42,
               "role": cfg["role"], "status": "abandoned", "notes": "started; run did not finish"}
        trials = pd.concat([trials, pd.DataFrame([row])], ignore_index=True)
        trials.to_csv(trials_path, index=False)
        i = len(trials) - 1
        out = res_dir / cfg["config_id"]
        try:
            if out.exists():
                shutil.rmtree(out)  # never keep stale files from an earlier run of this config_id
            bt = run_backtest(returns, cfg)
            diag = bt["diagnostics"]
            n_fb = int(diag["fallbacks"].fillna(0).sum()) if "fallbacks" in diag else 0
            notes = METHOD_NOTES[cfg["method"]] + DENOISE_NOTES[cfg["denoise"]]
            meta = {
                "config_id": cfg["config_id"], "method": cfg["method"], "denoise": cfg["denoise"],
                "window": cfg["window"], "cost_bps_per_side": COST_BPS_PER_SIDE, "seed": 42,
                "role": cfg["role"], "oos_start": str(bt["oos_start"].date()),
                "oos_end": str(bt["oos_end"].date()), "notes": notes,
                "first_rebalance": str(bt["first_rebalance"].date()),
                "last_rebalance": str(bt["weights"].index.max().date()),
                "n_rebalances": int(len(bt["weights"])), "n_solver_fallbacks": n_fb,
                "impl_version": cfg["impl_version"], "config_hash": cfg["config_hash"],
                "run_id": run_id, "trial_id": row["trial_id"],
                "data_chosen_parameters": ("nco k: chosen inside each estimation window by silhouette"
                                           if cfg["method"] == "nco" else "") +
                                          ("; rmt sigma^2: fit inside each estimation window"
                                           if cfg["denoise"] == "rmt" else ""),
            }
            out.mkdir(parents=True)
            (out / "config.json").write_text(json.dumps(meta, indent=2))
            bt["weights"].to_csv(out / "weights.csv", index_label="date")
            bt["returns"].to_csv(out / "returns.csv", index=False, date_format="%Y-%m-%d")
            diag.to_csv(out / "diagnostics.csv", index=False, date_format="%Y-%m-%d")
            results[cfg["config_id"]] = {"cfg": cfg, "bt": bt, "meta": meta}
            trials.loc[i, "status"] = "ok"
            trials.loc[i, "notes"] = (f"oos {meta['oos_start']}..{meta['oos_end']}; "
                                      f"{meta['n_rebalances']} rebalances; solver fallbacks {n_fb}")
        except Exception as e:  # noqa: BLE001
            if out.exists():
                shutil.rmtree(out)
            trials.loc[i, "status"] = "failed"
            trials.loc[i, "notes"] = f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2)}"[:900]
        trials.loc[i, "timestamp_utc"] = now_utc()
        trials.to_csv(trials_path, index=False)
        print(trials.loc[i, ["trial_id", "config_id", "status", "notes"]].to_dict(), flush=True)

    # ---------------------------------------------------------------- summary (net returns)
    rows = []
    for cid, r in results.items():
        bt, meta = r["bt"], r["meta"]
        ret = bt["returns"]
        reb_turn = ret.loc[ret["turnover"] > 0, "turnover"]
        # turnover per rebalance, in rebalance order (a zero-turnover rebalance would be missed by the
        # filter above, so take the first holding day of each month instead)
        first_days = ret.groupby(ret["date"].dt.to_period("M"))["turnover"].first()
        m = metrics(ret.set_index("date")["net_return"], first_days)
        rows.append({"config_id": cid, "method": meta["method"], "denoise": meta["denoise"],
                     "window": meta["window"], "role": meta["role"], "oos_start": meta["oos_start"],
                     "oos_end": meta["oos_end"], **m,
                     "ann_vol_gross": float(ret["gross_return"].std(ddof=1) * np.sqrt(252)),
                     "total_cost": float(ret["cost"].sum()), "n_rebalances": meta["n_rebalances"],
                     "n_solver_fallbacks": meta["n_solver_fallbacks"],
                     "n_nonzero_turnover_rebalances": int(len(reb_turn))})
    summary = pd.DataFrame(rows)
    summary.to_csv(run / "02_ml-modeler_summary.csv", index=False)

    # ---------------------------------------------------------------- risk tests (primary, net)
    prim = {(r["cfg"]["method"], r["cfg"]["denoise"]): cid for cid, r in results.items()
            if r["cfg"]["role"] == "primary"}
    pairs = [("hrp_vs_min_variance (denoise=none)", ("hrp", "none"), ("min_variance", "none")),
             ("hrp_vs_min_variance (denoise=rmt)", ("hrp", "rmt"), ("min_variance", "rmt")),
             ("hrp_vs_equal_weight (hrp denoise=none)", ("hrp", "none"), ("equal_weight", "none")),
             ("hrp_vs_equal_weight (hrp denoise=rmt)", ("hrp", "rmt"), ("equal_weight", "none"))]
    rt = []
    for name, a, b in pairs:
        if a not in prim or b not in prim:
            continue
        ra = results[prim[a]]["bt"]["returns"].set_index("date")["net_return"]
        rb = results[prim[b]]["bt"]["returns"].set_index("date")["net_return"]
        if not ra.index.equals(rb.index):
            raise RuntimeError(f"{name}: the two configs do not share the same OOS days")
        t = vol_diff_test(ra, rb, block=21, n_draws=5000, seed=42)
        rt.append({"comparison": name, "config_id_a": prim[a], "config_id_b": prim[b], **t})
    pd.DataFrame(rt, columns=["comparison", "config_id_a", "config_id_b", "vol_diff", "ci_low",
                              "ci_high", "n_days"]).to_csv(run / "02_ml-modeler_risk_tests.csv", index=False)
    print(summary.to_string())
    print(pd.DataFrame(rt).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
