"""Promote audited gate-B results from a run folder into report/.

    .venv/Scripts/python .claude/skills/p3-harness/scripts/promote.py --run _workspace/runs/<run_id>

Reads the auditor's verdict from <run>/02_leakage-auditor_verdict.json.
- Every trial in <run>/02_ml-modeler_trials.csv is appended to report/trials_log.csv with an
  audit_verdict column (PASS, BLOCK, or NOT_AUDITED for failed/abandoned trials). Rule 10.
- Only PASS configs are added to report/results_summary.csv, report/returns_daily.csv and
  report/weights_monthly.csv. Rows for the same config_id are replaced, never duplicated.
- report/risk_tests.csv is updated only if every config it compares passed.
Refuses to run twice for the same run_id (trials would be logged twice).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPORT = Path("report")


def upsert(path: Path, new: pd.DataFrame, key: str) -> None:
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old[key].isin(new[key].unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    run = ap.parse_args().run
    run_id = run.name
    verdict = json.loads((run / "02_leakage-auditor_verdict.json").read_text())
    if verdict.get("gate") != "B":
        sys.exit("verdict is not for gate B")
    status = {it["id"]: it["verdict"] for it in verdict["items"]}

    trials = pd.read_csv(run / "02_ml-modeler_trials.csv")
    log_path = REPORT / "trials_log.csv"
    if log_path.exists() and run_id in set(pd.read_csv(log_path)["run_id"].astype(str)):
        sys.exit(f"run {run_id} already promoted; refusing to log its trials twice")
    trials["audit_verdict"] = trials.apply(
        lambda r: status.get(r["config_id"], "NOT_AUDITED" if r["status"] != "ok" else "MISSING"), axis=1)
    if (trials["audit_verdict"] == "MISSING").any():
        missing = trials.loc[trials["audit_verdict"] == "MISSING", "config_id"].tolist()
        sys.exit(f"ok trials without a verdict: {missing}. Re-run the audit first.")
    trials["audit_run_id"] = run_id
    if log_path.exists():
        trials = pd.concat([pd.read_csv(log_path), trials], ignore_index=True)
    REPORT.mkdir(exist_ok=True)
    trials.to_csv(log_path, index=False)

    passed = [c for c, v in status.items() if v == "PASS"]
    res = run / "02_ml-modeler_results"
    summary = pd.read_csv(run / "02_ml-modeler_summary.csv")
    summary = summary[summary["config_id"].isin(passed)].copy()
    if not summary.empty:
        summary.insert(1, "audit_run_id", run_id)
        upsert(REPORT / "results_summary.csv", summary, "config_id")
        rets, wts = [], []
        for c in passed:
            r = pd.read_csv(res / c / "returns.csv")
            r.insert(0, "config_id", c)
            rets.append(r)
            w = pd.read_csv(res / c / "weights.csv")
            w = w.rename(columns={w.columns[0]: "date"}).melt(id_vars="date", var_name="ticker", value_name="weight")
            w.insert(0, "config_id", c)
            wts.append(w)
        upsert(REPORT / "returns_daily.csv", pd.concat(rets), "config_id")
        upsert(REPORT / "weights_monthly.csv", pd.concat(wts), "config_id")

    rt_path = run / "02_ml-modeler_risk_tests.csv"
    rt_note = "no risk tests file"
    if rt_path.exists():
        rt = pd.read_csv(rt_path)
        cols = [c for c in rt.columns if c.startswith("config_id")]
        ok = rt[cols].isin(passed).all(axis=1) if cols else pd.Series(False, index=rt.index)
        if ok.any():
            rt = rt[ok].copy()
            rt.insert(0, "audit_run_id", run_id)
            rt.to_csv(REPORT / "risk_tests.csv", index=False)
        rt_note = f"{int(ok.sum())} of {len(ok)} risk-test rows promoted"

    print(json.dumps({"run_id": run_id, "trials_logged": int((trials['audit_run_id'] == run_id).sum()),
                      "promoted": passed, "blocked": [c for c, v in status.items() if v != "PASS"],
                      "risk_tests": rt_note}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
