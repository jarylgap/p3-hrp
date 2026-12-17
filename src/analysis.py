"""P3 analysis tables computed from the audited backtests (no backtest is re-run).

    .venv/Scripts/python -m src.analysis --run _workspace/runs/<run_id>

Inputs (read only): report/returns_daily.csv, report/weights_monthly.csv,
report/results_summary.csv (sharpe_net_rf0 only), report/trials_log.csv (audit verdicts) and
data/clean/rf_daily.parquet (gate-A audited lagged T-bill rate).
Outputs (run folder only): 02_ml-modeler_table_subperiods.csv, 02_ml-modeler_table_sharpe_dsr.csv,
02_ml-modeler_table_concentration.csv.

Conventions
- All statistics use the NET daily returns of the walk-forward backtests.
- Volatility: std(ddof=1) * sqrt(252), as in src/backtest.metrics.
- Excess return on day d: net_return_d - rf_daily_d, both taken from the same row date d.
  rf_daily_d is already lagged in data/clean/rf_daily.parquet (IRX quote of the last day before d).
- Sharpe (annualised) = mean / std(ddof=1) * sqrt(252); sr_daily = mean / std(ddof=1) (not annualised).
- skew = sample third standardised moment, kurtosis = Pearson (non-excess) fourth standardised
  moment, both with population (biased, 1/T) moments: scipy.stats.skew(bias=True),
  scipy.stats.kurtosis(fisher=False, bias=True). A normal distribution has kurtosis 3.
- Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), daily quantities:
    sr0 = sqrt(V) * ((1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)))
    dsr = Phi((sr - sr0) * sqrt(T - 1) / sqrt(1 - skew * sr + (kurt - 1) / 4 * sr^2))
  with g = Euler-Mascheroni constant, N = 19 backtested trials, V = var(sr_daily across the 19
  trials, ddof=1), T = n_days of the config.
- Sub-period drawdown starts from the value at the start of the period (wealth 1 before the first
  in-period day), so a loss on the first day counts.
No randomness is used.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SEED = 42  # not used: the analysis is deterministic
ANN = 252
N_TRIALS = 19
EULER_GAMMA = float(np.euler_gamma)
SHY = "SHY"
PERIODS = {"gfc_2008": ("2008-09-01", "2009-03-31"),
           "covid_2020": ("2020-02-01", "2020-04-30")}

RETURNS_CSV = ROOT / "report/returns_daily.csv"
WEIGHTS_CSV = ROOT / "report/weights_monthly.csv"
SUMMARY_CSV = ROOT / "report/results_summary.csv"
TRIALS_CSV = ROOT / "report/trials_log.csv"
RF_PARQUET = ROOT / "data/clean/rf_daily.parquet"


# ------------------------------------------------------------------ loading
def load_inputs(root: Path = ROOT) -> dict:
    ret = pd.read_csv(root / "report/returns_daily.csv", parse_dates=["date"])
    w = pd.read_csv(root / "report/weights_monthly.csv", parse_dates=["date"])
    summ = pd.read_csv(root / "report/results_summary.csv")
    trials = pd.read_csv(root / "report/trials_log.csv")
    rf = pd.read_parquet(root / "data/clean/rf_daily.parquet")["rf_daily"]
    rf.index = pd.DatetimeIndex(rf.index).astype("datetime64[ns]")
    ret["date"] = ret["date"].astype("datetime64[ns]")
    w["date"] = w["date"].astype("datetime64[ns]")
    return {"returns": ret, "weights": w, "summary": summ, "trials": trials, "rf": rf}


def passed_config_ids(trials: pd.DataFrame) -> list[str]:
    """Backtested configurations with status ok and audit verdict PASS (design notes excluded)."""
    t = trials[(trials["status"] == "ok") & (trials["audit_verdict"] == "PASS")]
    return sorted(t["config_id"].astype(str).unique())


def check_all_passed(config_ids, trials: pd.DataFrame) -> None:
    ok = set(passed_config_ids(trials))
    bad = sorted(set(config_ids) - ok)
    if bad:
        raise ValueError(f"config_id(s) without PASS in trials_log: {bad}")


# ------------------------------------------------------------------ helpers
def slice_period(dates: pd.Series, start, end) -> np.ndarray:
    """Boolean mask of dates inside [start, end], both bounds inclusive."""
    d = pd.to_datetime(dates)
    return ((d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))).to_numpy()


def period_drawdown(r) -> float:
    """Max drawdown inside a period, starting from wealth 1 at the start of the period (<= 0)."""
    r = np.asarray(r, dtype=float)
    if r.size == 0:
        return float("nan")
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float((wealth / peak - 1.0).min())


def excess_returns(ret: pd.DataFrame, rf: pd.Series) -> pd.Series:
    """net_return_d - rf_daily_d, rf looked up by the SAME date d (rf is already lagged at source)."""
    rf_same_day = pd.Series(rf, dtype=float).reindex(pd.DatetimeIndex(ret["date"]))
    if rf_same_day.isna().any():
        missing = list(pd.DatetimeIndex(ret["date"])[rf_same_day.isna().to_numpy()][:5])
        raise ValueError(f"rf_daily missing on return dates, e.g. {missing}")
    return pd.Series(ret["net_return"].to_numpy(dtype=float) - rf_same_day.to_numpy(),
                     index=pd.DatetimeIndex(ret["date"]), name="excess_return")


def sharpe(x, annualise: bool = True) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    if not sd > 0:
        return float("nan")
    s = x.mean() / sd
    return float(s * np.sqrt(ANN)) if annualise else float(s)


def expected_max_sr(v: float, n: int) -> float:
    """sr0 = sqrt(V) * ((1-g) Phi^-1(1-1/N) + g Phi^-1(1-1/(N e)))."""
    g = EULER_GAMMA
    return float(np.sqrt(v) * ((1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * np.e))))


def deflated_sharpe(sr: float, sr0: float, t: int, skew: float, kurt: float) -> float:
    """dsr = Phi((sr - sr0) sqrt(T-1) / sqrt(1 - skew sr + (kurt-1)/4 sr^2)); kurt is Pearson (non-excess)."""
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(t - 1) / np.sqrt(den)))


def effective_n(w) -> float:
    w = np.asarray(w, dtype=float)
    return float(1.0 / np.sum(w ** 2))


# ------------------------------------------------------------------ tables
def table_subperiods(ret: pd.DataFrame, periods: dict = PERIODS) -> pd.DataFrame:
    rows = []
    for cid, g in ret.sort_values(["config_id", "date"]).groupby("config_id", sort=True):
        for name, (start, end) in periods.items():
            m = slice_period(g["date"], start, end)
            r = g["net_return"].to_numpy(dtype=float)[m]
            d = g["date"].to_numpy()[m]
            rows.append({"config_id": cid, "period": name, "start": start, "end": end,
                         "first_day": pd.Timestamp(d[0]).date().isoformat() if len(d) else None,
                         "last_day": pd.Timestamp(d[len(d) - 1]).date().isoformat() if len(d) else None,
                         "n_days": int(m.sum()),
                         "cum_return_net": float(np.prod(1.0 + r) - 1.0) if len(r) else float("nan"),
                         "ann_vol_net": float(r.std(ddof=1) * np.sqrt(ANN)) if len(r) > 1 else float("nan"),
                         "max_drawdown_net": period_drawdown(r),
                         "worst_day_net": float(r.min()) if len(r) else float("nan")})
    return pd.DataFrame(rows)


def table_sharpe_dsr(ret: pd.DataFrame, rf: pd.Series, summary: pd.DataFrame,
                     n_trials: int = N_TRIALS) -> pd.DataFrame:
    rows = []
    for cid, g in ret.sort_values(["config_id", "date"]).groupby("config_id", sort=True):
        ex = excess_returns(g, rf).to_numpy()
        rows.append({"config_id": cid,
                     "sharpe_net_excess": sharpe(ex, annualise=True),
                     "sr_daily": sharpe(ex, annualise=False),
                     "skew": float(stats.skew(ex, bias=True)),
                     "kurtosis": float(stats.kurtosis(ex, fisher=False, bias=True)),
                     "n_days": int(len(ex)),
                     "mean_rf_daily": float((g["net_return"].to_numpy() - ex).mean())})
    t = pd.DataFrame(rows)
    if len(t) != n_trials:
        raise ValueError(f"expected {n_trials} trials, got {len(t)}")
    rf0 = summary.set_index("config_id")["sharpe_net_rf0"]
    t.insert(1, "sharpe_net_rf0", t["config_id"].map(rf0).astype(float))
    if t["sharpe_net_rf0"].isna().any():
        raise ValueError("sharpe_net_rf0 missing in results_summary for some config_id")
    v = float(t["sr_daily"].var(ddof=1))
    sr0 = expected_max_sr(v, n_trials)
    t["n_trials"] = n_trials
    t["var_sr_daily_trials"] = v
    t["sr0_daily"] = sr0
    t["dsr"] = [deflated_sharpe(s, sr0, n, sk, ku) for s, n, sk, ku in
                zip(t["sr_daily"], t["n_days"], t["skew"], t["kurtosis"])]
    return t


def table_concentration(w: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, g in w.groupby("config_id", sort=True):
        wide = g.pivot(index="date", columns="ticker", values="weight").fillna(0.0).sort_index()
        arr = wide.to_numpy(dtype=float)
        mx = arr.max(axis=1)
        en = 1.0 / (arr ** 2).sum(axis=1)
        shy = wide[SHY].to_numpy(dtype=float)
        others = wide.drop(columns=[SHY]).to_numpy(dtype=float).max(axis=1)
        rows.append({"config_id": cid, "n_rebalances": int(len(wide)),
                     "first_rebalance": wide.index.min().date().isoformat(),
                     "last_rebalance": wide.index.max().date().isoformat(),
                     "avg_max_weight": float(mx.mean()), "peak_max_weight": float(mx.max()),
                     "avg_effective_n": float(en.mean()), "min_effective_n": float(en.min()),
                     "avg_shy_weight": float(shy.mean()), "min_shy_weight": float(shy.min()),
                     "max_shy_weight": float(shy.max()),
                     # strictly largest: ties (e.g. 1/N) do not count
                     "share_rebalances_shy_largest": float((shy > others + 1e-12).mean())})
    return pd.DataFrame(rows)


def build_tables(inp: dict) -> dict:
    ret, w, trials = inp["returns"], inp["weights"], inp["trials"]
    ids = sorted(set(ret["config_id"]) | set(w["config_id"]))
    check_all_passed(ids, trials)
    if set(ret["config_id"]) != set(w["config_id"]):
        raise ValueError("returns_daily and weights_monthly cover different config_ids")
    tables = {"subperiods": table_subperiods(ret),
              "sharpe_dsr": table_sharpe_dsr(ret, inp["rf"], inp["summary"]),
              "concentration": table_concentration(w)}
    for t in tables.values():
        check_all_passed(t["config_id"], trials)
    return tables


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder, e.g. _workspace/runs/<run_id>")
    a = ap.parse_args()
    run = Path(a.run)
    if not run.is_absolute():
        run = ROOT / run
    if not run.is_dir():
        raise SystemExit(f"run folder not found: {run}")
    tables = build_tables(load_inputs())
    for name, t in tables.items():
        p = run / f"02_ml-modeler_table_{name}.csv"
        t.to_csv(p, index=False)
        print(f"wrote {p.relative_to(ROOT)} ({len(t)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
