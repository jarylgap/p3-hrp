"""Walk-forward backtest for P3 (skill: walk-forward-backtest).

Timing (rule 8): weights at month-end t use only the last `window` rows of returns dated on or
before t; they are held over month t+1 (drifting daily) and replaced at the next month-end.
Costs (rule 9): 5 bp x turnover (both sides), charged on the first trading day of the holding month.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from src.data import TICKERS, eligible
from src.denoise import denoise_corr
from src.portfolio import equal_weight, hrp, min_variance, nco

COST_BPS_PER_SIDE = 5
COST_PER_SIDE = COST_BPS_PER_SIDE / 10_000
IMPL_VERSION = 1
METHODS = ("equal_weight", "min_variance", "hrp", "nco")
DENOISE = ("none", "rmt")
ANN = 252


# ------------------------------------------------------------------ configs
def make_config(method: str, denoise: str, window: int, role: str) -> dict:
    if method not in METHODS or denoise not in DENOISE:
        raise ValueError(f"unknown method/denoise {method}/{denoise}")
    if method == "equal_weight" and denoise != "none":
        raise ValueError("equal_weight has no denoised version")
    core = {"method": method, "denoise": denoise, "window": int(window),
            "cost_bps_per_side": COST_BPS_PER_SIDE, "seed": 42, "impl_version": IMPL_VERSION}
    h = hashlib.sha1(json.dumps(core, sort_keys=True).encode()).hexdigest()[:8]
    return {"config_id": f"{method}_{denoise}_w{window}_{h}", **core, "config_hash": h, "role": role}


# ------------------------------------------------------------------ universe at t
def window_slice(returns: pd.DataFrame, t, window: int) -> pd.DataFrame:
    """The last `window` rows of returns dated on or before t (empty if fewer rows exist)."""
    hist = returns.loc[:pd.Timestamp(t)]
    if len(hist) < window:
        return hist.iloc[0:0]
    return hist.tail(window)


def usable_tickers(returns: pd.DataFrame, t, window: int) -> list[str]:
    """eligible(returns, t) (252 non-NaN returns on or before t) and no NaN inside the window."""
    t = pd.Timestamp(t)
    win = window_slice(returns, t, window)
    if win.empty:
        return []
    elig = set(eligible(returns.loc[:t], t))
    return [c for c in TICKERS if c in elig and bool(win[c].notna().all())]


# ------------------------------------------------------------------ weights at t
def _estimate(win: np.ndarray, denoise: str) -> tuple[np.ndarray, np.ndarray, dict]:
    cov = np.cov(win, rowvar=False, ddof=1)
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    info: dict = {}
    if denoise == "rmt":
        corr, info = denoise_corr(corr, win.shape[0])
        cov = corr * np.outer(std, std)
    return cov, corr, info


def weights_and_info(returns: pd.DataFrame, t, config: dict) -> tuple[pd.Series, dict]:
    """Weights at month-end t for all 20 tickers (0 for unusable ones) plus diagnostics."""
    t = pd.Timestamp(t)
    method, denoise, window = config["method"], config.get("denoise", "none"), int(config["window"])
    names = usable_tickers(returns, t, window)
    out = pd.Series(0.0, index=TICKERS, name=t)
    info: dict = {"n_eligible": len(names)}
    if not names:
        raise ValueError(f"no eligible ticker with a full {window}-day window at {t.date()}")
    if method == "equal_weight" or len(names) == 1:
        w = equal_weight(len(names))
    else:
        win = window_slice(returns, t, window)[names].to_numpy(dtype=float)
        cov, corr, dinfo = _estimate(win, denoise)
        info.update({f"rmt_{k}": v for k, v in dinfo.items()})
        if method == "min_variance":
            w, minfo = min_variance(cov)
            info.update({"solver_status": minfo["status"], "fallbacks": int(minfo["fallback"]),
                         "solver_message": minfo["message"]})
        elif method == "hrp":
            w, _ = hrp(cov, corr)
        elif method == "nco":
            w, ninfo = nco(cov, corr)
            info.update({"nco_k": ninfo["k"], "nco_silhouette": ninfo["silhouette"],
                         "fallbacks": ninfo["fallbacks"]})
        else:
            raise ValueError(f"unknown method {method}")
    out[names] = w
    return out, info


def weights_at(returns: pd.DataFrame, t: pd.Timestamp, config: dict) -> pd.Series:
    """Weights at month-end t for all 20 tickers (0 for ineligible). Uses only returns.loc[:t]."""
    return weights_and_info(returns, t, config)[0]


# ------------------------------------------------------------------ backtest
def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month present in the index."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).max().to_numpy())


def run_backtest(returns: pd.DataFrame, config: dict) -> dict:
    """Walk-forward backtest. Returns dict with DataFrames `weights`, `returns`, `diagnostics`
    and the metadata `first_rebalance`, `oos_start`, `oos_end`."""
    rets = returns[TICKERS].sort_index()
    window = int(config["window"])
    idx = rets.index
    last_day = idx.max()
    cands = [t for t in month_ends(idx) if t < last_day]  # a month-end needs a holding period after it
    rebal = [t for t in cands if len(usable_tickers(rets, t, window)) >= 2]
    if not rebal:
        raise ValueError("no month-end with >= 2 eligible tickers and a full window")
    first = rebal[0]
    rebal = [t for t in cands if t >= first]

    R = rets.to_numpy(dtype=float)
    pos = {d: i for i, d in enumerate(idx)}
    drifted = np.zeros(len(TICKERS))
    w_rows, diag_rows = [], []
    dates, gross, turn, cost = [], [], [], []
    for k, t in enumerate(rebal):
        w_s, info = weights_and_info(rets, t, config)
        target = w_s.to_numpy()
        w_rows.append(w_s)
        diag_rows.append({"date": t, **info})
        to = float(np.abs(target - drifted).sum())
        end = rebal[k + 1] if k + 1 < len(rebal) else last_day
        i0, i1 = pos[t] + 1, pos[end] + 1  # holding days: (t, end]
        cur = target.copy()
        for j in range(i0, i1):
            rd = R[j]
            miss = np.isnan(rd)
            if np.any(np.abs(cur[miss]) > 1e-12):
                raise ValueError(f"{idx[j].date()}: weight held in a ticker with a missing return")
            rd = np.where(miss, 0.0, rd)
            rp = float((cur * rd).sum())
            dates.append(idx[j])
            gross.append(rp)
            turn.append(to if j == i0 else 0.0)
            cost.append(COST_PER_SIDE * to if j == i0 else 0.0)
            cur = cur * (1.0 + rd) / (1.0 + rp)
        drifted = cur

    weights = pd.DataFrame(w_rows)
    weights.index = pd.DatetimeIndex(rebal, name="date")
    out = pd.DataFrame({"date": pd.DatetimeIndex(dates), "gross_return": gross, "turnover": turn,
                        "cost": cost})
    out["net_return"] = out["gross_return"] - out["cost"]
    return {"weights": weights, "returns": out, "diagnostics": pd.DataFrame(diag_rows),
            "first_rebalance": first, "oos_start": out["date"].min(), "oos_end": out["date"].max()}


# ------------------------------------------------------------------ metrics
def metrics(net: pd.Series, turnover_at_rebalance: pd.Series | None = None) -> dict:
    """Headline metrics on daily NET returns (rf = 0).

    ann_vol = std(ddof=1) * sqrt(252); ann_return = geometric (prod(1+r))^(252/n) - 1;
    sharpe = mean * 252 / ann_vol (arithmetic, rf = 0); max_drawdown = min(W / cummax(W) - 1) (<= 0);
    cvar_95 = -mean of the worst 5% of daily returns (reported as a positive loss);
    avg_monthly_turnover = mean turnover over rebalances excluding the first (initial build from cash).
    """
    r = pd.Series(net, dtype=float).to_numpy()
    n = len(r)
    vol = float(r.std(ddof=1) * np.sqrt(ANN))
    wealth = np.cumprod(1.0 + r)
    ann_ret = float(wealth[n - 1] ** (ANN / n) - 1.0)
    dd = wealth / np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:] - 1.0
    q = np.quantile(r, 0.05)
    out = {"ann_vol_net": vol, "ann_return_net": ann_ret,
           "sharpe_net_rf0": float(r.mean() * ANN / vol) if vol > 0 else float("nan"),
           "max_drawdown_net": float(dd.min()), "cvar95_daily_net": float(-r[r <= q].mean()), "n_days": n}
    if turnover_at_rebalance is not None:
        tv = pd.Series(turnover_at_rebalance, dtype=float).to_numpy()
        out["avg_monthly_turnover"] = float(tv[1:].mean()) if len(tv) > 1 else float("nan")
    return out


# ------------------------------------------------------------------ block bootstrap
def stationary_bootstrap_indices(n: int, n_draws: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (n_draws x n), geometric blocks with mean `block`,
    wrapping circularly."""
    p = 1.0 / block
    starts = rng.integers(0, n, size=(n_draws, n))
    new = rng.random((n_draws, n)) < p
    new[:, 0] = True
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    first_idx = np.take_along_axis(starts, last, axis=1)
    return (first_idx + (pos - last)) % n


def vol_diff_test(a: pd.Series, b: pd.Series, block: float = 21, n_draws: int = 5000,
                  seed: int = 42, chunk: int = 250) -> dict:
    """Annualised vol(a) - vol(b) on paired daily net returns with a 95% percentile interval from a
    stationary block bootstrap that resamples the same days for both series."""
    df = pd.concat([pd.Series(a, name="a"), pd.Series(b, name="b")], axis=1, join="inner").dropna()
    x = df.to_numpy(dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    diffs = []
    done = 0
    while done < n_draws:
        m = min(chunk, n_draws - done)
        ii = stationary_bootstrap_indices(n, m, block, rng)
        va = x[:, 0][ii].std(axis=1, ddof=1)
        vb = x[:, 1][ii].std(axis=1, ddof=1)
        diffs.append((va - vb) * np.sqrt(ANN))
        done += m
    d = np.concatenate(diffs)
    point = float((x[:, 0].std(ddof=1) - x[:, 1].std(ddof=1)) * np.sqrt(ANN))
    return {"vol_diff": point, "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975)), "n_days": n}
