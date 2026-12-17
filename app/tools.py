"""Tools for the Portfolio Builder agents (spec: app/agents.md, rule 5: numbers come from tools).

Every tool is a plain Python function that returns a JSON-friendly dict. Each number sits in a
block {"value": ..., "label": ..., "source": ...}. On bad input a tool returns
{"status": "error", "tool": ..., "message": ...} instead of raising, so the agent can relay it.

Frozen method (CLAUDE.md rule 4 clarification): the weight tools call the audited
src.backtest.weights_at with src.backtest.make_config(method, "none", 252, "primary"); they never
change a setting, never estimate on returns dated after the chosen date and never train or backtest.

Read-only inputs: data/clean/returns.parquet (loaded once, cached).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from src.analysis import effective_n, period_drawdown
from src.backtest import _estimate, make_config, usable_tickers, weights_at, window_slice
from src.data import TICKERS
from src.portfolio import corr_distance, hrp_order

ROOT = Path(__file__).resolve().parents[1]
RETURNS_PATH = ROOT / "data/clean/returns.parquet"
RETURNS_SRC = "data/clean/returns.parquet"

WINDOW = 252
DENOISE = "none"
LINKAGE_METHOD = "single"
FIRST_DATE = pd.Timestamp("2005-01-03")
LAST_DATE = pd.Timestamp("2025-12-31")
WEIGHT_LABEL = "current weights"
REPLAY_LABEL = "illustrative replay"
CRISES = {"gfc_2008": ("2008-09-01", "2009-03-31"),
          "covid_2020": ("2020-02-01", "2020-04-30")}
TOOL_TO_METHOD = {"hrp": "hrp", "nco": "nco", "min_var": "min_variance", "equal_weight": "equal_weight"}
SUM_TOL = 1e-6


class ToolInputError(ValueError):
    """Bad user input; turned into a {"status": "error"} dict by the public tools."""


# ------------------------------------------------------------------ data
@lru_cache(maxsize=1)
def load_returns() -> pd.DataFrame:
    """Daily simple returns of the 20 ETFs, loaded once. Treat as read-only."""
    r = pd.read_parquet(RETURNS_PATH)
    return r[TICKERS].sort_index()


def _num(value, label: str, source: str) -> dict:
    return {"value": value, "label": label, "source": source}


def _error(tool: str, err: Exception) -> dict:
    return {"status": "error", "tool": tool, "message": str(err)}


# ------------------------------------------------------------------ validation
def _parse_date(date) -> pd.Timestamp:
    try:
        d = pd.Timestamp(date)
    except (ValueError, TypeError) as e:
        raise ToolInputError(f"cannot read the date {date!r}; use YYYY-MM-DD") from e
    if d is pd.NaT or pd.isna(d):
        raise ToolInputError(f"cannot read the date {date!r}; use YYYY-MM-DD")
    d = d.normalize()
    if d < FIRST_DATE or d > LAST_DATE:
        raise ToolInputError(f"date {d.date()} is outside the allowed range "
                             f"{FIRST_DATE.date()} to {LAST_DATE.date()}")
    return d


def _snap(returns: pd.DataFrame, d: pd.Timestamp) -> pd.Timestamp:
    """Last trading day on or before d."""
    idx = returns.index[returns.index <= d]
    if len(idx) == 0:
        raise ToolInputError(f"no trading day on or before {d.date()}")
    return pd.Timestamp(idx.max())


def _parse_tickers(tickers) -> list[str]:
    if isinstance(tickers, str):
        tickers = tickers.replace(",", " ").split()
    names = [str(t).strip().upper() for t in (tickers or []) if str(t).strip()]
    if not names:
        raise ToolInputError("no ETF was chosen; choose at least 2 of: " + " ".join(TICKERS))
    unknown = sorted({t for t in names if t not in TICKERS})
    if unknown:
        raise ToolInputError(f"unknown ticker(s) {unknown}; allowed: {' '.join(TICKERS)}")
    chosen = set(names)
    return [t for t in TICKERS if t in chosen]  # fixed project order, no duplicates


def _parse_weights(weights) -> dict[str, float]:
    """Accept {ticker: weight} or a weight-tool result; check long-only and sum to 1."""
    if isinstance(weights, dict) and isinstance(weights.get("weights"), dict):
        weights = weights["weights"].get("value", weights["weights"])
    if not isinstance(weights, dict) or not weights:
        raise ToolInputError("weights must be a non-empty mapping {ticker: weight}")
    out: dict[str, float] = {}
    for k, v in weights.items():
        t = str(k).strip().upper()
        if t not in TICKERS:
            raise ToolInputError(f"unknown ticker {k!r} in weights")
        try:
            w = float(v)
        except (TypeError, ValueError) as e:
            raise ToolInputError(f"weight of {t} is not a number: {v!r}") from e
        if not np.isfinite(w) or w < 0:
            raise ToolInputError(f"weight of {t} must be finite and >= 0, got {v!r}")
        out[t] = out.get(t, 0.0) + w
    s = sum(out.values())
    if abs(s - 1.0) > SUM_TOL:
        raise ToolInputError(f"weights must sum to 1 (got a sum off by {s - 1.0:+.2e})")
    return out


# ------------------------------------------------------------------ eligibility
def _selection(returns: pd.DataFrame, tickers, date) -> dict:
    """Validate, snap the date, and split the chosen tickers into eligible / excluded.

    Eligibility is src.backtest.usable_tickers on returns up to the snapped date with the
    non-chosen columns blanked out, so the rule is exactly the audited one."""
    chosen = _parse_tickers(tickers)
    requested = _parse_date(date)
    d = _snap(returns, requested)
    hist = returns.loc[:d].copy()  # nothing after the chosen date is ever passed on
    for t in TICKERS:
        if t not in chosen:
            hist[t] = np.nan
    used = usable_tickers(hist, d, WINDOW)
    counts = hist[chosen].notna().sum()
    excluded = []
    for t in chosen:
        if t in used:
            continue
        n = int(counts[t])
        if n < WINDOW:
            why = f"fewer than {WINDOW} daily returns on or before {d.date()} ({n} available)"
        else:
            why = f"missing return(s) inside the {WINDOW}-day window ending {d.date()}"
        excluded.append({"ticker": t, "reason": why})
    if len(used) < 2:
        raise ToolInputError(
            f"fewer than 2 eligible ETFs on {d.date()} (eligible: {used or 'none'}; "
            f"excluded: {[e['ticker'] for e in excluded]}); choose more ETFs or a later date")
    return {"chosen": chosen, "requested": requested, "date": d, "hist": hist, "used": used,
            "excluded": excluded}


def _date_block(sel: dict) -> dict:
    snapped = sel["date"] != sel["requested"]
    note = (f"{sel['requested'].date()} is not a trading day; used the last trading day before it, "
            f"{sel['date'].date()}" if snapped else "the chosen date is a trading day")
    return {"requested_date": sel["requested"].date().isoformat(),
            "date": sel["date"].date().isoformat(), "date_snapped": bool(snapped), "date_note": note}


# ------------------------------------------------------------------ weights (core)
def compute_weights(tool: str, tickers, date, returns: pd.DataFrame | None = None) -> dict:
    """Core of the four weight tools. `returns` is injectable for tests; default is the cached file."""
    if tool not in TOOL_TO_METHOD:
        raise ValueError(f"unknown weight tool {tool!r}")
    returns = load_returns() if returns is None else returns[TICKERS].sort_index()
    sel = _selection(returns, tickers, date)
    config = make_config(TOOL_TO_METHOD[tool], DENOISE, WINDOW, "primary")
    w_all = weights_at(sel["hist"], sel["date"], config)
    w = {t: float(w_all[t]) for t in sel["used"]}
    src = (f"src.backtest.weights_at with frozen config {config['config_id']} "
           f"(method {config['method']}, denoise {DENOISE}, {WINDOW}-day window, single linkage, "
           f"no tuning) on {RETURNS_SRC} up to {sel['date'].date()}")
    return {
        "status": "ok", "tool": tool, "method": config["method"], "label": WEIGHT_LABEL,
        "config_id": config["config_id"],
        **_date_block(sel),
        "tickers_chosen": sel["chosen"], "tickers_used": sel["used"], "tickers_excluded": sel["excluded"],
        "weights": _num(w, f"{WEIGHT_LABEL} ({tool}) on {sel['date'].date()}", src),
        "n_assets": _num(len(w), "number of ETFs with a weight", src),
        "window_start": sel["hist"].index[-WINDOW].date().isoformat(),
        "note": f"These are {WEIGHT_LABEL} from the frozen method, not backtest results.",
    }


def _weight_tool(tool: str, tickers, date) -> dict:
    try:
        return compute_weights(tool, tickers, date)
    except ToolInputError as e:
        return _error(tool, e)


# ------------------------------------------------------------------ weight tools (LLM-facing)
def hrp(tickers: list[str], date: str) -> dict:
    """HRP current weights for the chosen ETFs on a date (YYYY-MM-DD, 2005-01-03..2025-12-31).

    Frozen method: 252-day window of returns up to the date, correlation distance, single linkage,
    no tuning. A non-trading date is moved to the last trading day before it. ETFs without a full
    252-day window are left out and listed in tickers_excluded. Needs at least 2 eligible ETFs."""
    return _weight_tool("hrp", tickers, date)


def nco(tickers: list[str], date: str) -> dict:
    """NCO (nested clustered optimisation) current weights for the chosen ETFs on a date
    (YYYY-MM-DD, 2005-01-03..2025-12-31).

    Frozen method: 252-day window of returns up to the date, no denoising, no tuning. A non-trading
    date is moved to the last trading day before it. ETFs without a full 252-day window are left
    out and listed in tickers_excluded. Needs at least 2 eligible ETFs."""
    return _weight_tool("nco", tickers, date)


def min_var(tickers: list[str], date: str) -> dict:
    """Long-only minimum-variance current weights for the chosen ETFs on a date
    (YYYY-MM-DD, 2005-01-03..2025-12-31).

    Frozen method: sample covariance of the 252-day window up to the date, no denoising, no
    tuning. A non-trading date is moved to the last trading day before it. ETFs without a full
    252-day window are left out and listed in tickers_excluded. Needs at least 2 eligible ETFs."""
    return _weight_tool("min_var", tickers, date)


def equal_weight(tickers: list[str], date: str) -> dict:
    """Equal (1/N) current weights over the chosen ETFs that are eligible on a date
    (YYYY-MM-DD, 2005-01-03..2025-12-31).

    A non-trading date is moved to the last trading day before it. ETFs without a full 252-day
    window are left out and listed in tickers_excluded. Needs at least 2 eligible ETFs."""
    return _weight_tool("equal_weight", tickers, date)


# ------------------------------------------------------------------ stress test
def replay(weights: dict[str, float], start, end, returns: pd.DataFrame) -> dict:
    """Buy-and-hold replay of fixed weights over [start, end] (both inclusive), no rebalancing,
    no costs. Requires every held ticker to have a return on every day of the window."""
    win = returns.loc[pd.Timestamp(start):pd.Timestamp(end)]
    held = [t for t in TICKERS if weights.get(t, 0.0) > 0]
    w = np.array([weights[t] for t in held], dtype=float)
    growth = np.cumprod(1.0 + win[held].to_numpy(dtype=float), axis=0)  # per-asset wealth / start
    wealth = growth @ w  # portfolio wealth, 1 at the start of the window
    daily = wealth / np.concatenate([[1.0], wealth[:-1]]) - 1.0
    return {"dates": [d.date().isoformat() for d in win.index], "wealth": wealth, "daily": daily}


def stress_core(weights, date, returns: pd.DataFrame | None = None) -> dict:
    """Core of stress_test. `returns` is injectable for tests; default is the cached file."""
    returns = load_returns() if returns is None else returns[TICKERS].sort_index()
    w = _parse_weights(weights)
    d = _parse_date(date)
    held = [t for t in TICKERS if w.get(t, 0.0) > 0]
    src = f"buy-and-hold replay of the given weights on {RETURNS_SRC} (app/tools.py replay)"
    crises = {}
    for name, (start, end) in CRISES.items():
        block: dict = {"window": {"start": start, "end": end}, "label": REPLAY_LABEL}
        if pd.Timestamp(end) > d:
            block.update(status="skipped",
                         reason=f"the {name} window ends on {end}, after the chosen date {d.date()}")
            crises[name] = block
            continue
        win = returns.loc[pd.Timestamp(start):pd.Timestamp(end)]
        no_data = [t for t in held if win[t].isna().all()]
        partial = [t for t in held if t not in no_data and win[t].isna().any()]
        block["tickers_no_data"] = no_data
        block["tickers_partial_data"] = partial
        if no_data or partial:
            block.update(status="excluded",
                         reason=("held ticker(s) without a return on every day of the window: "
                                 f"{no_data + partial}; the crisis is not replayed for this portfolio "
                                 "(weights are not renormalised)"))
            crises[name] = block
            continue
        r = replay(w, start, end, returns)
        n = len(r["dates"])
        block.update(
            status="ok",
            first_day=r["dates"][0], last_day=r["dates"][-1],
            n_days=_num(n, "trading days in the replay window", RETURNS_SRC),
            cumulative_return=_num(float(r["wealth"][-1] - 1.0),
                                   f"cumulative return, {REPLAY_LABEL}, {name}, no costs", src),
            daily_returns=_num({dt: float(x) for dt, x in zip(r["dates"], r["daily"])},
                               f"daily portfolio return, {REPLAY_LABEL}, {name}", src),
            wealth_path=_num({dt: float(x) for dt, x in zip(r["dates"], r["wealth"])},
                             f"portfolio value (start = 1), {REPLAY_LABEL}, {name}", src),
        )
        crises[name] = block
    return {"status": "ok", "tool": "stress_test", "label": REPLAY_LABEL, "date": d.date().isoformat(),
            "held_tickers": held, "crises": crises,
            "note": ("Illustrative replay, not a backtest: today's weights held without rebalancing "
                     "(they drift with prices) through past crises. No transaction costs are applied.")}


def stress_test(weights: dict[str, float], date: str) -> dict:
    """Illustrative replay (not a backtest) of fixed weights through the 2008 crisis
    (2008-09-01..2009-03-31) and the 2020 crisis (2020-02-01..2020-04-30).

    weights: {ticker: weight}, >= 0, summing to 1 (or a weight-tool result). date: the chosen date.
    Weights are bought at the start of each window and held without rebalancing; no costs. A crisis
    whose window ends after the date is skipped. If a held ticker has no data on some day of a
    window, that crisis is excluded for this portfolio and the ticker is listed.
    Returns per crisis: cumulative_return, daily_returns, wealth_path, tickers_no_data."""
    try:
        return stress_core(weights, date)
    except ToolInputError as e:
        return _error("stress_test", e)


# ------------------------------------------------------------------ dendrogram
def dendrogram_core(tickers, date, returns: pd.DataFrame | None = None) -> dict:
    """Core of dendrogram_data. `returns` is injectable for tests; default is the cached file."""
    returns = load_returns() if returns is None else returns[TICKERS].sort_index()
    sel = _selection(returns, tickers, date)
    names = sel["used"]
    win = window_slice(sel["hist"], sel["date"], WINDOW)[names].to_numpy(dtype=float)
    _, corr, _ = _estimate(win, DENOISE)
    link = linkage(squareform(corr_distance(corr), checks=False), method=LINKAGE_METHOD)
    order = hrp_order(corr)
    n = len(names)
    src = (f"{WINDOW}-day window of {RETURNS_SRC} up to {sel['date'].date()}; correlation as "
           f"src.backtest._estimate, distance src.portfolio.corr_distance, scipy {LINKAGE_METHOD} linkage")
    merges = []
    for i, (a, b, dist, cnt) in enumerate(link):
        def name(k):
            k = int(k)
            return names[k] if k < n else f"cluster_{k}"
        merges.append({"cluster": f"cluster_{n + i}", "left": name(a), "right": name(b),
                       "distance": float(dist), "size": int(cnt)})
    return {
        "status": "ok", "tool": "dendrogram_data", **_date_block(sel),
        "tickers_chosen": sel["chosen"], "tickers_used": names, "tickers_excluded": sel["excluded"],
        "leaf_order": {"value": [names[i] for i in order],
                       "label": "dendrogram leaf order (HRP quasi-diagonal order)",
                       "source": src + "; src.portfolio.hrp_order"},
        "linkage": _num([[float(x) for x in row] for row in link],
                        "scipy linkage matrix [left id, right id, distance, size]; ids < n are "
                        "tickers_used positions, id n+i is the cluster made in row i", src),
        "merges": _num(merges, "merge steps of the single-linkage tree, distance sqrt(0.5(1-rho))", src),
        "correlation": _num({a: {b: float(corr[i, j]) for j, b in enumerate(names)}
                             for i, a in enumerate(names)},
                            f"correlation of daily returns, {WINDOW}-day window", src),
    }


def dendrogram_data(tickers: list[str], date: str) -> dict:
    """Clustering of the chosen ETFs on a date (YYYY-MM-DD, 2005-01-03..2025-12-31): the same
    252-day window, correlation distance sqrt(0.5(1-rho)) and single linkage as HRP.

    Returns leaf_order (the HRP order), linkage (scipy matrix), merges (readable merge steps with
    distances) and the window's correlation matrix. Ineligible ETFs are left out and listed."""
    try:
        return dendrogram_core(tickers, date)
    except ToolInputError as e:
        return _error("dendrogram_data", e)


# ------------------------------------------------------------------ concentration
def concentration(weights: dict[str, float]) -> dict:
    """Concentration of a weight set: largest weight and its ticker, effective number of assets
    (1 / sum of squared weights) and the weight per ticker (largest first).

    weights: {ticker: weight}, >= 0, summing to 1 (or a weight-tool result)."""
    try:
        w = _parse_weights(weights)
    except ToolInputError as e:
        return _error("concentration", e)
    src = "computed from the given weights (app/tools.py concentration; src.analysis.effective_n)"
    ordered = sorted(w.items(), key=lambda kv: (-kv[1], TICKERS.index(kv[0])))
    top_t, top_w = ordered[0]
    return {"status": "ok", "tool": "concentration",
            "max_weight": _num(float(top_w), "largest weight", src),
            "max_weight_ticker": top_t,
            "effective_n": _num(effective_n(list(w.values())), "effective number of assets 1/sum(w^2)", src),
            "n_assets": _num(sum(1 for x in w.values() if x > 0), "number of ETFs with weight > 0", src),
            "weights": _num(dict(ordered), "weight per ticker, largest first", src)}


# ------------------------------------------------------------------ max drawdown
def max_drawdown(returns) -> dict:
    """Maximum drawdown (<= 0) of a path of daily simple returns, measured from the start value
    (wealth 1 before the first day, so a loss on day one counts).

    returns: a list of daily returns, a {date: return} mapping (e.g. a crisis's daily_returns
    from stress_test), or a block {"value": ...} holding either."""
    try:
        if isinstance(returns, dict) and "value" in returns:
            returns = returns["value"]
        if isinstance(returns, dict):
            items = sorted(returns.items(), key=lambda kv: str(kv[0]))
            r = np.array([float(v) for _, v in items], dtype=float)
        else:
            r = np.array([float(v) for v in (returns or [])], dtype=float)
        if r.size == 0:
            raise ToolInputError("the return path is empty")
        if not np.all(np.isfinite(r)) or np.any(r <= -1.0):
            raise ToolInputError("returns must be finite and greater than -1")
    except ToolInputError as e:
        return _error("max_drawdown", e)
    except (TypeError, ValueError) as e:
        return _error("max_drawdown", ToolInputError(f"cannot read the return path: {e}"))
    return {"status": "ok", "tool": "max_drawdown",
            "max_drawdown": _num(period_drawdown(r),
                                 "maximum drawdown from the start value (<= 0)",
                                 "src.analysis.period_drawdown on the given return path"),
            "n_days": _num(int(r.size), "days in the return path", "the given return path")}


TOOLS = {"hrp": hrp, "nco": nco, "min_var": min_var, "equal_weight": equal_weight,
         "stress_test": stress_test, "dendrogram_data": dendrogram_data,
         "concentration": concentration, "max_drawdown": max_drawdown}
