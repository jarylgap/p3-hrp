"""Deterministic leakage and rule checks for the P3 audit gates.

Run from the project root with the project venv:

    .venv/Scripts/python .claude/skills/leakage-audit/scripts/audit_checks.py <check> [--run DIR]

Checks: data | lookahead | costs | trials | static | app | report | all
Each check prints one JSON line: {"check", "status", "evidence"}.
status is PASS, FAIL, REVIEW (needs the auditor's judgement) or NOT_RUN (could not run;
never counts as a pass). Exit code is 1 if any check is FAIL or NOT_RUN.

The script only reads files. It never writes anything.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

TICKERS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY SPY EFA EEM IEF TLT LQD HYG GLD DBC VNQ SHY".split()
COST_PER_SIDE = 0.0005
MIN_OBS = 252
SEED = 42
ATOL = 1e-8


def out(check: str, status: str, evidence) -> str:
    print(json.dumps({"check": check, "status": status, "evidence": evidence}, default=str))
    return status


def not_run(check: str, err: BaseException) -> str:
    return out(check, "NOT_RUN", f"{type(err).__name__}: {err}")


# ---------------------------------------------------------------- data (gate A)
def _raw_close(raw: pd.DataFrame) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        for lvl in range(raw.columns.nlevels):
            if "Close" in raw.columns.get_level_values(lvl):
                return raw.xs("Close", axis=1, level=lvl)
    return raw


def check_data() -> str:
    name = "data"
    try:
        prices = pd.read_parquet(ROOT / "data/clean/prices.parquet")
        rets = pd.read_parquet(ROOT / "data/clean/returns.parquet")
        raw = _raw_close(pd.read_parquet(ROOT / "data/raw/prices_raw.parquet"))
    except Exception as e:  # noqa: BLE001
        return not_run(name, e)

    problems = []
    if list(prices.columns) != TICKERS:
        problems.append(f"columns are {list(prices.columns)}, expected the fixed 20 in order")
    for label, df in (("prices", prices), ("returns", rets)):
        if not df.index.is_monotonic_increasing or not df.index.is_unique:
            problems.append(f"{label} index not sorted/unique")
    raw.index = pd.to_datetime(raw.index).tz_localize(None) if getattr(raw.index, "tz", None) else pd.to_datetime(raw.index)

    filled = {}
    for t in TICKERS:
        if t not in raw.columns or t not in prices.columns:
            problems.append(f"{t} missing from raw or clean")
            continue
        raw_first = raw[t].first_valid_index()
        clean_first = prices[t].first_valid_index()
        if clean_first is None or raw_first is None:
            problems.append(f"{t} has no data")
            continue
        if clean_first < raw_first:
            problems.append(f"BACK-FILL: {t} clean starts {clean_first.date()} before raw {raw_first.date()}")
        r = raw[t].reindex(prices.index)
        both = r.notna() & prices[t].notna()
        diff = (prices[t][both] / r[both] - 1).abs()
        if (diff > 1e-9).any():
            problems.append(f"{t}: {int((diff > 1e-9).sum())} clean values differ from raw")
        added = prices[t].notna() & r.isna() & (prices.index >= raw_first)
        if added.any():
            runs = added.astype(int).groupby((~added).cumsum()).sum()
            if (runs > 1).any():
                problems.append(f"{t}: forward-fill longer than 1 day")
            filled[t] = int(added.sum())

    expected = prices.pct_change(fill_method=None)
    common = expected.index.intersection(rets.index)
    if not np.allclose(expected.loc[common, TICKERS].values, rets.loc[common, TICKERS].values, atol=1e-12, equal_nan=True):
        problems.append("returns.parquet is not prices.pct_change(fill_method=None)")

    try:
        from src.data import eligible  # noqa: WPS433
        rng = np.random.default_rng(SEED)
        for t in rets.index[[300, len(rets) // 2, -30]] if len(rets) > 400 else []:
            base = sorted(eligible(rets, t, MIN_OBS))
            trunc = sorted(eligible(rets.loc[:t], t, MIN_OBS))
            noisy = rets.copy()
            after = noisy.index > t
            noisy.loc[after] = rng.normal(0, 0.02, size=noisy.loc[after].shape)
            if not (base == trunc == sorted(eligible(noisy, t, MIN_OBS))):
                problems.append(f"eligible() changes with data after {t.date()}")
            manual = sorted(c for c in TICKERS if rets.loc[:t, c].notna().sum() >= MIN_OBS)
            if base != manual:
                problems.append(f"eligible() at {t.date()} gives {base}, rule gives {manual}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"could not test src.data.eligible: {type(e).__name__}: {e}")

    first = {t: str(prices[t].first_valid_index().date()) for t in TICKERS if t in prices and prices[t].notna().any()}
    ev = {"problems": problems, "first_valid": first, "forward_filled_days": filled}
    return out(name, "FAIL" if problems else "PASS", ev)


# ---------------------------------------------------------------- results (gate B)
def _configs(run: Path):
    base = run / "02_ml-modeler_results"
    if not base.is_dir():
        raise FileNotFoundError(f"{base} not found")
    dirs = sorted(p for p in base.iterdir() if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"no result folders in {base}")
    return dirs


def _load(cfg_dir: Path):
    cfg = json.loads((cfg_dir / "config.json").read_text())
    w = pd.read_csv(cfg_dir / "weights.csv", index_col=0, parse_dates=True)
    r = pd.read_csv(cfg_dir / "returns.csv", parse_dates=["date"]).set_index("date")
    return cfg, w, r


def check_lookahead(run: Path) -> str:
    name = "lookahead"
    try:
        dirs = _configs(run)
        rets = pd.read_parquet(ROOT / "data/clean/returns.parquet")
        from src.backtest import weights_at  # noqa: WPS433
        from src.data import eligible  # noqa: WPS433
    except Exception as e:  # noqa: BLE001
        return not_run(name, e)

    rng = np.random.default_rng(SEED)
    per_config = {}
    for d in dirs:
        probs = []
        try:
            cfg, w, _ = _load(d)
            w = w.reindex(columns=TICKERS).fillna(0.0)
            if (w.values < -1e-12).any() or not np.allclose(w.sum(axis=1), 1.0, atol=1e-8):
                probs.append("weights negative or not summing to 1")
            for t in w.index:
                inelig = set(TICKERS) - set(eligible(rets, t, MIN_OBS))
                bad = [c for c in inelig if abs(w.at[t, c]) > 1e-12]
                if bad:
                    probs.append(f"{t.date()}: weight on ineligible {bad}")
            idx = sorted(set([0, len(w) - 1] + list(np.linspace(0, len(w) - 1, 10).astype(int))))
            for i in idx:
                t = w.index[i]
                full = weights_at(rets, t, cfg).reindex(TICKERS).fillna(0.0)
                trunc = weights_at(rets.loc[:t], t, cfg).reindex(TICKERS).fillna(0.0)
                noisy = rets.copy()
                after = noisy.index > t
                noisy.loc[after] = rng.normal(0, 0.02, size=noisy.loc[after].shape)
                nz = weights_at(noisy, t, cfg).reindex(TICKERS).fillna(0.0)
                if not (np.allclose(full, trunc, atol=1e-10) and np.allclose(full, nz, atol=1e-10)):
                    probs.append(f"LOOK-AHEAD: weights at {t.date()} change with data after t")
                if not np.allclose(full.values, w.loc[t].values, atol=1e-8):
                    probs.append(f"{t.date()}: weights_at() differs from saved weights.csv")
        except Exception as e:  # noqa: BLE001
            probs.append(f"NOT_RUN {type(e).__name__}: {e}")
        per_config[d.name] = probs or "ok"
    failed = any(v != "ok" for v in per_config.values())
    notrun = any(isinstance(v, list) and any(p.startswith("NOT_RUN") for p in v) for v in per_config.values())
    return out(name, "NOT_RUN" if notrun else ("FAIL" if failed else "PASS"), per_config)


def check_costs(run: Path) -> str:
    """Re-simulate each config from weights.csv + returns: checks timing (held over t+1), drift, turnover and 5 bp/side."""
    name = "costs_and_timing"
    try:
        dirs = _configs(run)
        rets = pd.read_parquet(ROOT / "data/clean/returns.parquet")[TICKERS]
    except Exception as e:  # noqa: BLE001
        return not_run(name, e)

    per_config = {}
    for d in dirs:
        probs = []
        try:
            cfg, w, r = _load(d)
            w = w.reindex(columns=TICKERS).fillna(0.0)
            if float(cfg.get("cost_bps_per_side", -1)) != 5:
                probs.append(f"cost_bps_per_side is {cfg.get('cost_bps_per_side')}, must be 5")
            if not np.allclose(r["net_return"], r["gross_return"] - r["cost"], atol=1e-12):
                probs.append("net_return != gross_return - cost")
            drifted = pd.Series(0.0, index=TICKERS)
            reb = list(w.index)
            sim_g, sim_c = {}, {}
            for k, t in enumerate(reb):
                target = w.loc[t]
                turnover = float((target - drifted).abs().sum())
                end = reb[k + 1] if k + 1 < len(reb) else r.index.max()
                days = rets.index[(rets.index > t) & (rets.index <= end)]
                cur = target.copy()
                for j, day in enumerate(days):
                    rd = rets.loc[day]
                    if (cur[rd.isna()].abs() > 1e-12).any():
                        probs.append(f"{day.date()}: weight held in ticker with missing return")
                    rd = rd.fillna(0.0)
                    rp = float((cur * rd).sum())
                    sim_g[day] = rp
                    sim_c[day] = COST_PER_SIDE * turnover if j == 0 else 0.0
                    cur = cur * (1 + rd) / (1 + rp)
                drifted = cur
            sim = pd.DataFrame({"g": sim_g, "c": sim_c})
            common = sim.index.intersection(r.index)
            missing = len(sim.index.difference(r.index)) + len(r.index.difference(sim.index))
            if missing:
                probs.append(f"{missing} dates differ between returns.csv and the holding periods implied by weights.csv")
            g_err = (sim.loc[common, "g"] - r.loc[common, "gross_return"]).abs()
            c_err = (sim.loc[common, "c"] - r.loc[common, "cost"]).abs()
            if (g_err > ATOL).any():
                probs.append(f"gross returns do not match weights held over t+1 (max err {g_err.max():.2e}, first {g_err.idxmax().date()})")
            if (c_err > ATOL).any():
                probs.append(f"costs do not match 5 bp x turnover on first day of holding month (max err {c_err.max():.2e})")
        except Exception as e:  # noqa: BLE001
            probs.append(f"NOT_RUN {type(e).__name__}: {e}")
        per_config[d.name] = probs or "ok"
    notrun = any(isinstance(v, list) and any(p.startswith("NOT_RUN") for p in v) for v in per_config.values())
    failed = any(v != "ok" for v in per_config.values())
    return out(name, "NOT_RUN" if notrun else ("FAIL" if failed else "PASS"), per_config)


TRIAL_COLS = ["trial_id", "timestamp_utc", "run_id", "config_id", "method", "denoise", "window",
              "cost_bps_per_side", "seed", "role", "status", "notes"]


def check_trials(run: Path) -> str:
    name = "trials"
    try:
        trials = pd.read_csv(run / "02_ml-modeler_trials.csv")
        dirs = _configs(run)
    except Exception as e:  # noqa: BLE001
        return not_run(name, e)
    probs = []
    miss = [c for c in TRIAL_COLS if c not in trials.columns]
    if miss:
        probs.append(f"trials file missing columns {miss}")
    if "trial_id" in trials and trials["trial_id"].duplicated().any():
        probs.append("duplicate trial_id")
    ok_ids = set(trials.loc[trials.get("status", pd.Series(dtype=str)) == "ok", "config_id"]) if "config_id" in trials else set()
    unlogged = [d.name for d in dirs if d.name not in ok_ids]
    if unlogged:
        probs.append(f"results without an ok trial row: {unlogged}")
    if "seed" in trials and (trials["seed"] != SEED).any():
        probs.append("trial with seed != 42")
    if "cost_bps_per_side" in trials and (trials["cost_bps_per_side"] != 5).any():
        probs.append("trial with cost != 5 bp per side")
    log = ROOT / "report/trials_log.csv"
    if log.exists():
        lg = pd.read_csv(log)
        if "audit_verdict" not in lg.columns:
            probs.append("report/trials_log.csv has no audit_verdict column")
        if "trial_id" in lg and "trial_id" in trials and set(trials["trial_id"]) & set(lg["trial_id"]):
            probs.append("trial_id already used in report/trials_log.csv")
    roles = trials["role"].value_counts().to_dict() if "role" in trials else {}
    return out(name, "FAIL" if probs else "PASS", {"problems": probs, "n_trials": len(trials), "roles": roles})


# ---------------------------------------------------------------- static code scan
PATTERNS = [
    (r"random_state\s*=\s*(?!42\b)\w+", "FAIL", "random_state not 42"),
    (r"seed\s*\(\s*(?!42\b)\w+", "FAIL", "seed call not 42"),
    (r"default_rng\(\s*\)", "FAIL", "unseeded default_rng()"),
    (r"shuffle\s*=\s*True", "FAIL", "shuffled split"),
    (r"\bKFold\(|\btrain_test_split\(", "REVIEW", "non-time-ordered split helper"),
    (r"bfill|backfill|method\s*=\s*['\"]bfill", "FAIL", "back-fill"),
    (r"\.shift\(\s*-", "REVIEW", "negative shift (uses future rows)"),
    (r"center\s*=\s*True", "FAIL", "centered rolling window"),
    (r"\.iloc\[\s*-1\s*\]|\.loc\[[^\]]*:\s*\]", "REVIEW", "end-of-sample access; confirm it is sliced to t first"),
]


def _py_files(*dirs):
    for d in dirs:
        p = ROOT / d
        if p.is_dir():
            yield from (f for f in p.rglob("*.py") if ".venv" not in f.parts)


SEED_ARG = re.compile(r"(?:random_state\s*=\s*|seed\s*\(\s*)([A-Za-z_]\w*)")


def _seed_constant(text: str, ident: str):
    """Value of a module-level `IDENT = <int>` in the same file; None if absent or not unique."""
    vals = re.findall(rf"^{re.escape(ident)}\s*(?::\s*int\s*)?=\s*(\d+)\s*(?:#.*)?$", text, flags=re.M)
    return int(vals[0]) if len(set(vals)) == 1 and len(vals) >= 1 else None


def check_static() -> str:
    name = "static"
    hits = []
    for f in _py_files("src", "app", "notebooks"):
        text = f.read_text(encoding="utf-8", errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            for pat, sev, why in PATTERNS:
                if re.search(pat, line):
                    m = SEED_ARG.search(line) if why in ("random_state not 42", "seed call not 42") else None
                    if m:  # a named seed: resolve it to a constant in the same file
                        val = _seed_constant(text, m.group(1))
                        if val == 42:
                            continue
                        if val is None:
                            sev, why = "REVIEW", f"seed given by name {m.group(1)!r}; could not resolve it to a constant in this file"
                        else:
                            why = f"{m.group(1)} = {val}, not 42"
                    hits.append({"file": str(f.relative_to(ROOT)), "line": n, "severity": sev, "why": why, "code": line.strip()[:160]})
    status = "FAIL" if any(h["severity"] == "FAIL" for h in hits) else ("REVIEW" if hits else "PASS")
    return out(name, status, hits)


# ---------------------------------------------------------------- app (gate C)
def check_app() -> str:
    name = "app"
    probs, review = [], []
    for f in _py_files("app"):
        text = f.read_text(encoding="utf-8", errors="replace")
        rel = str(f.relative_to(ROOT))
        for pat, why in [(r"\.fit\(|run_backtest\(|partial_fit\(", "trains or backtests inside the app (rule 4)"),
                         (r"sk-ant-[A-Za-z0-9_-]{10,}", "API key in code (rule 6)"),
                         (r"ANTHROPIC_API_KEY\s*=\s*['\"][^'\"]+['\"]", "hard-coded key (rule 6)")]:
            for m in re.finditer(pat, text):
                probs.append(f"{rel}: {why}: {m.group(0)[:40]}")
        if re.search(r"ChatAnthropic|langgraph", text):
            review.append(f"{rel}: uses the LLM; confirm every displayed number comes from a tool result (rule 5)")
    try:
        tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, cwd=ROOT, check=True).stdout.split()
        for bad in (".env", ".streamlit/secrets.toml"):
            if bad in tracked:
                probs.append(f"{bad} is tracked by git (rule 6)")
        for f in tracked:
            p = ROOT / f
            if p.is_file() and p.stat().st_size < 2_000_000:
                if re.search(r"sk-ant-[A-Za-z0-9_-]{20,}", p.read_text(encoding="utf-8", errors="ignore")):
                    probs.append(f"possible API key in tracked file {f}")
    except Exception as e:  # noqa: BLE001
        return not_run(name, e)
    if not list(_py_files("app")):
        return out(name, "NOT_RUN", "no Python files in app/")
    status = "FAIL" if probs else ("REVIEW" if review else "PASS")
    return out(name, status, {"problems": probs, "review": review})


# ---------------------------------------------------------------- report (gate D)
def check_report(run: Path) -> str:
    name = "report"
    try:
        claims = pd.read_csv(run / "04_report-writer_claims.csv")
    except Exception as e:  # noqa: BLE001
        return not_run(name, e)
    probs = []
    has_key = "key_column" in claims.columns
    has_scale = "scale" in claims.columns
    for _, c in claims.iterrows():
        try:
            df = pd.read_csv(ROOT / c["file"])
            # key_column (optional): column(s) joined by '+'; row_key then joins their values by '|'.
            # Default: the first column (old behaviour).
            kc = c["key_column"] if has_key and pd.notna(c["key_column"]) else df.columns[0]
            cols = str(kc).split("+")
            key = df[cols].astype(str).agg("|".join, axis=1)
            row = df[key == str(c["row_key"])]
            if len(row) != 1:
                raise ValueError(f"row_key {c['row_key']!r} matches {len(row)} rows on {kc}")
            # scale (optional): multiply the CSV value, e.g. 100 for a percentage in the report.
            scale = float(c["scale"]) if has_scale and pd.notna(c["scale"]) else 1.0
            if scale not in (1.0, 100.0):
                raise ValueError(f"scale must be 1 or 100, got {scale}")
            val = float(row[c["column"]].iloc[0]) * scale
            dec = max(0, int(c.get("decimals", 4)))
            if round(val, dec) != round(float(c["value"]), dec):
                probs.append(f"claim {c['claim_id']}: report says {c['value']}, {c['file']} has {val}")
        except Exception as e:  # noqa: BLE001
            probs.append(f"claim {c.get('claim_id')}: cannot trace ({type(e).__name__}: {e})")
    figs = []
    try:
        from PIL import Image
        for f in (ROOT / "figures").glob("*.png"):
            dpi = Image.open(f).info.get("dpi", (0, 0))[0]
            if round(dpi) != 150:
                figs.append(f"{f.name}: {dpi} dpi")
    except Exception as e:  # noqa: BLE001
        figs.append(f"could not check dpi: {e}")
    probs += figs
    md = ROOT / "report/report.md"
    untraced = []
    if md.exists():
        nums = set(re.findall(r"(?<![\w.])-?\d+\.\d+%?", md.read_text(encoding="utf-8")))
        claimed = {str(v) for v in claims["value"]}
        untraced = sorted(n for n in nums if n.rstrip("%") not in claimed)
    status = "FAIL" if probs else ("REVIEW" if untraced else "PASS")
    return out(name, status, {"problems": probs, "numbers_in_report_without_claim": untraced[:50]})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["data", "lookahead", "costs", "trials", "static", "app", "report", "all"])
    ap.add_argument("--run", type=Path, help="run folder _workspace/runs/<run_id>")
    a = ap.parse_args()
    needs_run = {"lookahead", "costs", "trials", "report"}
    if (a.check in needs_run or a.check == "all") and a.run is None and a.check != "all":
        ap.error(f"{a.check} needs --run")
    todo = ["data", "static", "lookahead", "costs", "trials", "app", "report"] if a.check == "all" else [a.check]
    statuses = []
    for c in todo:
        try:
            if c in needs_run:
                if a.run is None:
                    statuses.append(out(c, "NOT_RUN", "no --run given"))
                    continue
                fn = {"lookahead": check_lookahead, "costs": check_costs, "trials": check_trials, "report": check_report}[c]
                statuses.append(fn(a.run))
            else:
                statuses.append({"data": check_data, "static": check_static, "app": check_app}[c]())
        except Exception:  # noqa: BLE001
            statuses.append(out(c, "NOT_RUN", traceback.format_exc(limit=3)))
    return 1 if any(s in ("FAIL", "NOT_RUN") for s in statuses) else 0


if __name__ == "__main__":
    sys.exit(main())
