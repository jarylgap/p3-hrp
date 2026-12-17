"""Make the three presentation figures from audited CSVs in report/ only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP, FIG = ROOT / "report", ROOT / "figures"
FIG.mkdir(exist_ok=True)

IDS = {
    "1/N": "equal_weight_none_w252_ade97d18",
    "Min-variance": "min_variance_none_w252_fed9946e",
    "HRP": "hrp_none_w252_2c28a4c1",
    "NCO": "nco_none_w252_9b600580",
}
COL = {"1/N": "#7f7f7f", "Min-variance": "#0072B2", "HRP": "#E69F00", "NCO": "#009E73"}
plt.rcParams.update({"font.size": 14, "axes.titlesize": 20, "axes.labelsize": 16,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})
SIZE = (12, 6.75)


def save(fig, name):
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


ret = pd.read_csv(REP / "returns_daily.csv", parse_dates=["date"])
wts = pd.read_csv(REP / "weights_monthly.csv", parse_dates=["date"])
summ = pd.read_csv(REP / "results_summary.csv").set_index("config_id")
dsr = pd.read_csv(REP / "sharpe_dsr.csv").set_index("config_id")

# 1. cumulative net return
fig, ax = plt.subplots(figsize=SIZE)
for lab, cid in IDS.items():
    s = ret[ret.config_id == cid].sort_values("date").set_index("date")["net_return"]
    ax.plot(s.index, (1 + s).cumprod(), label=lab, color=COL[lab], lw=2.5)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
for a, b, t in [("2008-09-01", "2009-03-31", "2008 crisis"), ("2020-02-01", "2020-04-30", "2020 crisis")]:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="red", alpha=0.15)
    ax.text(pd.Timestamp(a), 0.98, t, transform=ax.get_xaxis_transform(), va="top",
            ha="left", fontsize=14, color="darkred")
ax.set_title("Cumulative net return (net of 5 bp per side), log scale")
ax.set_xlabel("Date")
ax.set_ylabel("Growth of $1 (log scale)")
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
fig.tight_layout()
save(fig, "cumulative_net_returns.png")

# 2. SHY weight
fig, ax = plt.subplots(figsize=SIZE)
for lab in ["Min-variance", "HRP", "NCO", "1/N"]:
    w = wts[(wts.config_id == IDS[lab]) & (wts.ticker == "SHY")].sort_values("date")
    ax.plot(w.date, w.weight, label=lab, color=COL[lab], lw=2.5)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_title("SHY weight over time (month-end target weights)")
ax.set_xlabel("Date")
ax.set_ylabel("SHY weight (% of portfolio)")
ax.grid(alpha=0.3)
ax.legend(loc="center left", ncol=2)
fig.tight_layout()
save(fig, "weights_over_time.png")

# 3. metric bars
labs = list(IDS)
panels = [
    ("Annual volatility (%)", [summ.loc[IDS[l], "ann_vol_net"] for l in labs], 100, "{:.1f}%"),
    ("Max drawdown (%)", [summ.loc[IDS[l], "max_drawdown_net"] for l in labs], 100, "{:.1f}%"),
    ("Sharpe over T-bills", [dsr.loc[IDS[l], "sharpe_net_excess"] for l in labs], 1, "{:.2f}"),
]
fig, axes = plt.subplots(1, 3, figsize=SIZE)
for ax, (t, vals, k, f) in zip(axes, panels):
    shown = [v * k for v in vals]
    bars = ax.bar(labs, shown, color=[COL[l] for l in labs])
    for b, v in zip(bars, shown):
        ax.annotate(f.format(v), (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom" if v >= 0 else "top",
                    xytext=(0, 3 if v >= 0 else -3), textcoords="offset points", fontsize=14)
    ax.set_title(t, fontsize=16)
    ax.tick_params(axis="x", rotation=45)
    ax.margins(y=0.15)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Net-of-cost risk and return, 2005-2025 (net of 5 bp per side)", fontsize=20)
fig.tight_layout()
save(fig, "metrics_bars.png")
