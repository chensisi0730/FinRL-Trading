"""OOS evaluation: metrics, equity curve, comparison vs benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_metrics(
    rets: pd.Series,
    cost_bps: float = 0.0,
    turnover: Optional[pd.Series] = None,
    bars_per_year: float = 252.0,
) -> Dict[str, float]:
    r = rets.dropna()
    if turnover is not None:
        r = r - turnover.reindex(r.index).fillna(0.0) * (cost_bps / 1e4)
    eq = (1.0 + r).cumprod()
    n = len(r)
    years = n / float(bars_per_year) if n else 0.0
    total = float(eq.iloc[-1] - 1.0) if n else 0.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    vol = float(r.std() * np.sqrt(bars_per_year)) if n else 0.0
    sharpe = float(r.mean() / (r.std() + 1e-12) * np.sqrt(bars_per_year)) if n else 0.0
    downside = r[r < 0]
    sortino = float(r.mean() / (downside.std() + 1e-12) * np.sqrt(bars_per_year)) if len(downside) > 5 else 0.0
    dd = eq / eq.cummax() - 1.0
    maxdd = float(dd.min()) if n else 0.0
    calmar = float(cagr / abs(maxdd)) if maxdd < 0 else 0.0
    win = float((r > 0).mean()) if n else 0.0
    return {
        "Total_Return": total, "CAGR": cagr, "Ann_Vol": vol, "Sharpe": sharpe,
        "Sortino": sortino, "MaxDD": maxdd, "Calmar": calmar, "WinRate": win, "Bars": n,
    }


def report(
    strategy_rets: pd.Series,
    benchmarks: Dict[str, pd.Series],
    out_dir: str,
    cost_bps: float,
    turnover: Optional[pd.Series] = None,
    title: str = "RL Portfolio (OOS)",
    bars_per_year: float = 252.0,
) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = [{"Strategy": title, **compute_metrics(strategy_rets, cost_bps, turnover, bars_per_year=bars_per_year)}]
    if turnover is not None:
        rows[0]["AvgTurnover"] = float(turnover.mean())
    for name, r in benchmarks.items():
        rows.append({"Strategy": name, **compute_metrics(r.reindex(strategy_rets.index), bars_per_year=bars_per_year)})
    table = pd.DataFrame(rows)

    table.to_csv(out / "oos_metrics.csv", index=False)
    strategy_rets.to_csv(out / "oos_returns.csv", header=["ret"])
    if turnover is not None:
        turnover.to_csv(out / "oos_turnover.csv", header=["turnover"])

    print("\n" + "=" * 78)
    print(f" {title}  (cost {cost_bps:.0f} bps)")
    print("=" * 78)
    disp = table.copy()
    for c in ["Total_Return", "CAGR", "Ann_Vol", "MaxDD", "WinRate"]:
        disp[c] = disp[c].map(lambda x: f"{x:.2%}")
    for c in ["Sharpe", "Sortino", "Calmar"]:
        disp[c] = disp[c].map(lambda x: f"{x:.2f}")
    print(disp.to_string(index=False))
    print(f"\nSaved metrics/returns -> {out}")

    # equity + drawdown chart
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    eq_s = (1 + strategy_rets.fillna(0)).cumprod()
    ax1.plot(eq_s.index, eq_s.values, lw=1.6, label=title)
    for name, r in benchmarks.items():
        eq_b = (1 + r.reindex(strategy_rets.index).fillna(0)).cumprod()
        ax1.plot(eq_b.index, eq_b.values, lw=1.0, alpha=0.75, label=name)
    ax1.set_yscale("log")
    ax1.set_ylabel("Equity (log)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left")
    ax1.set_title(f"{title} — Out-of-Sample Equity vs Benchmarks")

    dd = eq_s / eq_s.cummax() - 1.0
    ax2.fill_between(dd.index, dd.values, 0, color="crimson", alpha=0.35)
    ax2.set_ylabel("Drawdown")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "oos_equity.png", dpi=140)
    plt.close(fig)
    print(f"Saved chart -> {out / 'oos_equity.png'}")
    return table
