#!/usr/bin/env python3
"""Build a side-by-side ablation table for StockFormer sentiment modes.

Consumes the artifacts already written by ``walkforward`` / ``all`` (``fold_ic.csv`` +
``oos_scores.npy``) and re-runs the *portfolio construction only* (seconds, no GPU), so the
same OOS predictions are scored under identical rules for every mode:

  off   (F=20, M=6)  -> src/strategies/output/stock_former
  dsa   (F=24, M=9)  -> src/strategies/output/stock_former_dsa
  news  (F=25, M=6)  -> src/strategies/output/stock_former_news
  all   (F=29, M=9)  -> src/strategies/output/stock_former_all

Examples:
  # 4-mode ablation at Top25 long-only, plus the 70/30 long-short book (short capped at 30%)
  /home/css/miniconda3/bin/python3 scripts/compare_sentiment_modes.py --top-k 25 --short-ratio 0.3

  # only the modes whose out-dir exists, custom dirs
  /home/css/miniconda3/bin/python3 scripts/compare_sentiment_modes.py \
      --dir off=src/strategies/output/stock_former --dir dsa=src/strategies/output/stock_former_dsa
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.rl_portfolio.backtest import compute_metrics  # noqa: E402
from src.stock_former.config import SFConfig  # noqa: E402
from src.stock_former.data import load_panel  # noqa: E402
from src.stock_former.train import backtest_scores  # noqa: E402

DEFAULT_DIRS: Dict[str, str] = {
    "off": "src/strategies/output/stock_former",
    "dsa": "src/strategies/output/stock_former_dsa",
    "news": "src/strategies/output/stock_former_news",
    "all": "src/strategies/output/stock_former_all",
}
DIM = {"off": (20, 6), "dsa": (24, 9), "news": (25, 6), "all": (29, 9)}


def ic_stats(out: Path) -> Optional[Dict[str, float]]:
    path = out / "fold_ic.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "test_ic" not in df:
        return None
    t = df["test_ic"].dropna().to_numpy(dtype=float)
    if not len(t):
        return None
    return {
        "years": int(len(t)),
        "ic_mean": float(t.mean()),
        "ic_std": float(t.std(ddof=1)) if len(t) > 1 else 0.0,
        "ic_t": float(t.mean() / (t.std(ddof=1) / np.sqrt(len(t)))) if len(t) > 1 and t.std(ddof=1) > 0 else 0.0,
        "ic_pos": int((t > 0).sum()),
        "icir_mean": float(df["test_icir"].mean()) if "test_icir" in df else float("nan"),
        "val_ic_mean": float(df["val_ic"].mean()) if "val_ic" in df else float("nan"),
    }


def eval_mode(mode: str, out: Path, panel: Dict[str, np.ndarray], top_k: int, short_ratio: float,
              cost_bps: float, hold_buffer: float, rebalance_days: int, short_k: int) -> Dict[str, float]:
    oos = np.load(out / "oos_scores.npy")
    dates = pd.to_datetime(panel["dates"])
    D = len(dates)
    sel = np.where(np.isfinite(oos).any(1))[0]
    sel = sel[sel < D - 2]
    idx = dates[sel + 2]
    rn, elig = panel["ret_next"][sel], panel["eligible"][sel]

    cfg = SFConfig()
    cfg.top_k, cfg.short_ratio, cfg.short_k = top_k, short_ratio, short_k
    cfg.cost_bps, cfg.hold_buffer, cfg.rebalance_days = cost_bps, hold_buffer, rebalance_days

    gross, turn, _ = backtest_scores(oos[sel], rn, elig, cfg)
    net = gross - turn * cfg.cost_bps / 1e4
    m = compute_metrics(pd.Series(net, index=idx), 0.0, pd.Series(turn, index=idx))
    m["AvgTurnover"] = float(turn.mean())
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="StockFormer sentiment-mode ablation table")
    ap.add_argument("--dir", action="append", default=[], metavar="MODE=PATH",
                    help="override out-dir, e.g. --dir dsa=src/strategies/output/stock_former_dsa")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--short-ratio", type=float, default=0.0, help="short book exposure (hard cap 0.30)")
    ap.add_argument("--short-k", type=int, default=10)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--hold-buffer", type=float, default=2.0)
    ap.add_argument("--rebalance-days", type=int, default=5)
    ap.add_argument("--out", default="data/stock_former/sentiment_ablation.csv")
    args = ap.parse_args()

    dirs = dict(DEFAULT_DIRS)
    for spec in args.dir:
        if "=" not in spec:
            raise SystemExit(f"--dir expects MODE=PATH, got {spec!r}")
        k, v = spec.split("=", 1)
        dirs[k.strip()] = v.strip()

    sr = min(max(0.0, float(args.short_ratio)), 0.30)
    panel = load_panel(SFConfig())  # dims are sliced per-model downstream; scores are mode-agnostic

    rows: List[Dict[str, object]] = []
    for mode, d in dirs.items():
        out = Path(d)
        if not (out / "oos_scores.npy").exists():
            print(f"[skip] {mode:5s} no oos_scores.npy in {out}")
            continue
        st = ic_stats(out)
        m = eval_mode(mode, out, panel, args.top_k, sr, args.cost_bps, args.hold_buffer,
                      args.rebalance_days, args.short_k)
        F, M = DIM.get(mode, (np.nan, np.nan))
        rows.append({
            "Mode": mode, "F": F, "M": M, **({"IC_mean": st["ic_mean"], "IC_t": st["ic_t"],
                                             "IC_pos_years": f"{st['ic_pos']}/{st['years']}",
                                             "ICIR": st["icir_mean"]} if st else {}),
            "CAGR": m["CAGR"], "Ann_Vol": m["Ann_Vol"], "Sharpe": m["Sharpe"], "Sortino": m["Sortino"],
            "MaxDD": m["MaxDD"], "Calmar": m["Calmar"], "WinRate": m["WinRate"],
            "Turnover": m["AvgTurnover"], "Total_Return": m["Total_Return"],
        })

    if not rows:
        raise SystemExit("no mode with saved OOS scores found")

    df = pd.DataFrame(rows)
    order = [k for k in DEFAULT_DIRS if k in set(df["Mode"])] + [m for m in df["Mode"] if m not in DEFAULT_DIRS]
    df["__o"] = df["Mode"].map({k: i for i, k in enumerate(order)})
    df = df.sort_values("__o").drop(columns="__o").reset_index(drop=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    title = f"Top{args.top_k} " + (f"L/S({1 - sr:.0%}/{sr:.0%})" if sr > 0 else "long-only")
    print("\n" + "=" * 100)
    print(f" StockFormer sentiment ablation — {title}, net {args.cost_bps:.0f} bps, rebalance {args.rebalance_days}d")
    print("=" * 100)
    disp = df.copy()
    for c in ["CAGR", "Ann_Vol", "MaxDD", "WinRate", "Total_Return", "Turnover"]:
        if c in disp:
            disp[c] = disp[c].map(lambda x: f"{x:.2%}")
    for c in ["Sharpe", "Sortino", "Calmar", "IC_mean", "IC_t", "ICIR"]:
        if c in disp:
            disp[c] = disp[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "-")
    print(disp.to_string(index=False))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
