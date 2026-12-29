#!/usr/bin/env python3
"""Zero-retraining MWU online expert ensembling evaluator for StockFormer & FuturesCTA.

Directly reuses saved ``oos_scores.npy`` files from multiple trained models (or seeds),
runs strictly causal Fixed-Share MWU online weighting, and prints an apples-to-apples
comparison of:
  1. Each individual expert model
  2. Static equal-weight ensemble
  3. Strictly causal MWU online dynamic-weighted ensemble

Examples:
    # StockFormer daily (2015-2026 OOS, 30% short cap + SEC LSGate, 10bps cost)
    /home/css/miniconda3/bin/python3 scripts/run_mwu_ensemble.py stockformer \
        --experts src/strategies/output/stock_former_full_pead_20261214 \
                  src/strategies/output/stock_former_full_macro_20261216 \
                  src/strategies/output/runs/20261221_full_all_macro \
                  src/strategies/output/runs/20261221_vix_buffett_boosted \
        --short-ratio 0.30 --long-short-gate

    # FuturesCTA daily (2012-2026 15y OOS, 30% short cap, 16% target vol)
    /home/css/miniconda3/bin/python3 scripts/run_mwu_ensemble.py futures_cta \
        --experts src/strategies/output/runs/20261229_futures_cta_daily_26y \
                  src/strategies/output/runs/20261229_futures_cta_v2_28sym \
        --max-gross 2.0 --target-vol 0.16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.strategies.mwu_ensemble import MWUConfig, compute_mwu_ensemble_scores  # noqa: E402


def _series_metrics(daily_returns: pd.Series) -> Dict[str, float]:
    arr = daily_returns.dropna().to_numpy(dtype=np.float64)
    if len(arr) < 2:
        return {"total_pct": 0.0, "cagr_pct": 0.0, "vol_pct": 0.0, "sharpe": 0.0, "maxdd_pct": 0.0, "calmar": 0.0}
    eq = np.cumprod(1.0 + arr)
    tot = float(eq[-1] - 1.0)
    yrs = max(len(arr) / 252.0, 1e-6)
    cagr = float(eq[-1] ** (1.0 / yrs) - 1.0) if eq[-1] > 0 else -1.0
    sd = float(np.std(arr, ddof=1))
    vol = sd * np.sqrt(252.0)
    sh = float((np.mean(arr) / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    pk = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / np.maximum(pk, 1e-12) - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
    return {
        "total_pct": round(tot * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sh, 3),
        "maxdd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 3),
    }


def run_stockformer_mwu(args: argparse.Namespace) -> None:
    from src.stock_former import data as sf_data
    from src.stock_former.config import SFConfig
    from src.stock_former.train import _resolve_long_short_gate_bundle, _trend_gate, backtest_scores

    expert_dirs = [Path(p) for p in args.experts]
    expert_names = [p.name for p in expert_dirs]
    raw_scores = [np.load(p / "oos_scores.npy") for p in expert_dirs]

    cfg = SFConfig(
        top_k=int(args.top_k),
        cost_bps=float(args.cost_bps),
        short_ratio=min(max(0.0, float(args.short_ratio)), 0.30),
        use_long_short_gate=bool(args.long_short_gate),
        trend_gate=bool(args.trend_gate),
        use_sec_event_factors=bool(args.long_short_gate),
    )
    panel = sf_data.load_panel(cfg, rebuild=False)
    dates = pd.to_datetime(panel["dates"])
    num_days = len(dates)

    # Intersect OOS rows where ALL experts have finite scores
    common_mask = np.ones(num_days, dtype=bool)
    for mat in raw_scores:
        common_mask &= np.isfinite(mat).any(axis=1)
    sel = np.where(common_mask)[0]
    sel = sel[sel < num_days - 2]
    if len(sel) < 20:
        raise RuntimeError(f"Too few common OOS days ({len(sel)}) across experts: {expert_names}")

    elig_sel = panel["eligible"][sel]
    ret_next_sel = panel["ret_next"][sel]
    idx_dates = dates[sel + 2]
    gate_sel = _trend_gate(panel["spy"], cfg)[sel] if cfg.trend_gate else None
    ls_gate_full = _resolve_long_short_gate_bundle(cfg, panel)
    ls_gate_sel = ls_gate_full.slice_rows(sel) if ls_gate_full is not None else None

    # Strict settlement lag = 2 for StockFormer (signal at close[t], realized at close[t+2])
    mwu_cfg = MWUConfig(
        learning_rate=float(args.eta),
        share_alpha=float(args.share_alpha),
        min_expert_weight=float(args.min_weight),
        signal_lag_days=2,
        feedback_metric=args.feedback,
        short_feedback_weight=min(max(0.0, float(args.short_ratio)), 0.30),
    )
    result = compute_mwu_ensemble_scores(
        expert_scores_list=[mat[sel] for mat in raw_scores],
        expert_names=expert_names,
        next_returns=ret_next_sel,
        valid_mask=elig_sel,
        config=mwu_cfg,
    )

    def _eval_one(scores_mat: np.ndarray) -> Tuple[Dict[str, float], float]:
        gross, turn, _ = backtest_scores(scores_mat, ret_next_sel, elig_sel, cfg, gate_sel, ls_gate_bundle=ls_gate_sel)
        net = gross - turn * cfg.cost_bps / 1e4
        return _series_metrics(pd.Series(net, index=idx_dates)), round(float(turn.mean()), 4)

    rows_summary = []
    print(f"\n=== StockFormer MWU Online Ensemble ({dates[sel[0]].date()} .. {dates[sel[-1]].date()}, {len(sel)} days) ===")
    print(f"Settings: TopK={cfg.top_k} short_ratio={cfg.short_ratio:.2f} ls_gate={cfg.use_long_short_gate} cost={cfg.cost_bps}bps | MWU(eta={mwu_cfg.learning_rate}, alpha={mwu_cfg.share_alpha}, lag=2, metric={mwu_cfg.feedback_metric})")
    print(f"{'Model / Ensemble':<36} | {'Total%':>8} | {'CAGR%':>7} | {'Vol%':>6} | {'Sharpe':>6} | {'MaxDD%':>7} | {'Calmar':>6} | {'Turn':>6}")
    print("-" * 104)

    for name, mat in zip(expert_names, raw_scores):
        m, trn = _eval_one(mat[sel])
        rows_summary.append({"name": name, **m, "avg_turnover": trn})
        print(f"{name:<36} | {m['total_pct']:+7.2f}% | {m['cagr_pct']:+6.2f}% | {m['vol_pct']:5.2f}% | {m['sharpe']:+6.3f} | {m['maxdd_pct']:+6.2f}% | {m['calmar']:+6.3f} | {trn:6.4f}")

    for label, sc_mat in [
        ("Static Equal-Weight Ensemble", result.equal_weight_scores),
        ("MWU Online Dynamic Ensemble", result.mwu_scores),
    ]:
        m, trn = _eval_one(sc_mat)
        rows_summary.append({"name": label, **m, "avg_turnover": trn})
        print(f"{label:<36} | {m['total_pct']:+7.2f}% | {m['cagr_pct']:+6.2f}% | {m['vol_pct']:5.2f}% | {m['sharpe']:+6.3f} | {m['maxdd_pct']:+6.2f}% | {m['calmar']:+6.3f} | {trn:6.4f}")

    print("\nMWU Average Expert Weights:", result.average_weights)
    print("MWU Latest Expert Weights :", result.latest_weights)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        full_mwu = np.full((num_days, panel["eligible"].shape[1]), np.nan, dtype=np.float32)
        full_mwu[sel] = result.mwu_scores
        np.save(out_dir / "oos_scores.npy", full_mwu)
        np.save(out_dir / "mwu_weight_history.npy", result.weight_history)
        payload = {
            "mode": "stockformer",
            "experts": [str(p) for p in expert_dirs],
            "mwu_config": mwu_cfg.__dict__,
            "average_weights": result.average_weights,
            "latest_weights": result.latest_weights,
            "comparison": rows_summary,
        }
        (out_dir / "mwu_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[mwu] saved fused scores & summary -> {out_dir}")


def run_futures_cta_mwu(args: argparse.Namespace) -> None:
    from src.futures_cta.config import FuturesCTAConfig
    from src.futures_cta.trainer import run_cta_backtest

    expert_dirs = [Path(p) for p in args.experts]
    expert_names = [p.name for p in expert_dirs]

    # Load each expert's summary to get its symbol list and date alignment
    expert_meta = [json.loads((p / "backtest_summary.json").read_text(encoding="utf-8")) for p in expert_dirs]
    raw_scores_list = [np.load(p / "oos_scores.npy") for p in expert_dirs]
    raw_valid_list = [np.load(p / "oos_valid_days.npy") for p in expert_dirs]

    # Use first expert's cached panel as canonical universe (typically the 24-symbol 26y panel)
    first_cfg = expert_meta[0]["config"]
    canonical_syms = list(first_cfg["symbols"])
    p_cache = Path(first_cfg["cache_dir"]) / f"panel_daily_{len(canonical_syms)}sym_h{first_cfg['prediction_horizon_days']}.npz"
    if not p_cache.exists():
        p_cache = Path(first_cfg["cache_dir"]) / f"panel_daily_v2_{len(canonical_syms)}sym_h{first_cfg['prediction_horizon_days']}.npz"
    p_arch = np.load(p_cache, allow_pickle=False)
    panel = {k: p_arch[k] for k in p_arch.files}
    canon_dates = [str(d) for d in panel["dates"]]
    canon_date_to_idx = {d: i for i, d in enumerate(canon_dates)}

    # Align all experts onto canonical (dates, symbols) grid
    num_days = len(canon_dates)
    num_assets = len(canonical_syms)
    aligned_scores: List[np.ndarray] = []
    common_valid_days = np.ones(num_days, dtype=bool)

    for idx, (meta, sc_mat, v_days) in enumerate(zip(expert_meta, raw_scores_list, raw_valid_list)):
        e_cfg = meta["config"]
        e_syms = list(e_cfg["symbols"])
        e_cache_v1 = Path(e_cfg["cache_dir"]) / f"panel_daily_{len(e_syms)}sym_h{e_cfg['prediction_horizon_days']}.npz"
        e_cache_v2 = Path(e_cfg["cache_dir"]) / f"panel_daily_v2_{len(e_syms)}sym_h{e_cfg['prediction_horizon_days']}.npz"
        e_arch = np.load(e_cache_v2 if e_cache_v2.exists() else e_cache_v1, allow_pickle=False)
        e_dates = [str(d) for d in e_arch["dates"]]
        e_sym_to_col = {s: j for j, s in enumerate(e_syms)}

        grid = np.full((num_days, num_assets), np.nan, dtype=np.float32)
        day_mask = np.zeros(num_days, dtype=bool)
        for src_d, d_str in enumerate(e_dates):
            if not v_days[src_d] or d_str not in canon_date_to_idx:
                continue
            dst_d = canon_date_to_idx[d_str]
            day_mask[dst_d] = True
            for dst_c, sym in enumerate(canonical_syms):
                if sym in e_sym_to_col:
                    grid[dst_d, dst_c] = sc_mat[src_d, e_sym_to_col[sym]]
        aligned_scores.append(grid)
        common_valid_days &= day_mask

    sel = np.where(common_valid_days)[0]
    if len(sel) < 50:
        raise RuntimeError(f"Too few common OOS days ({len(sel)}) across FuturesCTA experts.")

    mwu_cfg = MWUConfig(
        learning_rate=float(args.eta),
        share_alpha=float(args.share_alpha),
        min_expert_weight=float(args.min_weight),
        signal_lag_days=1,
        feedback_metric=args.feedback,
        short_feedback_weight=min(max(0.0, float(args.short_ratio)), 0.30),
    )
    result = compute_mwu_ensemble_scores(
        expert_scores_list=[g[sel] for g in aligned_scores],
        expert_names=expert_names,
        next_returns=panel["next_day_ret"][sel],
        valid_mask=panel["valid_price"][sel] & panel["next_day_valid"][sel],
        config=mwu_cfg,
    )

    bt_cfg = FuturesCTAConfig(
        symbols=tuple(canonical_syms),
        tsmom_blend_weight=0.0,
        rebalance_every_days=int(args.rebalance_days),
        signal_threshold=float(args.signal_threshold),
        exit_threshold=float(args.exit_threshold),
        top_long_count=8,
        top_short_count=4,
        max_gross_leverage=float(args.max_gross),
        target_ann_vol=float(args.target_vol),
        max_short_ratio=min(max(0.0, float(args.short_ratio)), 0.30),
        use_tiered_cost=True,
    )

    def _eval_cta(scores_sel: np.ndarray) -> Dict[str, object]:
        full_sc = np.zeros((num_days, num_assets), dtype=np.float32)
        full_sc[sel] = np.nan_to_num(scores_sel, nan=0.0)
        return run_cta_backtest(panel=panel, oos_scores=full_sc, oos_valid_days=common_valid_days, config=bt_cfg)

    print(f"\n=== FuturesCTA MWU Online Ensemble ({canon_dates[sel[0]]} .. {canon_dates[sel[-1]]}, {len(sel)} days) ===")
    print(f"Settings: max_gross={bt_cfg.max_gross_leverage:.1f}x target_vol={bt_cfg.target_ann_vol:.2f} reb={bt_cfg.rebalance_every_days}d thr={bt_cfg.signal_threshold:.2f} | MWU(eta={mwu_cfg.learning_rate}, alpha={mwu_cfg.share_alpha}, lag=1)")
    print(f"{'Model / Ensemble':<36} | {'Total%':>8} | {'CAGR%':>7} | {'Vol%':>6} | {'Sharpe':>6} | {'Sortino':>7} | {'MaxDD%':>7} | {'Turn':>6}")
    print("-" * 106)

    rows_summary = []
    for name, g in zip(expert_names, aligned_scores):
        m = _eval_cta(g[sel])
        rows_summary.append({"name": name, "net_total_return_pct": m["net_total_return_pct"], "net_cagr_pct": m["net_cagr_pct"], "net_sharpe": m["net_sharpe"], "max_drawdown_pct": m["max_drawdown_pct"]})
        print(f"{name:<36} | {m['net_total_return_pct']:+7.2f}% | {m['net_cagr_pct']:+6.2f}% | {m['net_ann_vol_pct']:5.2f}% | {m['net_sharpe']:+6.3f} | {m['net_sortino']:+7.3f} | {m['max_drawdown_pct']:+6.2f}% | {m['avg_daily_turnover']:6.3f}")

    for label, sc_mat in [
        ("Static Equal-Weight Ensemble", result.equal_weight_scores),
        ("MWU Online Dynamic Ensemble", result.mwu_scores),
    ]:
        m = _eval_cta(sc_mat)
        rows_summary.append({"name": label, "net_total_return_pct": m["net_total_return_pct"], "net_cagr_pct": m["net_cagr_pct"], "net_sharpe": m["net_sharpe"], "max_drawdown_pct": m["max_drawdown_pct"]})
        print(f"{label:<36} | {m['net_total_return_pct']:+7.2f}% | {m['net_cagr_pct']:+6.2f}% | {m['net_ann_vol_pct']:5.2f}% | {m['net_sharpe']:+6.3f} | {m['net_sortino']:+7.3f} | {m['max_drawdown_pct']:+6.2f}% | {m['avg_daily_turnover']:6.3f}")

    print("\nMWU Average Expert Weights:", result.average_weights)
    print("MWU Latest Expert Weights :", result.latest_weights)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        full_mwu = np.zeros((num_days, num_assets), dtype=np.float32)
        full_mwu[sel] = np.nan_to_num(result.mwu_scores, nan=0.0)
        np.save(out_dir / "oos_scores.npy", full_mwu)
        np.save(out_dir / "oos_valid_days.npy", common_valid_days)
        np.save(out_dir / "mwu_weight_history.npy", result.weight_history)
        payload = {
            "mode": "futures_cta",
            "experts": [str(p) for p in expert_dirs],
            "mwu_config": mwu_cfg.__dict__,
            "average_weights": result.average_weights,
            "latest_weights": result.latest_weights,
            "comparison": rows_summary,
        }
        (out_dir / "mwu_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[mwu] saved fused scores & summary -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal MWU online expert ensembling for StockFormer & FuturesCTA")
    parser.add_argument("mode", choices=["stockformer", "futures_cta"])
    parser.add_argument("--experts", nargs="+", required=True, help="Two or more run directories containing oos_scores.npy")
    parser.add_argument("--out-dir", default=None, help="Optional directory to persist fused oos_scores.npy & mwu_summary.json")
    parser.add_argument("--eta", type=float, default=2.0, help="MWU learning rate (default: 2.0)")
    parser.add_argument("--share-alpha", type=float, default=0.02, help="Fixed-share uniform shrinkage per step (default: 0.02)")
    parser.add_argument("--min-weight", type=float, default=0.05, help="Hard minimum weight per expert (default: 0.05)")
    parser.add_argument("--feedback", choices=["long_short_return", "rank_ic"], default="long_short_return")
    # StockFormer portfolio args
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--short-ratio", type=float, default=0.30)
    parser.add_argument("--long-short-gate", action="store_true")
    parser.add_argument("--trend-gate", action="store_true")
    # FuturesCTA portfolio args
    parser.add_argument("--rebalance-days", type=int, default=3)
    parser.add_argument("--signal-threshold", type=float, default=0.35)
    parser.add_argument("--exit-threshold", type=float, default=0.05)
    parser.add_argument("--max-gross", type=float, default=2.0)
    parser.add_argument("--target-vol", type=float, default=0.16)
    args = parser.parse_args()

    if args.mode == "stockformer":
        run_stockformer_mwu(args)
    else:
        run_futures_cta_mwu(args)


if __name__ == "__main__":
    main()
