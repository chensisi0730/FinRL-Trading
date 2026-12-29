#!/usr/bin/env python3
"""CLI entrypoint for the 26-year daily futures CTA swing model (Route A)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.futures_cta.config import DEFAULT_CTA_SYMBOLS, FuturesCTAConfig  # noqa: E402
from src.futures_cta.features import build_or_load_cta_daily_panel  # noqa: E402
from src.futures_cta.trainer import run_cta_backtest, run_cta_walk_forward_and_train_final  # noqa: E402


def print_cta_summary(metrics: dict) -> None:
    print("\n================ 26-YEAR FUTURES CTA SWING OOS BACKTEST (2012-2026) ================")
    print(f"  OOS Range          : {metrics['oos_start_date']} .. {metrics['oos_end_date']} ({metrics['trading_days']} trading days)")
    print(f"  OOS Global IC      : {metrics['oos_global_ic']:+.5f}")
    print(f"  Net Total / CAGR   : {metrics['net_total_return_pct']:+.2f}% / {metrics['net_cagr_pct']:+.2f}% (Vol {metrics['net_ann_vol_pct']:.2f}%)")
    print(f"  Net Sharpe / Sort. : {metrics['net_sharpe']:+.3f} / {metrics['net_sortino']:+.3f} | MaxDD: {metrics['max_drawdown_pct']:+.2f}% | Calmar: {metrics['calmar_ratio']:+.3f}")
    print(f"  Gross CAGR / Shp   : {metrics['gross_cagr_pct']:+.2f}% / {metrics['gross_sharpe']:+.3f} (cost={metrics['transaction_cost_bps']} bps/side)")
    print(f"  InvVol Bench CAGR  : {metrics['benchmark_invvol_cagr_pct']:+.2f}% | Sharpe: {metrics['benchmark_invvol_sharpe']:+.3f} | MaxDD: {metrics['benchmark_invvol_maxdd_pct']:+.2f}%")
    print(f"  WinRate / Turnover : {metrics['daily_win_rate_pct']:.2f}% / {metrics['avg_daily_turnover']:.3f}x/day | MaxShort: {metrics['max_short_exposure']:.2f}")
    print("====================================================================================\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="26-year daily cross-asset futures CTA swing model")
    parser.add_argument("command", choices=["prepare", "all", "rebacktest"])
    parser.add_argument("--symbols", default=None, help="Comma-separated futures symbols (default: all 28 independent contracts)")
    parser.add_argument("--out-dir", default="src/strategies/output/runs/20261229_futures_cta_v2_28sym")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--oos-start-year", type=int, default=2011)
    parser.add_argument("--rebalance-days", type=int, default=5)
    parser.add_argument("--tsmom-blend", type=float, default=0.45, help="Blend weight for causal TSMOM trend prior (0.0=pure NN)")
    parser.add_argument("--max-gross", type=float, default=2.0, help="Max gross notional leverage (1.0=unlevered, 2.0=futures margin)")
    parser.add_argument("--target-vol", type=float, default=0.16, help="Causal target annual volatility (0.0 disables vol targeting)")
    parser.add_argument("--signal-threshold", type=float, default=0.25)
    parser.add_argument("--exit-threshold", type=float, default=0.0)
    parser.add_argument("--short-ratio", type=float, default=0.30)
    parser.add_argument("--cost-bps", type=float, default=1.0)
    parser.add_argument("--flat-cost", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--ensemble", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--enhanced-macro", action="store_true", help="Enable 3 zero-lag market-implied macro channels")
    parser.add_argument("--with-15m", action="store_true", help="Enable 15m RTH/ETH daily rollup channels + mask")
    parser.add_argument("--with-5m", action="store_true", help="Enable 5m RTH microstructure daily rollup channels + mask")
    parser.add_argument("--with-all-multi-scale", action="store_true", help="Enable enhanced macro + 15m + 5m together")
    args = parser.parse_args()

    symbols = (
        tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
        if args.symbols
        else DEFAULT_CTA_SYMBOLS
    )
    cfg = FuturesCTAConfig(
        output_dir=args.out_dir,
        symbols=symbols,
        lookback_bars=args.lookback,
        prediction_horizon_days=args.horizon,
        oos_start_year=args.oos_start_year,
        rebalance_every_days=args.rebalance_days,
        tsmom_blend_weight=float(args.tsmom_blend),
        max_gross_leverage=float(args.max_gross),
        target_ann_vol=float(args.target_vol),
        signal_threshold=args.signal_threshold,
        exit_threshold=args.exit_threshold,
        max_short_ratio=min(max(0.0, float(args.short_ratio)), 0.30),
        transaction_cost_bps=float(args.cost_bps),
        use_tiered_cost=not bool(args.flat_cost),
        epochs=args.epochs,
        batch_size=args.batch_size,
        ensemble_seeds=args.ensemble,
        device=args.device,
        enable_enhanced_macro_features=bool(args.enhanced_macro or args.with_all_multi_scale),
        enable_intraday_15m_features=bool(args.with_15m or args.with_all_multi_scale),
        enable_intraday_5m_features=bool(args.with_5m or args.with_all_multi_scale),
    )
    panel = build_or_load_cta_daily_panel(cfg, rebuild=bool(args.rebuild))
    if args.command == "prepare":
        return
    if args.command == "all":
        report = run_cta_walk_forward_and_train_final(panel=panel, config=cfg)
        print_cta_summary(report["backtest"])
        return
    if args.command == "rebacktest":
        out_dir = Path(cfg.output_dir)
        oos_scores = np.load(out_dir / "oos_scores.npy")
        oos_valid = np.load(out_dir / "oos_valid_days.npy")
        metrics = run_cta_backtest(panel=panel, oos_scores=oos_scores, oos_valid_days=oos_valid, config=cfg)
        print_cta_summary(metrics)


if __name__ == "__main__":
    main()
