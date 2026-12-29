#!/usr/bin/env python3
"""CLI entrypoint for the strictly zero-overnight intraday short-horizon futures model.

Examples:
    # Build 5m intraday panel + 5-fold purged walk-forward + OOS backtest + final model
    /home/css/miniconda3/bin/python3 scripts/run_futures_intraday.py all

    # Fast re-backtest with different signal threshold / rebalance interval / cost (reuses saved OOS scores)
    /home/css/miniconda3/bin/python3 scripts/run_futures_intraday.py rebacktest \
        --signal-threshold 0.35 --rebalance-bars 6 --cost-bps 1.5

    # Generate latest intraday signal from saved final_model.pt
    /home/css/miniconda3/bin/python3 scripts/run_futures_intraday.py signal
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.futures_intraday.backtest import run_intraday_backtest  # noqa: E402
from src.futures_intraday.config import DEFAULT_INTRADAY_SYMBOLS, FuturesIntradayConfig  # noqa: E402
from src.futures_intraday.features import build_or_load_intraday_panel  # noqa: E402
from src.futures_intraday.trainer import generate_latest_signal, run_walk_forward_and_train_final  # noqa: E402


def build_config_from_args(args: argparse.Namespace) -> FuturesIntradayConfig:
    timeframe = str(args.timeframe).lower()
    csv_map = {
        "5m": "data/futures_5m/futures_combined_5m.csv",
        "5m_eth": "data/futures_5m_eth/futures_combined_5m.csv",
        "15m": "data/futures_15m/futures_combined_15m.csv",
        "15m_eth": "data/futures_15m_eth/futures_combined_15m.csv",
    }
    default_csv = csv_map[timeframe]
    default_out = f"src/strategies/output/futures_intraday_{timeframe}"
    symbols = (
        tuple(sym.strip().upper() for sym in args.symbols.split(",") if sym.strip())
        if args.symbols
        else DEFAULT_INTRADAY_SYMBOLS
    )
    cfg = FuturesIntradayConfig(
        timeframe=timeframe,
        combined_csv_path=args.csv or default_csv,
        output_dir=args.out_dir or default_out,
        symbols=symbols,
        allow_overnight=bool(args.allow_overnight),
        lookback_bars=args.lookback,
        target_mode="horizon" if args.allow_overnight else args.target_mode,
        prediction_horizon_bars=args.horizon,
        rebalance_every_bars=args.rebalance_bars,
        flatten_bars_before_close=args.flatten_bars,
        signal_threshold=args.signal_threshold,
        exit_threshold=args.exit_threshold,
        max_short_ratio=min(max(0.0, float(args.short_ratio)), 0.30),
        transaction_cost_bps=float(args.cost_bps),
        use_tiered_cost=not bool(args.flat_cost),
        purge_gap_bars=int(args.purge_gap),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        ensemble_seeds=int(args.ensemble),
        walk_forward_folds=int(args.folds),
        device=args.device,
    )
    return cfg


def print_backtest_summary(metrics: dict) -> None:
    print("\n================ INTRADAY FUTURES OOS BACKTEST (ZERO OVERNIGHT) ================")
    print(f"  OOS Range          : {metrics.get('oos_start_date')} .. {metrics.get('oos_end_date')} ({metrics.get('trading_days')} trading days)")
    print(f"  Overnight Holdings : {metrics.get('overnight_position_violations')} (strictly flat at close)")
    print(f"  OOS Global IC      : {metrics.get('oos_global_ic'):+.5f} | High-Conf Dir Acc: {metrics.get('high_conf_directional_accuracy', 0.0) * 100:.2f}%")
    print(f"  Net Total Return   : {metrics.get('net_total_return_pct'):+.2f}% | Net CAGR: {metrics.get('net_cagr_pct'):+.2f}%")
    print(f"  Net Sharpe / Sort. : {metrics.get('net_sharpe'):+.3f} / {metrics.get('net_sortino'):+.3f} | MaxDD: {metrics.get('max_drawdown_pct'):+.2f}%")
    print(f"  Gross Return/Sharpe: {metrics.get('gross_total_return_pct'):+.2f}% / {metrics.get('gross_sharpe'):+.3f} (cost={metrics.get('transaction_cost_bps')} bps/side)")
    print(f"  Daily Win Rate     : {metrics.get('daily_win_rate_pct'):.2f}% | Avg Daily Turnover: {metrics.get('avg_daily_turnover'):.2f}x")
    print(f"  Avg Gross / MaxSht : {metrics.get('avg_gross_exposure'):.2f} / {metrics.get('max_short_exposure'):.2f} (cap 0.30)")
    print("================================================================================\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Intraday short-horizon volume-price futures model (zero overnight)")
    parser.add_argument("command", choices=["prepare", "all", "rebacktest", "signal"])
    parser.add_argument("--timeframe", choices=["5m", "5m_eth", "15m", "15m_eth"], default="15m")
    parser.add_argument("--allow-overnight", action="store_true", help="Allow continuous overnight swing holding (disables EOD flatten)")
    parser.add_argument("--csv", default=None, help="Override combined intraday futures CSV path")
    parser.add_argument("--symbols", default=None, help="Comma-separated futures symbols (default: 20 liquid cross-asset contracts)")
    parser.add_argument("--out-dir", default=None, help="Output directory for checkpoints & reports")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild intraday panel .npz cache")
    parser.add_argument("--lookback", type=int, default=32, help="Lookback bars (default: 32 = 8h on 15m)")
    parser.add_argument("--target-mode", choices=["to_close", "horizon"], default="to_close", help="Same-session target: to_close (EOD flatten) or fixed horizon")
    parser.add_argument("--horizon", type=int, default=8, help="Forward return horizon in bars when --target-mode horizon")
    parser.add_argument("--rebalance-bars", type=int, default=4, help="Intraday rebalance interval in bars (default: 4 = 1h on 15m)")
    parser.add_argument("--flatten-bars", type=int, default=1, help="Force flat N bars before session close (default: 1 = 15m on 15m)")
    parser.add_argument("--signal-threshold", type=float, default=0.45, help="Entry |score| threshold to open position (default: 0.45)")
    parser.add_argument("--exit-threshold", type=float, default=0.05, help="Hold-buffer exit threshold (keeps position until score crosses)")
    parser.add_argument("--short-ratio", type=float, default=0.30, help="Max short exposure ratio (hard-capped at 0.30)")
    parser.add_argument("--cost-bps", type=float, default=1.0, help="Flat one-way transaction cost in bps when --flat-cost is set")
    parser.add_argument("--flat-cost", action="store_true", help="Use uniform --cost-bps instead of realistic per-symbol tiered IBKR costs")
    parser.add_argument("--purge-gap", type=int, default=30, help="Purged gap bars between train/val/test (~1 full session)")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = build_config_from_args(args)
    panel = build_or_load_intraday_panel(cfg, rebuild=bool(args.rebuild))

    if args.command == "prepare":
        return

    if args.command == "all":
        report = run_walk_forward_and_train_final(panel=panel, config=cfg)
        print_backtest_summary(report["backtest"])
        return

    if args.command == "rebacktest":
        out_dir = Path(cfg.output_dir)
        oos_scores = np.load(out_dir / "oos_scores.npy")
        oos_valid_bars = np.load(out_dir / "oos_valid_bars.npy")
        metrics = run_intraday_backtest(panel=panel, oos_scores=oos_scores, oos_valid_bars=oos_valid_bars, config=cfg)
        print_backtest_summary(metrics)
        return

    if args.command == "signal":
        ckpt_path = Path(cfg.output_dir) / "final_model.pt"
        sig = generate_latest_signal(panel=panel, config=cfg, checkpoint_path=ckpt_path)
        print(json.dumps(sig, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
