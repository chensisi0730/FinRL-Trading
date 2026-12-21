#!/usr/bin/env python3
"""Train and evaluate a PPO Reinforcement Learning dynamic long/short allocator on top of StockFormer.

Usage examples:
  # 1d (daily) StockFormer + PPO RL allocator (max 30% short cap)
  /home/css/miniconda3/bin/python3 scripts/run_stockformer_rl_allocator.py \
      --stockformer-dir src/strategies/output/stock_former_full_macro_20261216

  # 1h (hourly) StockFormer + PPO RL allocator (max 30% short cap)
  /home/css/miniconda3/bin/python3 scripts/run_stockformer_rl_allocator.py \
      --stockformer-dir src/strategies/output/stock_former_1h_full_macro_20261216
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stock_former.config import SFConfig
from src.stock_former.long_short_gate import MAX_SHORT_EXPOSURE_CAP
from src.stock_former.rl_allocator import (
    RLAllocatorConfig,
    build_rebalance_episode_data,
    run_walkforward_rl_allocation,
)


def _load_sf_config_from_manifest(stockformer_dir: Path, explicit_timeframe: str | None) -> SFConfig:
    """Reconstruct SFConfig from `run_manifest.json` so panel market/macro channels match training."""
    cfg = SFConfig()
    manifest_path = stockformer_dir / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        saved_cfg = manifest.get("config", {})
        for key, value in saved_cfg.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
    if explicit_timeframe:
        cfg.timeframe = explicit_timeframe
        if explicit_timeframe == "1h" and cfg.data_dir == "data/stock_former":
            cfg.data_dir = "data/stock_former_1h"
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PPO Reinforcement Learning dynamic long/short allocator for StockFormer OOS scores"
    )
    parser.add_argument(
        "--stockformer-dir",
        required=True,
        help="Directory containing StockFormer `oos_scores.npy` and `run_manifest.json`",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for RL checkpoints, metrics, and equity chart (default: <stockformer-dir>_rl_ppo)",
    )
    parser.add_argument(
        "--timeframe",
        choices=["1d", "1h"],
        default=None,
        help="Override timeframe (auto-detected from run_manifest.json by default)",
    )
    parser.add_argument("--max-short-ratio", type=float, default=0.30, help="Hard short exposure cap (<= 0.30)")
    parser.add_argument("--top-k", type=int, default=None, help="Override long Top-K stock count")
    parser.add_argument("--short-k", type=int, default=None, help="Override short Bottom-K stock count")
    parser.add_argument("--rebalance-bars", type=int, default=None, help="Override rebalance interval in bars")
    parser.add_argument("--cost-bps", type=float, default=None, help="Transaction cost in bps (default from manifest)")
    parser.add_argument("--no-long-short-gate", action="store_true", help="Disable SEC long-short gate")

    # PPO hyperparameters & reward shaping
    parser.add_argument("--min-train-years", type=int, default=3, help="Initial training years before first OOS fold")
    parser.add_argument("--ppo-updates", type=int, default=80, help="Number of PPO outer updates per fold/seed")
    parser.add_argument("--episodes-per-update", type=int, default=4, help="Rollout episodes per PPO update")
    parser.add_argument("--ensemble-seeds", type=int, default=3, help="Number of independent PPO seeds to ensemble")
    parser.add_argument("--hidden-dim", type=int, default=128, help="MLP hidden dimension for Actor-Critic")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate for PPO")
    parser.add_argument("--drawdown-penalty", type=float, default=1.50, help="Reward penalty on incremental drawdown")
    parser.add_argument("--downside-penalty", type=float, default=4.00, help="Reward penalty on squared negative returns")
    parser.add_argument("--turnover-penalty", type=float, default=0.15, help="Reward penalty on allocation turnover")
    parser.add_argument("--vix-feature-weight", type=float, default=1.0, help="State scaling for 6 VIX channels (default: 1.0)")
    parser.add_argument("--buffett-feature-weight", type=float, default=1.0, help="State scaling for 2 Buffett Indicator channels (default: 1.0)")
    parser.add_argument("--boost-vix-buffett", action="store_true", help="Preset: VIX x2.0 & Buffett x2.5 state emphasis")
    parser.add_argument("--device", default="cuda", help="Compute device: cuda or cpu")
    args = parser.parse_args()

    sf_dir = Path(args.stockformer_dir)
    scores_path = sf_dir / "oos_scores.npy"
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing StockFormer OOS scores file: {scores_path}")

    sf_cfg = _load_sf_config_from_manifest(sf_dir, args.timeframe)
    is_hourly = str(sf_cfg.timeframe).lower() == "1h"

    if is_hourly:
        from src.stock_former.data_1h import load_panel_1h
        panel = load_panel_1h(sf_cfg, rebuild=False)
    else:
        from src.stock_former.data import load_panel
        panel = load_panel(sf_cfg, rebuild=False)

    oos_scores = np.load(scores_path)
    out_dir = args.out_dir or f"{sf_dir}_rl_ppo"

    clamped_max_short = min(max(0.0, float(args.max_short_ratio)), MAX_SHORT_EXPOSURE_CAP)
    use_ls_gate = False if args.no_long_short_gate else bool(getattr(sf_cfg, "use_long_short_gate", True))

    rl_cfg = RLAllocatorConfig(
        timeframe="1h" if is_hourly else "1d",
        top_k_long=args.top_k if args.top_k is not None else int(sf_cfg.top_k),
        short_k=args.short_k if args.short_k is not None else int(getattr(sf_cfg, "short_k", 10)),
        hold_buffer=float(sf_cfg.hold_buffer),
        rebalance_bars=args.rebalance_bars if args.rebalance_bars is not None else int(sf_cfg.rebalance_days),
        cost_bps=args.cost_bps if args.cost_bps is not None else float(sf_cfg.cost_bps),
        max_short_ratio=clamped_max_short,
        use_long_short_gate=use_ls_gate,
        min_train_years=int(args.min_train_years),
        hidden_dim=int(args.hidden_dim),
        learning_rate=float(args.lr),
        ppo_updates=int(args.ppo_updates),
        episodes_per_update=int(args.episodes_per_update),
        ensemble_seeds=int(args.ensemble_seeds),
        drawdown_penalty=float(args.drawdown_penalty),
        downside_volatility_penalty=float(args.downside_penalty),
        turnover_penalty=float(args.turnover_penalty),
        vix_feature_weight=2.0 if args.boost_vix_buffett and args.vix_feature_weight == 1.0 else float(args.vix_feature_weight),
        buffett_feature_weight=2.5 if args.boost_vix_buffett and args.buffett_feature_weight == 1.0 else float(args.buffett_feature_weight),
        device=args.device,
    )

    ls_gate_bundle = None
    if use_ls_gate:
        from src.stock_former.train import _resolve_long_short_gate_bundle
        sf_cfg.use_long_short_gate = True
        ls_gate_bundle = _resolve_long_short_gate_bundle(sf_cfg, panel)

    print(
        f"[rl-allocator] Loaded StockFormer ({rl_cfg.timeframe}) panel D={len(panel['dates'])} "
        f"N={panel['feats'].shape[1]} M={panel['market'].shape[1]} | scores={oos_scores.shape}",
        flush=True,
    )
    episode_data = build_rebalance_episode_data(
        panel=panel,
        oos_scores=oos_scores,
        config=rl_cfg,
        ls_gate_bundle=ls_gate_bundle,
    )
    run_walkforward_rl_allocation(
        episode_data=episode_data,
        config=rl_cfg,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
