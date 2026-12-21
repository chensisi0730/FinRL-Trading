#!/usr/bin/env python3
"""1-Hour (1h) StockFormer training, walk-forward OOS backtest, FSDP 1B~10B+ scaling & IBKR execution.

Works with partial or full 20-year hourly data under ``data/top500_20y_1h/tickers/*_1h.csv``
(or ``top500_combined_1h_20y.csv``). Once your 20-year 1h download finishes on another machine,
simply copy/rsync ``data/top500_20y_1h/`` and run ``prepare`` + ``all`` (or ``torchrun`` for FSDP).

Examples:
  # 1) Build 1-hour panel_1h.npz from data/top500_20y_1h/tickers/:
  /home/css/miniconda3/bin/python3 scripts/run_stockformer_1h.py prepare

  # 2) Train & walk-forward OOS backtest on auto-detected GPU (5090 / PRO5000 / 4xH100):
  /home/css/miniconda3/bin/python3 scripts/run_stockformer_1h.py all --hw auto --sentiment dsa

  # 3) Train 1.21B or 10.07B (>10B) model across 4x H100 80GB via PyTorch FSDP FULL_SHARD:
  torchrun --nproc_per_node=4 scripts/run_stockformer_1h.py train --hw h100x4_1b --sentiment dsa
  torchrun --nproc_per_node=4 scripts/run_stockformer_1h.py train --hw h100x4_10b --sentiment dsa

  # 4) Generate latest 1h long-short signal (70% long + 30% short cap) & dry-run IBKR orders:
  /home/css/miniconda3/bin/python3 scripts/run_stockformer_1h.py signal --short-ratio 0.30 --short-k 6
  /home/css/miniconda3/bin/python3 scripts/run_stockformer_1h.py execute --pretrade-veto --allow-short --short-ratio 0.30 --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.stock_former import SFConfig  # noqa: E402
from src.stock_former import data_1h  # noqa: E402
from src.stock_former.distributed import cleanup_distributed, is_torchrun, train_fsdp_final  # noqa: E402
from src.stock_former.outdir import apply_date_tag, resolve_out_dir  # noqa: E402

# 训练类命令：输出目录按日期命名，避免多次实验互相覆盖
TRAIN_COMMANDS = {"walkforward", "train", "all"}
# 推理 / 执行类命令：未显式给日期时自动定位最近一次训练目录
INFER_COMMANDS = {"signal", "rebacktest", "execute"}


def configure_cuda() -> None:
    # 用可扩展段降低 FSDP all-gather 带来的显存碎片，缓解多卡共存时的 OOM（显存溢出）
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def build_1h_cfg(args) -> SFConfig:
    hw_sel = args.hw
    use_sent = False
    sent_mode = "dsa"
    use_dsa_screening = False
    use_sec_events = False
    use_earnings_surprise = False
    use_us_macro = False
    use_futures_macro = False
    use_event_loss = False
    event_loss_strength = 1.0
    use_ls_gate = False
    cond_mode = "none"
    try:
        from src.config.settings import get_config

        sf_env = getattr(get_config(), "stock_former", None)
        if sf_env is not None:
            if hw_sel is None:
                hw_sel = sf_env.hw_profile
            use_sent = bool(sf_env.use_sentiment_factors)
            sent_mode = str(sf_env.sentiment_mode)
            use_dsa_screening = bool(getattr(sf_env, "use_dsa_screening_factors", False))
            use_sec_events = bool(getattr(sf_env, "use_sec_event_factors", False))
            use_earnings_surprise = bool(getattr(sf_env, "use_earnings_surprise_factors", False))
            use_us_macro = bool(getattr(sf_env, "use_us_macro_factors", False))
            use_futures_macro = bool(getattr(sf_env, "use_futures_macro_factors", False))
            use_event_loss = bool(getattr(sf_env, "use_event_weighted_loss", False))
            event_loss_strength = float(getattr(sf_env, "event_loss_strength", 1.0))
            use_ls_gate = bool(getattr(sf_env, "use_long_short_gate", False))
            cond_mode = str(getattr(sf_env, "conditioning_mode", "none"))
    except Exception:  # noqa: BLE001
        pass

    cfg = SFConfig.from_hw(profile=hw_sel or "auto", timeframe="1h")
    cfg.use_sentiment_factors = use_sent
    cfg.sentiment_mode = sent_mode
    cfg.use_dsa_screening_factors = use_dsa_screening
    cfg.use_sec_event_factors = use_sec_events
    cfg.use_earnings_surprise_factors = use_earnings_surprise
    cfg.use_us_macro_factors = use_us_macro
    cfg.use_futures_macro_factors = use_futures_macro
    cfg.use_event_weighted_loss = use_event_loss
    cfg.event_loss_strength = event_loss_strength
    cfg.use_long_short_gate = use_ls_gate
    cfg.conditioning_mode = cond_mode

    if args.raw_1h_dir:
        cfg.raw_1h_dir = args.raw_1h_dir
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.start:
        cfg.start = args.start
    if args.batch_dates:
        cfg.batch_dates = args.batch_dates
    if args.grad_accum:
        cfg.grad_accum = args.grad_accum
    if args.epochs:
        cfg.epochs = args.epochs
    if args.patience is not None:
        cfg.patience = args.patience
    if args.resume:
        cfg.resume = True
    if args.d_model:
        cfg.d_model = args.d_model
    if args.t_layers:
        cfg.t_layers = args.t_layers
    if args.x_layers is not None:
        cfg.x_layers = args.x_layers
    if args.heads:
        cfg.heads = args.heads
    if args.conditioning is not None:
        cfg.conditioning_mode = str(args.conditioning)
    if args.condition_tokens is not None:
        cfg.condition_tokens = max(1, int(args.condition_tokens))
    if args.lookback:
        cfg.lookback = args.lookback
    if args.patch:
        cfg.patch = args.patch
    if args.horizon:
        cfg.horizon = args.horizon
    if args.aux_horizon:
        cfg.aux_horizon = args.aux_horizon
    if args.lr:
        cfg.lr = args.lr
    if args.ensemble:
        cfg.ensemble = args.ensemble
    if args.top_k:
        cfg.top_k = args.top_k
    if args.hold_buffer is not None:
        cfg.hold_buffer = args.hold_buffer
    if args.rebalance_bars:
        cfg.rebalance_days = args.rebalance_bars
    if args.cost_bps is not None:
        cfg.cost_bps = args.cost_bps
    if args.no_membership:
        cfg.use_membership = False
    if args.trend_gate:
        cfg.trend_gate = True
    if args.with_sentiment:
        cfg.use_sentiment_factors = True
    if args.no_sentiment:
        cfg.use_sentiment_factors = False
        cfg.sentiment_mode = "off"
    if args.sentiment is not None:
        cfg.sentiment_mode = args.sentiment
        cfg.use_sentiment_factors = args.sentiment != "off"
    if args.with_dsa_screening:
        cfg.use_dsa_screening_factors = True
    if args.no_dsa_screening:
        cfg.use_dsa_screening_factors = False
    if args.with_sec_events:
        cfg.use_sec_event_factors = True
    if args.no_sec_events:
        cfg.use_sec_event_factors = False
    if args.with_earnings_surprise:
        cfg.use_earnings_surprise_factors = True
    if args.no_earnings_surprise:
        cfg.use_earnings_surprise_factors = False
    if args.with_us_macro:
        cfg.use_us_macro_factors = True
    if args.no_us_macro:
        cfg.use_us_macro_factors = False
    if args.with_futures_macro:
        cfg.use_futures_macro_factors = True
    if args.no_futures_macro:
        cfg.use_futures_macro_factors = False
    if args.event_weighted_loss:
        cfg.use_event_weighted_loss = True
    if args.no_event_weighted_loss:
        cfg.use_event_weighted_loss = False
    if args.event_loss_strength is not None:
        cfg.event_loss_strength = max(0.0, float(args.event_loss_strength))
    if args.event_loss_max_weight is not None:
        cfg.event_loss_max_weight = max(1.0, float(args.event_loss_max_weight))
    if args.event_loss_bottom_ratio is not None:
        cfg.event_loss_bottom_tail_ratio = min(max(0.0, float(args.event_loss_bottom_ratio)), 0.50)
    if args.boost_vix_buffett:
        cfg.use_us_macro_factors = True
        cfg.vix_feature_weight = 2.0
        cfg.buffett_feature_weight = 2.5
        cfg.use_macro_regime_loss_weights = True
        cfg.vix_loss_weight = 1.0
        cfg.buffett_loss_weight = 1.0
    if args.vix_feature_weight is not None:
        cfg.vix_feature_weight = max(0.0, float(args.vix_feature_weight))
    if args.buffett_feature_weight is not None:
        cfg.buffett_feature_weight = max(0.0, float(args.buffett_feature_weight))
    if args.vix_loss_weight is not None:
        cfg.vix_loss_weight = max(0.0, float(args.vix_loss_weight))
        if cfg.vix_loss_weight > 0.0:
            cfg.use_macro_regime_loss_weights = True
    if args.buffett_loss_weight is not None:
        cfg.buffett_loss_weight = max(0.0, float(args.buffett_loss_weight))
        if cfg.buffett_loss_weight > 0.0:
            cfg.use_macro_regime_loss_weights = True
    if args.macro_loss_max_weight is not None:
        cfg.macro_loss_max_weight = max(1.0, float(args.macro_loss_max_weight))
    if args.short_ratio is not None:
        cfg.short_ratio = min(max(0.0, args.short_ratio), 0.30)
    if args.short_k:
        cfg.short_k = args.short_k
    if args.long_short_gate:
        cfg.use_long_short_gate = True
    if args.no_long_short_gate:
        cfg.use_long_short_gate = False
    if args.long_veto_threshold is not None:
        cfg.long_veto_severe_threshold = max(0.01, float(args.long_veto_threshold))
    if args.short_boost_severe is not None:
        cfg.short_boost_severe_negative = max(0.0, float(args.short_boost_severe))
    if args.short_boost_governance is not None:
        cfg.short_boost_governance = max(0.0, float(args.short_boost_governance))
    if args.short_resonance_max_z is not None:
        cfg.short_resonance_max_zscore = float(args.short_resonance_max_z)
    if args.short_block_catalyst is not None:
        cfg.short_block_catalyst_threshold = max(0.01, float(args.short_block_catalyst))
    if args.years:
        cfg.test_years = [int(y) for y in args.years.split(",")]

    cfg.device = args.device
    if args.compile:
        cfg.compile = True
    if args.no_compile:
        cfg.compile = False
    if args.multi_gpu:
        cfg.multi_gpu = True
    if args.no_multi_gpu:
        cfg.multi_gpu = False
    if args.fsdp:
        cfg.use_fsdp = True
    if args.checkpointing:
        cfg.activation_checkpointing = True
    if args.quick:
        cfg.epochs = min(cfg.epochs, 2)
        cfg.ensemble = 1
        cfg.test_years = [2025, 2026]
        cfg.patience = 2
        cfg.warmup_steps = 10
    cfg.deterministic = bool(args.deterministic)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="1-Hour (1h) StockFormer GPU / FSDP training & execution")
    ap.add_argument("command", choices=["prepare", "walkforward", "train", "signal", "rebacktest", "execute", "all"])
    ap.add_argument("--rebuild", action="store_true", help="force rebuild panel_1h.npz")
    ap.add_argument("--raw-1h-dir", help="1h source directory (default: data/top500_20y_1h)")
    ap.add_argument("--data-dir", help="override 1h panel cache dir (default: data/stock_former_1h)")
    ap.add_argument("--out-dir", help="override model output dir (default: src/strategies/output/stock_former_1h)")
    ap.add_argument(
        "--date-tag",
        nargs="?",
        const="",
        default=None,
        help="给 --out-dir 追加日期后缀（不带值=当天 YYYYMMDD，可传自定义标签）；"
        "signal/rebacktest/execute 会自动定位最新日期目录",
    )
    ap.add_argument("--start", help="earliest bar date YYYY-MM-DD (default: 2007-01-01)")
    ap.add_argument(
        "--hw",
        choices=["auto", "5090", "pro5000", "h100x4", "h100x4_1b", "h100x4_10b"],
        help="hardware & model scale switch",
    )
    ap.add_argument("--sentiment", choices=["off", "dsa"], help="1h sentiment ablation switch: off (20+8) | dsa (24+11)")
    ap.add_argument("--with-sentiment", action="store_true")
    ap.add_argument("--no-sentiment", action="store_true")
    ap.add_argument(
        "--with-dsa-screening",
        action="store_true",
        help="append 18 ZhuLinsen/daily_stock_analysis screening & quant strategy factors",
    )
    ap.add_argument(
        "--no-dsa-screening",
        action="store_true",
        help="disable DSA screening strategy factors",
    )
    ap.add_argument(
        "--with-sec-events",
        action="store_true",
        help="append 8 dedicated SEC EDGAR 8-K/6-K event-conditioning channels",
    )
    ap.add_argument(
        "--no-sec-events",
        action="store_true",
        help="disable dedicated SEC EDGAR event channels",
    )
    ap.add_argument(
        "--with-earnings-surprise",
        action="store_true",
        help="append 8 structured Earnings Surprise (SUE / EPS surprise / YoY accel) channels",
    )
    ap.add_argument(
        "--no-earnings-surprise",
        action="store_true",
        help="disable structured Earnings Surprise channels",
    )
    ap.add_argument(
        "--with-us-macro",
        action="store_true",
        help="append 13 causal US macro & VIX market-context channels (1h VIX + Shiller CAPE/PE/DivYield + Buffett + GDP)",
    )
    ap.add_argument(
        "--no-us-macro",
        action="store_true",
        help="disable US macro & VIX market-context channels",
    )
    ap.add_argument(
        "--with-futures-macro",
        action="store_true",
        help="append 16 causal cross-asset futures market-context channels (strictly lagged previous-day close for 1h bars)",
    )
    ap.add_argument(
        "--no-futures-macro",
        action="store_true",
        help="disable cross-asset futures market-context channels",
    )
    ap.add_argument(
        "--event-weighted-loss",
        action="store_true",
        help="enable SEC event-weighted IC + bidirectional ListNet training loss",
    )
    ap.add_argument(
        "--no-event-weighted-loss",
        action="store_true",
        help="disable event-weighted training loss (uniform baseline)",
    )
    ap.add_argument(
        "--event-loss-strength",
        type=float,
        help="global multiplier for SEC event loss boost (default: 1.0)",
    )
    ap.add_argument(
        "--event-loss-max-weight",
        type=float,
        help="hard upper cap on per-stock event weight (default: 4.0)",
    )
    ap.add_argument(
        "--event-loss-bottom-ratio",
        type=float,
        help="bottom-tail ListNet share for short/landmine ranking (default: 0.30, max: 0.50)",
    )
    ap.add_argument(
        "--boost-vix-buffett",
        action="store_true",
        help="preset: enable --with-us-macro and boost VIX (feat x2.0, loss 1.0) & Buffett Indicator (feat x2.5, loss 1.0)",
    )
    ap.add_argument("--vix-feature-weight", type=float, help="input feature scaling for 6 VIX channels (default: 1.0)")
    ap.add_argument("--buffett-feature-weight", type=float, help="input feature scaling for 2 Buffett Indicator channels (default: 1.0)")
    ap.add_argument("--vix-loss-weight", type=float, help="date-level loss boost multiplier for VIX panic/spike stress (default: 0.0)")
    ap.add_argument("--buffett-loss-weight", type=float, help="date-level loss boost multiplier for Buffett Indicator extreme/inflection (default: 0.0)")
    ap.add_argument("--macro-loss-max-weight", type=float, help="hard upper cap for macro regime date loss weight (default: 3.5)")

    # Architecture & training overrides
    ap.add_argument("--batch-dates", type=int)
    ap.add_argument("--grad-accum", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--patience", type=int, help="早停耐心值；<=0 或 >=epochs 时禁用早停，强制训满 epochs")
    ap.add_argument("--resume", action="store_true", help="从 out_dir/final_model.pt 断点续训（恢复 best 权重与已完成轮数）")
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--t-layers", type=int)
    ap.add_argument("--x-layers", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument(
        "--conditioning",
        choices=["none", "film", "cross_attn", "hybrid"],
        help="architectural conditioning mode: none | film | cross_attn | hybrid",
    )
    ap.add_argument("--condition-tokens", type=int)
    ap.add_argument("--lookback", type=int)
    ap.add_argument("--patch", type=int)
    ap.add_argument("--horizon", type=int, help="main target forward 1h bars (default 35 = 5 trading days)")
    ap.add_argument("--aux-horizon", type=int, help="aux target forward 1h bars (default 7 = 1 trading day)")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--ensemble", type=int)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--hold-buffer", type=float)
    ap.add_argument("--rebalance-bars", type=int, help="rebalance interval in 1h bars (7=daily, 35=weekly, 1=hourly)")
    ap.add_argument("--cost-bps", type=float)
    ap.add_argument("--no-membership", action="store_true")
    ap.add_argument("--trend-gate", action="store_true")
    ap.add_argument("--short-ratio", type=float, help="short exposure cap (max 0.30 = 30%%)")
    ap.add_argument("--short-k", type=int)
    ap.add_argument(
        "--long-short-gate",
        action="store_true",
        help="enable SEC long landmine veto + short resonance boost + anti-squeeze guard",
    )
    ap.add_argument("--no-long-short-gate", action="store_true")
    ap.add_argument("--long-veto-threshold", type=float)
    ap.add_argument("--short-boost-severe", type=float)
    ap.add_argument("--short-boost-governance", type=float)
    ap.add_argument("--short-resonance-max-z", type=float)
    ap.add_argument("--short-block-catalyst", type=float)
    ap.add_argument("--years", help="comma-separated OOS test years")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--multi-gpu", action="store_true")
    ap.add_argument("--no-multi-gpu", action="store_true")
    ap.add_argument("--fsdp", action="store_true", help="enable PyTorch FSDP FULL_SHARD")
    ap.add_argument("--checkpointing", action="store_true", help="enable activation checkpointing")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--deterministic",
        action="store_true",
        help="force deterministic CUDA kernels for run-to-run reproducibility (slower; pair with --no-compile)",
    )
    ap.add_argument("--quick", action="store_true")

    # IBKR execution
    ap.add_argument("--ib-port", type=int, default=4002)
    ap.add_argument("--budget", type=float, default=100_000.0)
    ap.add_argument("--order-type", choices=["market", "limit"], default="limit")
    ap.add_argument("--dry-run", action="store_true", default=True)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--allow-live", action="store_true")
    ap.add_argument("--pretrade-veto", action="store_true")
    ap.add_argument("--allow-short", action="store_true")
    ap.add_argument("--lookback-hours", type=int, default=72)
    args = ap.parse_args()

    cfg = build_1h_cfg(args)

    # 输出目录按日期命名（命名如 sf_1h_1b_20261211）
    if args.command in TRAIN_COMMANDS and args.date_tag is not None:
        cfg.out_dir = apply_date_tag(cfg.out_dir, args.date_tag or None)
    elif args.command in INFER_COMMANDS:
        cfg.out_dir = resolve_out_dir(cfg.out_dir)
    if args.command in TRAIN_COMMANDS | INFER_COMMANDS:
        print(f"Out-dir: {cfg.out_dir}", flush=True)

    if args.command == "prepare":
        data_1h.build_panel_1h(cfg)
        return

    if args.command == "execute":
        from src.stock_former.execute import execute

        execute(
            cfg,
            ib_port=args.ib_port,
            budget=args.budget,
            dry_run=not args.execute,
            allow_live=args.allow_live,
            order_type=args.order_type,
            pretrade_veto=args.pretrade_veto,
            allow_short=bool(args.allow_short or (args.short_ratio and args.short_ratio > 0)),
            short_ratio=args.short_ratio or 0.0,
            lookback_hours=args.lookback_hours,
        )
        return

    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; use /home/css/miniconda3/bin/python3 or --device cpu")
    configure_cuda()
    if args.deterministic:
        from src.stock_former.determinism import enable_determinism

        enable_determinism()
        if cfg.compile:
            print(
                "[determinism] torch.compile 仍在开启：融合内核不保证逐位一致，严格复现请追加 --no-compile",
                flush=True,
            )

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0 and cfg.device == "cuda":
        n_gpus = torch.cuda.device_count()
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(
            f"GPU: {n_gpus}x {name} ({total:.1f} GiB/GPU) | 1h hw={cfg.hw_profile} "
            f"fsdp={cfg.use_fsdp} ckpt={cfg.activation_checkpointing}",
            flush=True,
        )

    if not args.batch_dates:
        cfg.auto_fit_free_vram()
    if args.command == "signal":
        from src.stock_former.train import sync_cfg_from_checkpoint

        explicit_flags = set()
        if args.sentiment is not None or args.with_sentiment or args.no_sentiment:
            explicit_flags.add("sentiment")
        if args.with_dsa_screening or args.no_dsa_screening:
            explicit_flags.add("dsa_screening")
        if args.with_sec_events or args.no_sec_events:
            explicit_flags.add("sec_events")
        if args.with_earnings_surprise or args.no_earnings_surprise:
            explicit_flags.add("earnings_surprise")
        if args.with_us_macro or args.no_us_macro or args.boost_vix_buffett:
            explicit_flags.add("us_macro")
        if args.with_futures_macro or args.no_futures_macro:
            explicit_flags.add("futures_macro")
        if args.vix_feature_weight is not None or args.boost_vix_buffett:
            explicit_flags.add("vix_feature_weight")
        if args.buffett_feature_weight is not None or args.boost_vix_buffett:
            explicit_flags.add("buffett_feature_weight")
        if args.conditioning is not None:
            explicit_flags.add("conditioning")
        if args.condition_tokens is not None:
            explicit_flags.add("condition_tokens")
        if args.lookback is not None:
            explicit_flags.add("lookback")
        if args.patch is not None:
            explicit_flags.add("patch")
        sync_cfg_from_checkpoint(cfg, explicit_flags=explicit_flags)
    panel = data_1h.load_panel_1h(cfg, rebuild=args.rebuild)
    if rank == 0:
        print(
            f"Panel-1H: D={len(panel['dates'])} ({panel['dates'][0]} .. {panel['dates'][-1]}) "
            f"N={len(panel['tickers'])} F={panel['feats'].shape[2]} M={panel['market'].shape[1]} "
            f"sentiment={cfg.effective_sentiment_mode()} dsa_screening={'on' if cfg.use_dsa_screening_factors else 'off'} "
            f"sec_events={'on' if cfg.use_sec_event_factors else 'off'} "
            f"earnings={'on' if cfg.use_earnings_surprise_factors else 'off'} "
            f"us_macro={'on' if cfg.use_us_macro_factors else 'off'} "
            f"futures_macro={'on' if cfg.use_futures_macro_factors else 'off'} "
            f"event_loss={'on(x' + str(cfg.event_loss_strength) + ')' if cfg.use_event_weighted_loss else 'off'} "
            f"vix_w=({cfg.vix_feature_weight:.1f}f/{cfg.vix_loss_weight:.1f}l) "
            f"buffett_w=({cfg.buffett_feature_weight:.1f}f/{cfg.buffett_loss_weight:.1f}l) "
            f"ls_gate={'on' if cfg.use_long_short_gate else 'off'} "
            f"cond={cfg.conditioning_mode}(C={panel['cond'].shape[2] if 'cond' in panel else 0}) | "
            f"Model(d={cfg.d_model}, L={cfg.t_layers}+{cfg.x_layers}, H={cfg.heads}, "
            f"lb={cfg.lookback}/p={cfg.patch}, B={cfg.batch_dates}x{cfg.grad_accum})",
            flush=True,
        )

    if cfg.use_fsdp or is_torchrun():
        try:
            train_fsdp_final(cfg, panel)
        finally:
            cleanup_distributed()
        return

    from src.stock_former import train as train_mod

    if args.command == "walkforward":
        train_mod.walk_forward(cfg, panel)
    elif args.command == "train":
        models = train_mod.train_final(cfg, panel)
        train_mod.latest_signal(cfg, panel, models)
    elif args.command == "signal":
        models = train_mod.load_final(cfg, torch.device(cfg.device))
        train_mod.latest_signal(cfg, panel, models)
    elif args.command == "rebacktest":
        train_mod.rebacktest_saved(cfg, panel)
    elif args.command == "all":
        train_mod.walk_forward(cfg, panel)
        models = train_mod.train_final(cfg, panel)
        train_mod.latest_signal(cfg, panel, models)

    if cfg.device == "cuda" and torch.cuda.is_available():
        print(f"GPU peak memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
