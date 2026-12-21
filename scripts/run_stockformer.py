#!/usr/bin/env python3
"""GPU cross-sectional Transformer (StockFormer): prepare / walkforward / train / signal / tune / execute.

Examples:
  /home/css/miniconda3/bin/python3 scripts/run_stockformer.py prepare
  /home/css/miniconda3/bin/python3 scripts/run_stockformer.py walkforward --quick
  /home/css/miniconda3/bin/python3 scripts/run_stockformer.py tune
  /home/css/miniconda3/bin/python3 scripts/run_stockformer.py walkforward --batch-dates 96 --ensemble 3
  /home/css/miniconda3/bin/python3 scripts/run_stockformer.py train
  /home/css/miniconda3/bin/python3 scripts/run_stockformer.py execute --dry-run --budget 100000 --ib-port 4002
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.stock_former import SFConfig  # noqa: E402
from src.stock_former import data as data_mod  # noqa: E402
from src.stock_former.outdir import apply_date_tag, resolve_out_dir  # noqa: E402

# 训练类命令：输出目录按日期命名，避免多次实验互相覆盖
TRAIN_COMMANDS = {"walkforward", "train", "tune", "all"}
# 推理 / 执行类命令：未显式给日期时自动定位最近一次训练目录
INFER_COMMANDS = {"signal", "rebacktest", "execute"}


def configure_cuda() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def require_gpu(cfg: SFConfig) -> None:
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; pass --device cpu or use /home/css/miniconda3/bin/python3")
    if cfg.device == "cuda":
        configure_cuda()
        n_gpus = torch.cuda.device_count()
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        cap = torch.cuda.get_device_capability(0)
        dp_tag = f" | multi_gpu={cfg.multi_gpu} (x{n_gpus})" if n_gpus > 1 else ""
        print(
            f"GPU: {n_gpus}x {name} (sm_{cap[0]}{cap[1]})  {total:.1f} GiB/GPU  "
            f"torch {torch.__version__} | hw={cfg.hw_profile}{dp_tag}",
            flush=True,
        )


def build_cfg(args) -> SFConfig:
    cfg = SFConfig()
    hw_sel = args.hw
    try:
        from src.config.settings import get_config
        sf_env = getattr(get_config(), "stock_former", None)
        if sf_env is not None:
            if hw_sel is None:
                hw_sel = sf_env.hw_profile
            cfg.use_sentiment_factors = bool(sf_env.use_sentiment_factors)
            cfg.sentiment_mode = str(sf_env.sentiment_mode)
            cfg.use_dsa_screening_factors = bool(getattr(sf_env, "use_dsa_screening_factors", False))
            cfg.use_sec_event_factors = bool(getattr(sf_env, "use_sec_event_factors", False))
            cfg.use_earnings_surprise_factors = bool(getattr(sf_env, "use_earnings_surprise_factors", False))
            cfg.use_us_macro_factors = bool(getattr(sf_env, "use_us_macro_factors", False))
            cfg.use_futures_macro_factors = bool(getattr(sf_env, "use_futures_macro_factors", False))
            cfg.use_event_weighted_loss = bool(getattr(sf_env, "use_event_weighted_loss", False))
            cfg.event_loss_strength = float(getattr(sf_env, "event_loss_strength", 1.0))
            cfg.use_long_short_gate = bool(getattr(sf_env, "use_long_short_gate", False))
            cfg.conditioning_mode = str(getattr(sf_env, "conditioning_mode", "none"))
    except Exception:  # noqa: BLE001
        pass
    if hw_sel:
        cfg.apply_hw_profile(hw_sel)
    if args.batch_dates:
        cfg.batch_dates = args.batch_dates
    if args.epochs:
        cfg.epochs = args.epochs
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
    if args.horizon:
        cfg.horizon = args.horizon
    if args.lr:
        cfg.lr = args.lr
    if args.ensemble:
        cfg.ensemble = args.ensemble
    if args.top_k:
        cfg.top_k = args.top_k
    if args.hold_buffer is not None:
        cfg.hold_buffer = args.hold_buffer
    if args.rebalance_days:
        cfg.rebalance_days = args.rebalance_days
    if args.cost_bps is not None:
        cfg.cost_bps = args.cost_bps
    if args.no_membership:
        cfg.use_membership = False
    if args.trend_gate:
        cfg.trend_gate = True
    if args.gate_exposure is not None:
        cfg.gate_exposure = args.gate_exposure
    if args.with_news:
        cfg.use_news_features = True
        cfg.use_sentiment_factors = True
        cfg.sentiment_mode = "all"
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
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.data_dir:
        cfg.data_dir = args.data_dir
    cfg.device = args.device
    if args.compile:
        cfg.compile = True
    if args.no_compile:
        cfg.compile = False
    if args.multi_gpu:
        cfg.multi_gpu = True
    if args.no_multi_gpu:
        cfg.multi_gpu = False
    if args.quick:
        cfg.epochs = min(cfg.epochs, 2)
        cfg.ensemble = 1
        cfg.test_years = [2025, 2026]
        cfg.patience = 2
        cfg.warmup_steps = 10
    cfg.deterministic = bool(args.deterministic)
    return cfg


def run_tune(cfg: SFConfig, panel) -> None:
    """Benchmark batch_dates / d_model / compile on RTX 5090 to find sweet-spot GPU saturation."""
    from src.stock_former.train import GPUMonitor, GPUPanel, _fold_indices, train_one

    device = torch.device(cfg.device)
    gp = GPUPanel(panel, device)
    dates = pd.to_datetime(panel["dates"])
    fi = _fold_indices(dates, 2025, cfg, gp)
    assert fi is not None
    train_idx, val_idx, _ = fi

    candidates = [
        {"batch_dates": 48, "d_model": 256, "t_layers": 3, "x_layers": 2, "heads": 8, "compile": False},
        {"batch_dates": 64, "d_model": 256, "t_layers": 3, "x_layers": 2, "heads": 8, "compile": False},
        {"batch_dates": 80, "d_model": 256, "t_layers": 3, "x_layers": 2, "heads": 8, "compile": False},
        {"batch_dates": 64, "d_model": 320, "t_layers": 3, "x_layers": 2, "heads": 8, "compile": False},
        {"batch_dates": 64, "d_model": 256, "t_layers": 3, "x_layers": 2, "heads": 8, "compile": True},
    ]
    rows = []
    for c in candidates:
        sub = SFConfig(**{**cfg.__dict__, **c, "epochs": 3, "patience": 3, "warmup_steps": 15})
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tag = f"B={c['batch_dates']} d={c['d_model']} L={c['t_layers']}+{c['x_layers']} compile={c['compile']}"
        print(f"\n=== Tune: {tag} ===", flush=True)
        try:
            t0 = time.time()
            with GPUMonitor(interval=0.25) as mon:
                _, vic, st = train_one(sub, gp, train_idx, val_idx, seed=cfg.seed, log_prefix="  ")
            wall = time.time() - t0
            mem_gib = torch.cuda.max_memory_allocated() / 2**30
            a = np.array(mon.samples) if mon.samples else np.zeros((1, 3))
            busy = a[a[:, 0] > 5]
            util_busy = float(busy[:, 0].mean()) if len(busy) else 0.0
            pwr_max = float(a[:, 2].max())
            pwr_busy = float(busy[:, 2].mean()) if len(busy) else 0.0
            rows.append({
                **c,
                "M_tok_s": round(st["tok_per_s"] / 1e6, 2),
                "util_busy_%": round(util_busy, 1),
                "pwr_busy_W": round(pwr_busy, 0),
                "pwr_max_W": round(pwr_max, 0),
                "peak_GiB": round(mem_gib, 2),
                "wall_s": round(wall, 1),
                "val_ic": round(vic, 4),
            })
            print("  " + mon.summary(), flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"  OOM at {tag}", flush=True)
            rows.append({**c, "M_tok_s": 0.0, "util_busy_%": -1.0, "peak_GiB": -1.0})
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "gpu_tune_benchmark.csv", index=False)
    print("\n=== GPU Throughput Benchmark Summary ===")
    print(df.to_string(index=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="StockFormer GPU cross-sectional stock selector")
    ap.add_argument(
        "command",
        choices=["prepare", "walkforward", "train", "signal", "rebacktest", "tune", "execute", "all"],
    )
    ap.add_argument("--rebuild", action="store_true", help="force rebuild panel.npz")
    ap.add_argument("--batch-dates", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--t-layers", type=int)
    ap.add_argument("--x-layers", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument(
        "--conditioning",
        choices=["none", "film", "cross_attn", "hybrid"],
        help="architectural conditioning mode: none | film (AdaLN-Zero FiLM) | cross_attn | hybrid",
    )
    ap.add_argument(
        "--condition-tokens",
        type=int,
        help="number of stock-event memory slots for cross_attn/hybrid conditioning (default: 4)",
    )
    ap.add_argument("--lookback", type=int)
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--ensemble", type=int)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--hold-buffer", type=float)
    ap.add_argument("--rebalance-days", type=int)
    ap.add_argument("--cost-bps", type=float)
    ap.add_argument("--no-membership", action="store_true", help="disable S&P 500 historical membership filter")
    ap.add_argument(
        "--sentiment",
        choices=["off", "dsa", "news", "all"],
        help="sentiment factor ablation switch: off (20+6 baseline) | dsa (F+4,M+3) | news (F+5) | all (F+9,M+3)",
    )
    ap.add_argument("--with-sentiment", action="store_true", help="enable sentiment factors (uses SF_SENTIMENT_MODE or dsa)")
    ap.add_argument("--no-sentiment", action="store_true", help="disable sentiment factors (20+6 baseline)")
    ap.add_argument("--with-news", action="store_true", help="alias for --sentiment all")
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
        help="append 13 causal US macro & VIX market-context channels (VIX, Shiller CAPE/PE/DivYield, Buffett Indicator, GDP)",
    )
    ap.add_argument(
        "--no-us-macro",
        action="store_true",
        help="disable US macro & VIX market-context channels",
    )
    ap.add_argument(
        "--with-futures-macro",
        action="store_true",
        help="append 16 causal cross-asset futures market-context channels (Treasury rates, commodities, equity index spreads, stock-bond/gold corr)",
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
    ap.add_argument("--trend-gate", action="store_true", help="scale equity exposure when SPY < MA200")
    ap.add_argument("--gate-exposure", type=float, help="exposure when trend gate is off (default 0.0)")
    ap.add_argument("--short-ratio", type=float, help="optional short exposure ratio (hard-capped at 0.30)")
    ap.add_argument("--short-k", type=int, help="number of short positions when short-ratio > 0")
    ap.add_argument(
        "--long-short-gate",
        action="store_true",
        help="enable SEC long landmine veto + short resonance boost + anti-squeeze guard",
    )
    ap.add_argument(
        "--no-long-short-gate",
        action="store_true",
        help="disable SEC long-short eligibility gate",
    )
    ap.add_argument("--long-veto-threshold", type=float, help="SEC severe-negative threshold for long veto (default: 0.55)")
    ap.add_argument("--short-boost-severe", type=float, help="short resonance boost for SEC severe-negative (default: 1.00)")
    ap.add_argument("--short-boost-governance", type=float, help="short resonance boost for governance risk (default: 0.50)")
    ap.add_argument("--short-resonance-max-z", type=float, help="max model z-score allowed for short boost (default: 0.0)")
    ap.add_argument("--short-block-catalyst", type=float, help="SEC positive catalyst threshold to block shorting (default: 1.50)")
    ap.add_argument("--years", help="comma-separated OOS test years")
    ap.add_argument("--out-dir", help="override output directory")
    ap.add_argument(
        "--date-tag",
        nargs="?",
        const="",
        default=None,
        help="给 --out-dir 追加日期后缀（不带值=当天 YYYYMMDD，可传自定义标签）；"
        "signal/rebacktest/execute 会自动定位最新日期目录",
    )
    ap.add_argument("--data-dir", help="override data directory")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--hw",
        choices=["auto", "5090", "pro5000", "h100x4", "h100x4_1b", "h100x4_10b"],
        help="hardware profile: auto | 5090 (32G) | pro5000 (72G) | h100x4 | h100x4_1b (1.2B FSDP) | h100x4_10b (10.1B FSDP)",
    )
    ap.add_argument("--multi-gpu", action="store_true", help="enable DataParallel across all visible GPUs")
    ap.add_argument("--no-multi-gpu", action="store_true", help="disable DataParallel even if profile enables it")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model")
    ap.add_argument("--no-compile", action="store_true", help="disable torch.compile")
    ap.add_argument(
        "--deterministic",
        action="store_true",
        help="force deterministic CUDA kernels for run-to-run reproducibility (slower; pair with --no-compile)",
    )
    ap.add_argument("--quick", action="store_true", help="smoke-test run (2 folds, 2 epochs, 1 seed)")
    # IBKR execution
    ap.add_argument("--ib-port", type=int, default=4002)
    ap.add_argument("--budget", type=float, default=100_000.0)
    ap.add_argument("--order-type", choices=["market", "limit"], default="limit")
    ap.add_argument("--dry-run", action="store_true", default=True)
    ap.add_argument("--execute", action="store_true", help="submit real IB orders")
    ap.add_argument("--allow-live", action="store_true", help="allow non-paper IB port")
    ap.add_argument("--pretrade-veto", action="store_true", help="run qwen3.8 live news landmine veto before IB execution")
    ap.add_argument("--allow-short", action="store_true", help="allow short positions (capped at 30%%)")
    ap.add_argument("--lookback-hours", type=int, default=72, help="news lookback hours for --pretrade-veto")
    args = ap.parse_args()

    cfg = build_cfg(args)

    # 输出目录按日期命名（命名如 stock_former_dsa_20261211）
    if args.command in TRAIN_COMMANDS and args.date_tag is not None:
        cfg.out_dir = apply_date_tag(cfg.out_dir, args.date_tag or None)
    elif args.command in INFER_COMMANDS:
        cfg.out_dir = resolve_out_dir(cfg.out_dir)
    if args.command in TRAIN_COMMANDS | INFER_COMMANDS:
        print(f"Out-dir: {cfg.out_dir}", flush=True)

    if args.command == "prepare":
        data_mod.build_panel(cfg)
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

    require_gpu(cfg)
    if args.deterministic:
        from src.stock_former.determinism import enable_determinism

        enable_determinism()
        if cfg.compile:
            print(
                "[determinism] torch.compile 仍在开启：融合内核不保证逐位一致，严格复现请追加 --no-compile",
                flush=True,
            )
    if not args.batch_dates:
        cfg.auto_fit_free_vram()
    if args.command == "signal":
        from src.stock_former.train import sync_cfg_from_checkpoint

        explicit_flags = set()
        if args.sentiment is not None or args.with_sentiment or args.no_sentiment or args.with_news:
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
        sync_cfg_from_checkpoint(cfg, explicit_flags=explicit_flags)
    panel = data_mod.load_panel(cfg, rebuild=args.rebuild)
    print(
        f"Panel: D={len(panel['dates'])} ({panel['dates'][0]}..{panel['dates'][-1]}) "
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
        f"lb={cfg.lookback}, B={cfg.batch_dates}, ens={cfg.ensemble}, dp={cfg.multi_gpu})",
        flush=True,
    )

    from src.stock_former.distributed import cleanup_distributed, is_torchrun, train_fsdp_final

    if cfg.use_fsdp or is_torchrun():
        try:
            train_fsdp_final(cfg, panel)
        finally:
            cleanup_distributed()
        return

    from src.stock_former import train as train_mod

    if args.command == "tune":
        run_tune(cfg, panel)
    elif args.command == "walkforward":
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
