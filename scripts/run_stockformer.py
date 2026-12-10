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
import json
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
from src.stock_former.profiles import (  # noqa: E402
    PROFILES, active_profile, apply_profile, detect_profile, profile_table,
)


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
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU: {name} (sm_{cap[0]}{cap[1]})  {total:.1f} GiB  torch {torch.__version__}", flush=True)


def build_cfg(args) -> SFConfig:
    cfg = SFConfig()
    sf_env = None
    try:
        from src.config.settings import get_config
        sf_env = getattr(get_config(), "stock_former", None)
        if sf_env is not None:
            cfg.use_sentiment_factors = bool(sf_env.use_sentiment_factors)
            cfg.sentiment_mode = str(sf_env.sentiment_mode)
    except Exception:  # noqa: BLE001
        pass
    # 硬件档位（profile）：命令行 --profile > .env 的 SF_PROFILE > 自动探测
    prof_name = args.profile or str(getattr(sf_env, "profile", "") or "auto")
    if prof_name == "auto" and args.device != "cuda":
        prof_name = "cpu" if args.device == "cpu" else "small"
    apply_profile(cfg, prof_name, device=args.device)
    if args.no_data_parallel:
        cfg.data_parallel = False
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
    if args.short_ratio is not None:
        cfg.short_ratio = min(max(0.0, args.short_ratio), 0.30)
    if args.short_k:
        cfg.short_k = args.short_k
    if args.years:
        cfg.test_years = [int(y) for y in args.years.split(",")]
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.compile:
        cfg.compile = True
    if args.no_compile:
        cfg.compile = False
    if args.no_data_parallel:
        cfg.data_parallel = False
    if args.quick:
        cfg.epochs = min(cfg.epochs, 2)
        cfg.ensemble = 1
        cfg.test_years = [2025, 2026]
        cfg.patience = 2
        cfg.warmup_steps = 10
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
        nargs="?",
        choices=["prepare", "walkforward", "train", "signal", "rebacktest", "tune", "execute", "all"],
        help="pipeline stage (omit only with --list-profiles)",
    )
    ap.add_argument("--rebuild", action="store_true", help="force rebuild panel.npz")
    ap.add_argument("--batch-dates", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--t-layers", type=int)
    ap.add_argument("--x-layers", type=int)
    ap.add_argument("--heads", type=int)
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
    ap.add_argument(
        "--profile",
        choices=list(PROFILES.keys()) + ["auto"],
        default=None,
        help="hardware scaling preset: 5090 (32G) | pro5000 (72G) | h100 (4x80G, data parallel) | small | cpu | auto (detect)",
    )
    ap.add_argument("--list-profiles", action="store_true", help="print hardware profiles and exit")
    ap.add_argument("--dry-config", action="store_true", help="print the resolved config (profile+overrides) and exit")
    ap.add_argument("--no-data-parallel", action="store_true", help="disable multi-GPU DataParallel even if the profile enables it")
    ap.add_argument("--with-sentiment", action="store_true", help="enable sentiment factors (uses SF_SENTIMENT_MODE or dsa)")
    ap.add_argument("--no-sentiment", action="store_true", help="disable sentiment factors (20+6 baseline)")
    ap.add_argument("--with-news", action="store_true", help="alias for --sentiment all")
    ap.add_argument("--trend-gate", action="store_true", help="scale equity exposure when SPY < MA200")
    ap.add_argument("--gate-exposure", type=float, help="exposure when trend gate is off (default 0.0)")
    ap.add_argument("--short-ratio", type=float, help="optional short exposure ratio (hard-capped at 0.30)")
    ap.add_argument("--short-k", type=int, help="number of short positions when short-ratio > 0")
    ap.add_argument("--years", help="comma-separated OOS test years")
    ap.add_argument("--out-dir", help="override output directory")
    ap.add_argument("--data-dir", help="override data directory")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true", help="force torch.compile on (profiles already decide a default)")
    ap.add_argument("--no-compile", action="store_true", help="force torch.compile off")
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

    if args.list_profiles:
        print(profile_table())
        print(f"\n本机自动探测结果（detected）: {detect_profile()}")
        return

    if not args.command:
        ap.error("the following arguments are required: command")

    cfg = build_cfg(args)

    if args.dry_config:
        keep = ["profile", "device", "d_model", "t_layers", "x_layers", "heads", "batch_dates",
                "epochs", "ensemble", "compile", "data_parallel", "lookback", "horizon", "lr",
                "top_k", "short_ratio", "short_k", "sentiment_mode", "use_sentiment_factors",
                "out_dir", "test_years"]
        print(json.dumps({k: getattr(cfg, k) for k in keep}, indent=2, ensure_ascii=False))
        print(f"resolved sentiment: {cfg.effective_sentiment_mode()}")
        return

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
    prof = active_profile(cfg)
    print(
        f"Profile: {prof.name} ({prof.label}) d_model={cfg.d_model} layers={cfg.t_layers}/{cfg.x_layers} "
        f"heads={cfg.heads} batch_dates={cfg.batch_dates} epochs={cfg.epochs} ensemble={cfg.ensemble} "
        f"compile={cfg.compile} data_parallel={cfg.data_parallel}",
        flush=True,
    )
    panel = data_mod.load_panel(cfg, rebuild=args.rebuild)
    print(
        f"Panel: D={len(panel['dates'])} ({panel['dates'][0]}..{panel['dates'][-1]}) "
        f"N={len(panel['tickers'])} F={panel['feats'].shape[2]} M={panel['market'].shape[1]} "
        f"sentiment={cfg.effective_sentiment_mode()} avg_elig={panel['eligible'].sum(1).mean():.0f}",
        flush=True,
    )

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
