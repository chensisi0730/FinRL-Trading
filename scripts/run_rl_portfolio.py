#!/usr/bin/env python3
"""GPU portfolio allocator: download / train / backtest / signal / execute.

Examples:
  python3 scripts/run_rl_portfolio.py all
  python3 scripts/run_rl_portfolio.py train --epochs 40 --batch-size 1024
  python3 scripts/run_rl_portfolio.py execute --dry-run --budget 100000
  python3 scripts/run_rl_portfolio.py execute --execute --allow-live --budget 20000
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

from src.rl_portfolio import RLConfig  # noqa: E402
from src.rl_portfolio import data as data_mod  # noqa: E402


def build_cfg(args) -> RLConfig:
    cfg = RLConfig()
    if args.epochs:
        cfg.epochs = args.epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.hidden:
        cfg.hidden = args.hidden
    if args.lookback:
        cfg.lookback = args.lookback
    if args.device:
        cfg.device = args.device
    if args.cost_bps is not None:
        cfg.cost_bps = args.cost_bps
    if args.objective:
        cfg.objective = args.objective
    if args.risk_aversion is not None:
        cfg.risk_aversion = args.risk_aversion
    if args.smooth is not None:
        cfg.smooth = args.smooth
    if args.top_k:
        cfg.top_k = args.top_k
    if args.years:
        cfg.test_years = [int(y) for y in args.years.split(",")]
    if args.start:
        cfg.start = args.start
    if args.stocks:
        cfg.universe_mode = "stocks"
        if not args.top_k:
            cfg.top_k = 25   # default concentration for the 499-name stock universe
        if not args.batch_size:
            cfg.batch_size = 64   # 499 assets + hidden=128 -> [B*N,H,T] activations must fit 32 GiB
        cfg.out_dir = "src/strategies/output/rl_portfolio_stocks"
    cfg.compile = bool(args.compile)
    if args.quick:
        cfg.epochs = min(cfg.epochs, 4)
        cfg.hidden = min(cfg.hidden, 64)
        cfg.test_years = [2024, 2025]
        cfg.patience = 2
    return cfg


def require_torch_cuda(cfg: RLConfig) -> None:
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; pass --device cpu or install a CUDA build of torch")
    if cfg.device == "cuda":
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"GPU: {name}  {total:.1f} GiB  torch {torch.__version__}")


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-native RL/differentiable portfolio allocator")
    ap.add_argument("command", choices=["download", "train", "backtest", "signal", "execute", "all"])
    ap.add_argument("--proxy", help="HTTP(S) proxy, e.g. http://127.0.0.1:7890 ('none' = direct)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--lookback", type=int)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--objective", choices=["log_growth", "sharpe", "utility"], default="log_growth")
    ap.add_argument("--risk-aversion", type=float, default=2.0)
    ap.add_argument("--top-k", type=int, help="momentum concentration (default 2)")
    ap.add_argument("--cost-bps", type=float)
    ap.add_argument("--smooth", type=float, help="weight EMA rate (0.05-0.3 trades less, 1.0 = raw)")
    ap.add_argument("--years", help="comma-separated OOS test years, e.g. 2023,2024,2025")
    ap.add_argument("--start", help="data start date, default 2010-01-01")
    ap.add_argument("--stocks", action="store_true",
                    help="use the 20y daily individual-stock universe (499 names + S&P 500 membership filter)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model")
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    # execution
    ap.add_argument("--ib-port", type=int, default=4002, help="4002=Gateway paper, 7497=TWS paper, 4001/7496=live")
    ap.add_argument("--budget", type=float, default=100_000.0)
    ap.add_argument("--order-type", choices=["market", "limit"], default="limit")
    ap.add_argument("--dry-run", action="store_true", default=True)
    ap.add_argument("--execute", action="store_true", help="actually submit IB orders")
    ap.add_argument("--allow-live", action="store_true", help="allow non-paper IB account")
    args = ap.parse_args()

    cfg = build_cfg(args)
    proxies = data_mod.resolve_proxy(args.proxy)

    if args.command in ("download", "all"):
        if proxies:
            print(f"Using proxy {proxies['https']}")
        data_mod.download(cfg, proxies)

    if args.command in ("train", "all"):
        require_torch_cuda(cfg)
        if cfg.universe_mode != "stocks":
            data_mod.ensure_data(cfg, proxies)
        feats, market, rets, dates, tickers, eligible = data_mod.prepare(cfg)
        print(f"Data: {len(dates)} days x {len(tickers)} assets x {feats.shape[2]} features "
              f"({dates[0]} -> {dates[-1]})")
        spy_ret = qqq_ret = None
        if cfg.universe_mode == "stocks":
            import numpy as np
            import pandas as pd
            spy_close, qqq_close = data_mod.load_market_benchmark(cfg)
            dts = pd.to_datetime(dates)
            if spy_close is not None:
                spy_ret = spy_close.reindex(dts).pct_change().to_numpy(dtype=np.float32)
            if qqq_close is not None:
                qqq_ret = qqq_close.reindex(dts).pct_change().to_numpy(dtype=np.float32)
        from src.rl_portfolio.train import run_pipeline
        run_pipeline(cfg, feats, market, rets, eligible, dates, tickers, spy_ret, qqq_ret)

    elif args.command == "backtest":
        import pandas as pd
        from src.rl_portfolio import backtest as bt
        out = Path(cfg.out_dir)
        rets = pd.read_csv(out / "oos_returns.csv", index_col=0, parse_dates=True)["ret"]
        turn = pd.read_csv(out / "oos_turnover.csv", index_col=0, parse_dates=True)["turnover"]
        bt.report(rets, {}, cfg.out_dir, cfg.cost_bps, turn, title="RL Portfolio (OOS, re-report)")

    elif args.command == "signal":
        require_torch_cuda(cfg)
        if cfg.universe_mode != "stocks":
            data_mod.ensure_data(cfg, proxies)
        feats, market, rets, dates, tickers, eligible = data_mod.prepare(cfg)
        from src.rl_portfolio.model import PortfolioNet
        from src.rl_portfolio.train import latest_signal
        state = torch.load(Path(cfg.out_dir) / "final_model.pt", map_location="cpu", weights_only=False)
        saved = state.get("config", {})
        model = PortfolioNet(n_assets=feats.shape[1], n_features=feats.shape[2],
                             hidden=saved.get("hidden", cfg.hidden),
                             layers=saved.get("layers", cfg.layers),
                             heads=saved.get("heads", cfg.heads),
                             dropout=saved.get("dropout", cfg.dropout),
                             temp=saved.get("temp", cfg.temp), n_market=market.shape[1],
                             top_k=saved.get("top_k", cfg.top_k),
                             gate_trend_weight=saved.get("gate_trend_weight", cfg.gate_trend_weight),
                             use_learned_gate=saved.get("use_learned_gate", cfg.use_learned_gate))
        model.load_state_dict(state["state_dict"])
        model.to(cfg.device)
        latest_signal(cfg, feats, market, rets, eligible, dates, model)

    elif args.command == "execute":
        from src.rl_portfolio.execute import execute
        execute(cfg, ib_port=args.ib_port, budget=args.budget,
                dry_run=not args.execute, allow_live=args.allow_live,
                order_type=args.order_type)

    if cfg.device == "cuda" and torch.cuda.is_available():
        print(f"GPU peak memory: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
