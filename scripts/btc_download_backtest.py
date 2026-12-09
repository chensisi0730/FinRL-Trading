#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
比特币(BTC-USD)日线下载 + 交易回测
====================================

功能：
1. 使用 yfinance 下载 BTC-USD 日线行情（无需 FMP API Key）。
2. 保存为标准 CSV（date/open/high/low/close/adj_close/volume）。
3. 内置三种可切换策略并做日频回测：
   - sma      : 双均线趋势（快线在慢线上方则满仓，否则空仓）
   - momentum : N 日动量（过去 N 日收益为正则满仓）
   - buyhold  : 买入并持有（基准）
4. 输出绩效指标、权益曲线、交易记录与回测图。

防未来函数：信号在当日收盘后产生，次日才生效（position.shift(1)）。
交易成本：按仓位变化（换手率）计提。

用法示例：
    python scripts/btc_download_backtest.py
    python scripts/btc_download_backtest.py --start 2017-01-01 --fast 20 --slow 60
    python scripts/btc_download_backtest.py --strategy momentum --lookback 30
    python scripts/btc_download_backtest.py --strategy buyhold
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载比特币数据并做交易回测")
    parser.add_argument("--symbol", default="BTC-USD", help="Yahoo Finance 代码（默认 BTC-USD）")
    parser.add_argument("--start", default="2017-01-01", help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", default=datetime.today().strftime("%Y-%m-%d"),
                        help="结束日期 YYYY-MM-DD（默认今天）")
    parser.add_argument("--strategy", choices=["sma", "momentum", "buyhold"], default="sma",
                        help="策略类型（默认 sma 双均线）")
    parser.add_argument("--fast", type=int, default=20, help="双均线快线周期（默认 20）")
    parser.add_argument("--slow", type=int, default=60, help="双均线慢线周期（默认 60）")
    parser.add_argument("--lookback", type=int, default=30, help="动量回看天数（默认 30）")
    parser.add_argument("--cost", type=float, default=0.001, help="单边交易成本率（默认 0.1%%）")
    parser.add_argument("--capital", type=float, default=100000.0, help="初始资金（默认 100000）")
    parser.add_argument("--annualization", type=int, default=365, help="年化因子（加密 365，股票 252）")
    parser.add_argument("--outdir", default="data/btc", help="输出目录")
    return parser.parse_args()


def download_btc(symbol: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(symbol, start=start, end=end_exclusive,
                      auto_adjust=False, progress=False, actions=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"未能下载 {symbol} 数据，请检查网络或代码是否正确")

    # yfinance 单标的多为 MultiIndex 列，取第一层
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    rename_map = {"Open": "open", "High": "high", "Low": "low",
                  "Close": "close", "Adj Close": "adj_close", "Volume": "volume"}
    df = raw.rename(columns=rename_map)
    keep = ["open", "high", "low", "close", "adj_close", "volume"]
    df = df[[c for c in keep if c in df.columns]].copy()
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]

    df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["close"]).astype(float)
    return df


def build_signal(df: pd.DataFrame, args: argparse.Namespace) -> pd.Series:
    close = df["close"]
    if args.strategy == "sma":
        fast_ma = close.rolling(args.fast, min_periods=args.fast).mean()
        slow_ma = close.rolling(args.slow, min_periods=args.slow).mean()
        signal = (fast_ma > slow_ma).astype(float)
        signal[slow_ma.isna()] = 0.0
    elif args.strategy == "momentum":
        signal = (close.pct_change(args.lookback).fillna(0.0) > 0).astype(float)
    elif args.strategy == "buyhold":
        signal = pd.Series(1.0, index=df.index)
    else:
        raise ValueError(f"未知策略: {args.strategy}")
    return signal


def calc_metrics(equity: pd.Series, returns: pd.Series, annualization: int) -> dict:
    if len(equity) == 0:
        return {}
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    years = len(returns) / annualization if annualization > 0 else 0.0
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    ann_vol = float(returns.std() * np.sqrt(annualization)) if len(returns) > 1 else 0.0
    sharpe = float(returns.mean() / returns.std() * np.sqrt(annualization)) if returns.std() > 0 else 0.0

    downside = returns[returns < 0]
    downside_std = float(downside.std()) if len(downside) > 1 else 0.0
    sortino = float(returns.mean() / downside_std * np.sqrt(annualization)) if downside_std > 0 else 0.0

    cummax = equity.cummax()
    drawdown = equity / cummax - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    active = returns[returns != 0]
    win_rate = float((active > 0).sum() / len(active)) if len(active) > 0 else 0.0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annual_volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "days": int(len(returns)),
    }


def run_backtest(df: pd.DataFrame, position: pd.Series, cost: float,
                 capital: float, annualization: int):
    ret = df["close"].pct_change().fillna(0.0)
    turnover = position.diff().abs()
    turnover.iloc[0] = abs(float(position.iloc[0]))  # 首次建仓成本
    strategy_ret = position * ret - turnover * cost
    equity = (1.0 + strategy_ret).cumprod() * capital
    metrics = calc_metrics(equity, strategy_ret, annualization)
    metrics["num_trades"] = int((turnover > 0).sum())
    metrics["total_cost"] = float((turnover * cost).sum())
    return equity, strategy_ret, turnover, metrics


def build_trades(df: pd.DataFrame, position: pd.Series) -> pd.DataFrame:
    delta = position.diff()
    delta.iloc[0] = position.iloc[0]
    idx = delta[delta != 0].index
    trades = pd.DataFrame({
        "date": idx,
        "action": ["BUY" if delta.loc[i] > 0 else "SELL" for i in idx],
        "price": df.loc[idx, "close"].values,
        "position_after": position.loc[idx].values,
    })
    return trades.reset_index(drop=True)


def save_plot(equity: pd.Series, benchmark: pd.Series, drawdown: pd.Series, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[warn] 未生成图片（matplotlib 不可用）: {exc}")
        return
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(equity.index, equity.values, label="Strategy", linewidth=1.4)
    axes[0].plot(benchmark.index, benchmark.values, label="Buy & Hold", linewidth=1.2, alpha=0.8)
    axes[0].set_ylabel("Equity")
    axes[0].set_title("BTC Backtest Equity Curve")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.4)
    axes[1].set_ylabel("Drawdown")
    axes[1].set_xlabel("Date")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    outdir = PROJECT_ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] 下载 {args.symbol} ({args.start} ~ {args.end}) ...")
    df = download_btc(args.symbol, args.start, args.end)
    data_path = outdir / f"{args.symbol.replace('-', '')}_daily.csv"
    df.to_csv(data_path, index=True, index_label="date")
    print(f"      {len(df)} 条记录 -> {data_path}")

    print(f"[2/4] 生成信号（策略={args.strategy}）...")
    signal = build_signal(df, args)
    position = signal.shift(1).fillna(0.0)  # 次日生效，防未来函数

    print("[3/4] 运行回测 ...")
    equity, strat_ret, turnover, metrics = run_backtest(
        df, position, args.cost, args.capital, args.annualization)

    # 基准：买入并持有
    bh_position = pd.Series(1.0, index=df.index)
    bh_equity, bh_ret, _, bh_metrics = run_backtest(
        df, bh_position, args.cost, args.capital, args.annualization)

    trades = build_trades(df, position)

    drawdown = equity / equity.cummax() - 1.0
    equity_path = outdir / f"{args.strategy}_equity.csv"
    equity_df = pd.DataFrame({
        "date": equity.index,
        "equity": equity.values,
        "strategy_return": strat_ret.values,
        "position": position.values,
        "drawdown": drawdown.values,
    })
    equity_df.to_csv(equity_path, index=False)

    trades_path = outdir / f"{args.strategy}_trades.csv"
    trades.to_csv(trades_path, index=False)

    metrics_path = outdir / f"{args.strategy}_metrics.json"
    payload = {
        "symbol": args.symbol,
        "strategy": args.strategy,
        "params": {
            "fast": args.fast, "slow": args.slow, "lookback": args.lookback,
            "cost": args.cost, "capital": args.capital,
            "annualization": args.annualization,
        },
        "period": {"start": str(df.index.min().date()), "end": str(df.index.max().date()),
                   "bars": int(len(df))},
        "strategy_metrics": metrics,
        "buyhold_metrics": bh_metrics,
    }
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_path = outdir / f"{args.strategy}_equity.png"
    save_plot(equity, bh_equity, drawdown, plot_path)

    print("[4/4] 回测完成\n")
    rows = [
        ("期间", f"{df.index.min().date()} ~ {df.index.max().date()}"),
        ("交易日数", f"{len(df)}"),
        ("策略", args.strategy),
        ("总收益", f"{metrics['total_return']:.2%}  (买入持有 {bh_metrics['total_return']:.2%})"),
        ("年化收益 CAGR", f"{metrics['cagr']:.2%}  (买入持有 {bh_metrics['cagr']:.2%})"),
        ("年化波动", f"{metrics['annual_volatility']:.2%}"),
        ("Sharpe", f"{metrics['sharpe']:.2f}  (买入持有 {bh_metrics['sharpe']:.2f})"),
        ("Sortino", f"{metrics['sortino']:.2f}"),
        ("最大回撤", f"{metrics['max_drawdown']:.2%}  (买入持有 {bh_metrics['max_drawdown']:.2%})"),
        ("Calmar", f"{metrics['calmar']:.2f}"),
        ("胜率(非零日)", f"{metrics['win_rate']:.2%}"),
        ("交易次数", f"{metrics['num_trades']}"),
        ("累计成本", f"{metrics['total_cost']:.2%}"),
        ("期末权益", f"{equity.iloc[-1]:,.0f}"),
    ]
    for k, v in rows:
        print(f"  {k:<14}: {v}")
    print(f"\n输出目录: {outdir}")
    print(f"  - 数据: {data_path.name}")
    print(f"  - 权益: {equity_path.name}")
    print(f"  - 交易: {trades_path.name}")
    print(f"  - 指标: {metrics_path.name}")
    if plot_path.exists():
        print(f"  - 图表: {plot_path.name}")


if __name__ == "__main__":
    main()
