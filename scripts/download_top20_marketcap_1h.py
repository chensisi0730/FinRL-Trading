#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载已获取的四大市场/指数（NASDAQ、NYSE、DJIA、S&P 500）前20市值股票的 1 小时线（1h）交易数据。

说明：
- 股票清单读取自 data/top20_10y/metadata_top20_summary.csv
- 由于 Yahoo Finance 对 1h 级别数据限制最多仅能获取最近 730 天（约 2 年），
  本脚本会下载免费接口可获取的最大时间跨度（period="730d"）。
- 输出目录：data/top20_1h/
"""

import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
META_PATH = PROJECT_ROOT / "data" / "top20_10y" / "metadata_top20_summary.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "top20_1h"
TICKERS_DIR = OUTPUT_DIR / "tickers"


def download_ticker_1h_max(ticker: str) -> pd.DataFrame:
    """下载单只股票 Yahoo Finance 允许的最大范围（730天）1h K线数据。"""
    df = yf.download(
        ticker,
        period="730d",
        interval="1h",
        auto_adjust=False,
        actions=False,
        progress=False,
        multi_level_index=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.reset_index()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    # yfinance 1h 的时间列通常为 Datetime
    dt_col = "Datetime" if "Datetime" in df.columns else ("Date" if "Date" in df.columns else df.columns[0])
    rename_map = {
        dt_col: "datetime",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    df = df.rename(columns=rename_map)
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d %H:%M:%S")
    df["ticker"] = ticker

    keep_cols = ["datetime", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    for col in keep_cols:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep_cols].sort_values("datetime").reset_index(drop=True)


def main():
    if not META_PATH.exists():
        print(f"错误：未找到元数据文件 {META_PATH}，请先运行 download_top20_marketcap_10y.py")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TICKERS_DIR.mkdir(parents=True, exist_ok=True)

    df_meta = pd.read_csv(META_PATH)
    unique_tickers = sorted(df_meta["ticker"].unique().tolist())

    print(f"共需下载 {len(unique_tickers)} 只独立股票的 1 小时线数据（Yahoo Finance 最大支持最近 730 天）...")

    ticker_dfs: Dict[str, pd.DataFrame] = {}
    failed_tickers: List[str] = []

    for idx, ticker in enumerate(unique_tickers, start=1):
        print(f"  [{idx}/{len(unique_tickers)}] 下载 {ticker} (1h) ...", end="", flush=True)
        try:
            df_t = download_ticker_1h_max(ticker)
            if df_t.empty:
                print(" 失败（数据为空）")
                failed_tickers.append(ticker)
            else:
                ticker_path = TICKERS_DIR / f"{ticker}_1h.csv"
                df_t.to_csv(ticker_path, index=False)
                ticker_dfs[ticker] = df_t
                print(f" 成功 ({len(df_t)} 行, {df_t['datetime'].iloc[0]} ~ {df_t['datetime'].iloc[-1]})")
        except Exception as exc:
            print(f" 异常: {exc}")
            failed_tickers.append(ticker)
        time.sleep(0.1)

    for market_name, filename in [
        ("NASDAQ", "nasdaq_top20_1h.csv"),
        ("NYSE", "nyse_top20_1h.csv"),
        ("DJIA", "djia_top20_1h.csv"),
        ("SP500", "sp500_top20_1h.csv"),
    ]:
        t_list = df_meta[df_meta["market_index"] == market_name]["ticker"].tolist()
        frames = [ticker_dfs[t] for t in t_list if t in ticker_dfs]
        if frames:
            df_m = pd.concat(frames, ignore_index=True)
            out_path = OUTPUT_DIR / filename
            df_m.to_csv(out_path, index=False)
            print(f"已保存 {market_name} 1h 合并数据: {out_path} ({len(df_m)} 行)")

    if ticker_dfs:
        df_all = pd.concat(ticker_dfs.values(), ignore_index=True)
        all_path = OUTPUT_DIR / "all_top20_combined_1h.csv"
        df_all.to_csv(all_path, index=False)
        print(f"已保存去重汇总 1h 数据: {all_path} ({len(df_all)} 行)")

    if failed_tickers:
        print(f"\n[警告] 以下股票下载失败: {failed_tickers}")
        sys.exit(1)
    else:
        print("\n全部股票 1h 小时线数据（近730天）下载完成！")


if __name__ == "__main__":
    main()
