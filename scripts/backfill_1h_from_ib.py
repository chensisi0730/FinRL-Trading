#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通过本地 IB TWS / IB Gateway 补齐四大市场/指数前20市值股票的完整 10 年 1 小时线（1h）数据。

逻辑：
1. 读取 data/top20_10y/metadata_top20_summary.csv 获取股票清单。
2. 对照日线最早日期与现有 1h 数据最早日期，仅对缺少早期历史小时线的标的向 IB 请求历史数据。
3. 每次请求 1 年（1 Y）的 1 hour TRADES 数据，统一转换为 UTC 时间（与 Yahoo Finance 1h 对齐），
   合并去重后写回 data/top20_1h/。
"""

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd
from ib_insync import IB, Stock


PROJECT_ROOT = Path(__file__).resolve().parent.parent
META_PATH = PROJECT_ROOT / "data" / "top20_10y" / "metadata_top20_summary.csv"
DAILY_DIR = PROJECT_ROOT / "data" / "top20_10y" / "tickers"
H1_DIR = PROJECT_ROOT / "data" / "top20_1h"
H1_TICKERS_DIR = H1_DIR / "tickers"

IB_HOST = "127.0.0.1"
IB_PORT = 4002
IB_CLIENT_ID = 88
TARGET_START_DATE = "2016-12-08"


def to_ib_symbol(yf_ticker: str) -> str:
    """将 Yahoo Finance 代码格式转换为 IB 代码格式（如 BRK-B -> BRK B）。"""
    return yf_ticker.replace("-", " ")


def fetch_ib_1h_before(ib: IB, ticker: str, before_dt_str: str, target_start: str) -> pd.DataFrame:
    """从 IB 分段（每次 1 Y）向前拉取 1h 历史数据，直到 target_start 或无更多数据。"""
    contract = Stock(to_ib_symbol(ticker), "SMART", "USD")
    qualified = ib.qualifyContracts(contract)
    if not qualified:
        print(f" [无法识别合约 {ticker}]", end="")
        return pd.DataFrame()

    all_rows: List[Dict] = []
    # 转换为 IB 实测稳定支持的 endDateTime 格式: YYYYMMDD HH:MM:SS US/Eastern
    end_dt = pd.to_datetime(before_dt_str).tz_localize("UTC")
    target_dt = pd.to_datetime(target_start).tz_localize("UTC")

    empty_streak = 0
    for _ in range(10):
        if end_dt <= target_dt:
            break
        end_str = end_dt.tz_convert("US/Eastern").strftime("%Y%m%d %H:%M:%S US/Eastern")
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end_str,
            durationStr="1 Y",
            barSizeSetting="1 hour",
            whatToShow="TRADES",
            useRTH=True,
            formatDate=1,
            timeout=30,
        )
        time.sleep(0.35)

        if not bars:
            empty_streak += 1
            if empty_streak >= 2:
                break
            end_dt = end_dt - pd.DateOffset(years=1)
            continue

        empty_streak = 0
        earliest_bar_utc = None
        for b in bars:
            dt = b.date
            if isinstance(dt, datetime):
                if dt.tzinfo is None:
                    dt_utc = dt.replace(tzinfo=timezone.utc)
                else:
                    dt_utc = dt.astimezone(timezone.utc)
            else:
                dt_utc = pd.to_datetime(dt).tz_localize("UTC").to_pydatetime()

            if earliest_bar_utc is None or dt_utc < earliest_bar_utc:
                earliest_bar_utc = dt_utc

            all_rows.append(
                {
                    "datetime": dt_utc.replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S"),
                    "ticker": ticker,
                    "open": float(b.open),
                    "high": float(b.high),
                    "low": float(b.low),
                    "close": float(b.close),
                    "adj_close": float(b.close),
                    "volume": int(b.volume),
                }
            )

        if earliest_bar_utc is None:
            break
        next_end = pd.Timestamp(earliest_bar_utc) - pd.Timedelta(seconds=1)
        if next_end >= end_dt:
            break
        end_dt = next_end

    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    df = df[df["datetime"] >= f"{target_start} 00:00:00"]
    return df.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)


def main():
    if not META_PATH.exists():
        print(f"未找到 {META_PATH}")
        sys.exit(1)

    df_meta = pd.read_csv(META_PATH)
    unique_tickers = sorted(df_meta["ticker"].unique().tolist())

    ib = IB()
    print(f"正在连接 IB ({IB_HOST}:{IB_PORT}, clientId={IB_CLIENT_ID})...")
    ib.connect(IB_HOST, IB_PORT, clientId=IB_CLIENT_ID, timeout=15)
    print(f"连接成功！账户: {ib.managedAccounts()}")

    ticker_dfs: Dict[str, pd.DataFrame] = {}

    try:
        for idx, ticker in enumerate(unique_tickers, start=1):
            h1_path = H1_TICKERS_DIR / f"{ticker}_1h.csv"
            daily_path = DAILY_DIR / f"{ticker}.csv"

            df_existing = pd.read_csv(h1_path) if h1_path.exists() else pd.DataFrame()
            earliest_daily = TARGET_START_DATE
            if daily_path.exists():
                df_d = pd.read_csv(daily_path, usecols=["date"])
                if not df_d.empty:
                    earliest_daily = str(df_d["date"].min())

            if not df_existing.empty:
                earliest_1h = str(df_existing["datetime"].min())[:10]
            else:
                earliest_1h = "2026-12-08"

            # 如果已有小时线已经覆盖到日线最早日期附近（7天内），无需再补
            if pd.to_datetime(earliest_1h) <= pd.to_datetime(earliest_daily) + pd.Timedelta(days=7):
                print(f"  [{idx}/{len(unique_tickers)}] {ticker}: 已有完整历史 ({earliest_1h} ~ {df_existing['datetime'].max()[:10]}), 跳过")
                ticker_dfs[ticker] = df_existing
                continue

            print(f"  [{idx}/{len(unique_tickers)}] {ticker}: 补齐 {earliest_daily} ~ {earliest_1h} ...", end="", flush=True)
            df_back = fetch_ib_1h_before(ib, ticker, f"{earliest_1h} 00:00:00", earliest_daily)

            if not df_back.empty:
                df_merged = pd.concat([df_back, df_existing], ignore_index=True)
                # 若同一小时重叠，保留后面的现有数据（含 adj_close）
                df_merged = df_merged.drop_duplicates(subset=["datetime"], keep="last").sort_values("datetime").reset_index(drop=True)
                df_merged.to_csv(h1_path, index=False)
                ticker_dfs[ticker] = df_merged
                print(f" 完成 (新增 {len(df_back)} 行, 合并后共 {len(df_merged)} 行, {df_merged['datetime'].iloc[0]} ~ {df_merged['datetime'].iloc[-1]})")
            else:
                ticker_dfs[ticker] = df_existing
                print(" 未获取到更早数据")
    finally:
        ib.disconnect()
        print("已断开 IB 连接。")

    # 重新生成按市场/指数合并的 1h 文件
    for market_name, filename in [
        ("NASDAQ", "nasdaq_top20_1h.csv"),
        ("NYSE", "nyse_top20_1h.csv"),
        ("DJIA", "djia_top20_1h.csv"),
        ("SP500", "sp500_top20_1h.csv"),
    ]:
        t_list = df_meta[df_meta["market_index"] == market_name]["ticker"].tolist()
        frames = [ticker_dfs[t] for t in t_list if t in ticker_dfs and not ticker_dfs[t].empty]
        if frames:
            df_m = pd.concat(frames, ignore_index=True)
            out_path = H1_DIR / filename
            df_m.to_csv(out_path, index=False)
            print(f"已更新 {market_name} 1h 合并数据: {out_path} ({len(df_m)} 行)")

    all_frames = [df for df in ticker_dfs.values() if not df.empty]
    if all_frames:
        df_all = pd.concat(all_frames, ignore_index=True)
        all_path = H1_DIR / "all_top20_combined_1h.csv"
        df_all.to_csv(all_path, index=False)
        print(f"已更新去重汇总 1h 数据: {all_path} ({len(df_all)} 行)")


if __name__ == "__main__":
    main()
