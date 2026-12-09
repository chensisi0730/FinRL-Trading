#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载美股市值前 200 独立公司（NASDAQ + NYSE）的 10 年 1 小时线（1h）交易数据。

分两阶段执行（天然支持断点续传）：
- Phase 1: 从 NASDAQ Screener API 获取全美股市值前 200 独立公司，并用 yfinance 快速下载近 730 天 1h 数据。
- Phase 2: 连接本地 IB Gateway (127.0.0.1:4002)，按稳健速率控制（防 Pacing Violation）逐只补齐 2016-12-08 ~ 2024-01-10 的 1h 历史数据，每只股票完成后立即落盘。

用法：
  # 完整执行（Phase 1 + Phase 2）
  /Users/css/miniconda3/bin/python3 scripts/download_top200_1h_10y.py

  # 仅执行 Phase 1（快速获取前200名单 + 近730天 1h 数据）
  /Users/css/miniconda3/bin/python3 scripts/download_top200_1h_10y.py --phase1-only
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests
import yfinance as yf
from ib_insync import IB, Stock


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "top200_1h"
TICKERS_DIR = OUT_DIR / "tickers"
META_PATH = OUT_DIR / "metadata_top200.csv"
COMBINED_PATH = OUT_DIR / "top200_combined_1h_10y.csv"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

DUPLICATE_SHARE_CLASS_SKIP = {
    "GOOG": "GOOGL",
    "GOOGM": "GOOGL",
    "GOOGN": "GOOGL",
    "BRK/A": "BRK/B",
    "BRK-A": "BRK-B",
    "FOX": "FOXA",
    "NWS": "NWSA",
}

TARGET_START_DATE = "2016-12-08"


def normalize_yf_ticker(symbol: str) -> str:
    return symbol.strip().replace("/", "-").replace(".", "-")


def to_ib_symbol(yf_ticker: str) -> str:
    return yf_ticker.replace("-", " ")


def parse_market_cap(val) -> float:
    if val is None or val == "":
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).replace("$", "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return 0.0


def fetch_us_top200() -> pd.DataFrame:
    """从 NASDAQ Screener API 拉取全美股（NASDAQ + NYSE）市值前 200 独立公司。"""
    all_rows: List[Dict] = []
    for exch in ("nasdaq", "nyse"):
        url = f"https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=250&exchange={exch}"
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        rows = resp.json()["data"]["table"]["rows"]
        for r in rows:
            r["_exchange"] = exch.upper()
            all_rows.append(r)

    # 按市值全局降序排序
    for r in all_rows:
        r["_mcap"] = parse_market_cap(r.get("marketCap"))
    all_rows.sort(key=lambda x: x["_mcap"], reverse=True)

    records: List[Dict] = []
    seen = set()
    for r in all_rows:
        raw_sym = r.get("symbol", "").strip()
        if not raw_sym:
            continue
        yf_sym = normalize_yf_ticker(raw_sym)
        name = r.get("name", "").strip()
        if (
            raw_sym in DUPLICATE_SHARE_CLASS_SKIP
            or yf_sym in DUPLICATE_SHARE_CLASS_SKIP
            or "Preferred Stock" in name
            or "Depositary Shares" in name
        ):
            continue
        if yf_sym in seen:
            continue
        seen.add(yf_sym)

        records.append(
            {
                "rank": len(records) + 1,
                "ticker": yf_sym,
                "raw_symbol": raw_sym,
                "exchange": r["_exchange"],
                "company_name": name,
                "market_cap": r["_mcap"],
                "last_sale": r.get("lastsale", ""),
            }
        )
        if len(records) >= 200:
            break

    return pd.DataFrame(records)


def download_yf_1h_recent(ticker: str) -> pd.DataFrame:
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

    dt_col = "Datetime" if "Datetime" in df.columns else ("Date" if "Date" in df.columns else df.columns[0])
    df = df.rename(
        columns={
            dt_col: "datetime",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    dt_ser = pd.to_datetime(df["datetime"])
    if dt_ser.dt.tz is not None:
        dt_ser = dt_ser.dt.tz_convert("UTC").dt.tz_localize(None)
    df["datetime"] = dt_ser.dt.strftime("%Y-%m-%d %H:%M:%S")
    df["ticker"] = ticker

    keep = ["datetime", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    for c in keep:
        if c not in df.columns:
            df[c] = df["close"] if c == "adj_close" else 0
    return df[keep].drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)


def run_phase1() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TICKERS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Phase 1: 获取全美股市值前 200 独立公司 & 下载近 730 天 1h 数据 ===")
    df_meta = fetch_us_top200()
    df_meta.to_csv(META_PATH, index=False, encoding="utf-8-sig")
    print(f"已保存前 200 市值清单: {META_PATH} (共 {len(df_meta)} 只)")

    # 若之前已有 top20_1h 的单股文件且满 10 年，直接复用，加速初始化
    old_h1_dir = PROJECT_ROOT / "data" / "top20_1h" / "tickers"

    for idx, row in df_meta.iterrows():
        ticker = row["ticker"]
        out_file = TICKERS_DIR / f"{ticker}_1h.csv"
        if out_file.exists() and out_file.stat().st_size > 1000:
            continue

        old_file = old_h1_dir / f"{ticker}_1h.csv"
        if old_file.exists():
            df_old = pd.read_csv(old_file)
            if not df_old.empty:
                df_old.to_csv(out_file, index=False)
                print(f"  [{idx+1}/200] {ticker}: 复用已有 1h 数据 ({len(df_old)} 行, {df_old['datetime'].iloc[0][:10]} ~ {df_old['datetime'].iloc[-1][:10]})")
                continue

        df_t = download_yf_1h_recent(ticker)
        if not df_t.empty:
            df_t.to_csv(out_file, index=False)
            print(f"  [{idx+1}/200] {ticker}: yfinance 下载近730天成功 ({len(df_t)} 行)")
        else:
            print(f"  [{idx+1}/200] {ticker}: yfinance 未返回数据")
        time.sleep(0.08)

    return df_meta


def fetch_ib_1h_before(
    ib: IB,
    ticker: str,
    before_dt_str: str,
    target_start: str,
    pace_sleep: float,
) -> pd.DataFrame:
    contract = Stock(to_ib_symbol(ticker), "SMART", "USD")
    try:
        qualified = ib.qualifyContracts(contract)
        if qualified:
            contract = qualified[0]
    except Exception:
        return pd.DataFrame()

    all_rows: List[Dict] = []
    end_dt = pd.to_datetime(before_dt_str).tz_localize("UTC")
    target_dt = pd.to_datetime(target_start).tz_localize("UTC")

    empty_streak = 0
    for _ in range(9):
        if end_dt <= target_dt:
            break
        end_str = end_dt.tz_convert("US/Eastern").strftime("%Y%m%d %H:%M:%S US/Eastern")

        bars = []
        for attempt in range(2):
            try:
                bars = ib.reqHistoricalData(
                    contract,
                    endDateTime=end_str,
                    durationStr="1 Y",
                    barSizeSetting="1 hour",
                    whatToShow="TRADES",
                    useRTH=True,
                    formatDate=1,
                    timeout=25,
                )
                break
            except Exception:
                time.sleep(10.0)

        time.sleep(pace_sleep)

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
                dt_utc = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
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


def run_phase2(df_meta: pd.DataFrame, ib_port: int, pace_sleep: float):
    print(f"\n=== Phase 2: 通过 IB Gateway (127.0.0.1:{ib_port}) 补齐 10 年 (2016-12-08 ~ 2024-01-10) 1h 历史数据 ===")
    ib = IB()
    ib.connect("127.0.0.1", ib_port, clientId=66, timeout=20)
    print(f"IB 连接成功！账户: {ib.managedAccounts()}")

    try:
        tickers = df_meta["ticker"].tolist()
        for idx, ticker in enumerate(tickers, start=1):
            h1_path = TICKERS_DIR / f"{ticker}_1h.csv"
            df_existing = pd.read_csv(h1_path) if h1_path.exists() else pd.DataFrame()
            earliest_1h = str(df_existing["datetime"].min())[:10] if not df_existing.empty else "2026-12-08"

            # 若已经覆盖至 2017-02-01 或更早，或为已知2020年后上市新股且已到底，跳过
            known_ipo_done = {"PLTR": "2020-10-05", "SPCX": "2026-06-15", "ANT": "2026-11-25", "SKHY": "2026-07-15"}
            if pd.to_datetime(earliest_1h) <= pd.Timestamp("2017-02-01") or (
                ticker in known_ipo_done and pd.to_datetime(earliest_1h) <= pd.Timestamp(known_ipo_done[ticker])
            ):
                print(f"  [{idx}/200] {ticker}: 已覆盖至 {earliest_1h} ({len(df_existing)} 行), 跳过")
                continue

            # 若是 2025/2026 年才上市的新股（日线行很少且 1h 已到上市首日），这里同样尝试一次，无数据即跳过
            print(f"  [{idx}/200] {ticker}: 从 {earliest_1h} 向前补齐至 {TARGET_START_DATE} ...", end="", flush=True)
            df_back = fetch_ib_1h_before(ib, ticker, f"{earliest_1h} 00:00:00", TARGET_START_DATE, pace_sleep)
            if not df_back.empty:
                df_merged = pd.concat([df_back, df_existing], ignore_index=True)
                df_merged = df_merged.drop_duplicates(subset=["datetime"], keep="last").sort_values("datetime").reset_index(drop=True)
                df_merged.to_csv(h1_path, index=False)
                print(f" 完成 (+{len(df_back)} 行, 共 {len(df_merged)} 行, {df_merged['datetime'].iloc[0][:10]} ~ {df_merged['datetime'].iloc[-1][:10]})")
            else:
                print(" 未获取到更早数据")
    finally:
        if ib.isConnected():
            ib.disconnect()
        print("已断开 IB 连接。")

    # 汇总合并总表
    frames = []
    for ticker in df_meta["ticker"].tolist():
        p = TICKERS_DIR / f"{ticker}_1h.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if frames:
        df_all = pd.concat(frames, ignore_index=True)
        df_all.to_csv(COMBINED_PATH, index=False)
        print(f"已保存前 200 市值 10 年 1h 汇总总表: {COMBINED_PATH} ({len(df_all)} 行)")


def main():
    parser = argparse.ArgumentParser(description="拉取美股市值前200股票10年1小时线数据")
    parser.add_argument("--phase1-only", action="store_true", help="仅运行 Phase 1（前200名单 + 近730天 1h 数据）")
    parser.add_argument("--ib-port", type=int, default=4002, help="IB 端口（默认 4002）")
    parser.add_argument("--pace-sleep", type=float, default=2.0, help="每次 IB 请求后间隔秒数（默认 2.0s，防限流可调至 10.0s）")
    args = parser.parse_args()

    df_meta = run_phase1()
    if not args.phase1_only:
        run_phase2(df_meta, args.ib_port, args.pace_sleep)


if __name__ == "__main__":
    main()
