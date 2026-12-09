#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载美股市值前 500 独立公司（NASDAQ + NYSE）近 20 年日线（1d）交易数据。

数据源：
- 市值排名：NASDAQ 官方 Screener API（合并 NASDAQ + NYSE，过滤优先股与重复股份类别）
- 20 年日线交易数据：Yahoo Finance (yfinance)

输出目录：data/top500_20y_daily/
"""

import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "top500_20y_daily"
TICKERS_DIR = OUT_DIR / "tickers"
META_PATH = OUT_DIR / "metadata_top500.csv"
COMBINED_PATH = OUT_DIR / "top500_combined_20y_daily.csv"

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


def normalize_yf_ticker(symbol: str) -> str:
    return symbol.strip().replace("/", "-").replace(".", "-")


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


def fetch_us_top500() -> pd.DataFrame:
    all_rows: List[Dict] = []
    for exch in ("nasdaq", "nyse"):
        url = f"https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=400&exchange={exch}"
        resp = requests.get(url, headers=HEADERS, timeout=25)
        resp.raise_for_status()
        rows = resp.json()["data"]["table"]["rows"]
        for r in rows:
            r["_exchange"] = exch.upper()
            r["_mcap"] = parse_market_cap(r.get("marketCap"))
            all_rows.append(r)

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
        if len(records) >= 500:
            break

    return pd.DataFrame(records)


def download_20y_daily(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval="1d",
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

    df = df.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["ticker"] = ticker
    keep = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    for c in keep:
        if c not in df.columns:
            df[c] = df["close"] if c == "adj_close" else 0
    return df[keep].drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TICKERS_DIR.mkdir(parents=True, exist_ok=True)

    today = datetime.now()
    try:
        start_dt = today.replace(year=today.year - 20)
    except ValueError:
        start_dt = today.replace(year=today.year - 20, day=28)

    start_date = start_dt.strftime("%Y-%m-%d")
    end_date = (today + timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"=== 下载美股市值前 500 股票 20 年日线数据 ({start_date} ~ {today.strftime('%Y-%m-%d')}) ===")
    df_meta = fetch_us_top500()
    df_meta.to_csv(META_PATH, index=False, encoding="utf-8-sig")
    print(f"已保存前 500 市值清单: {META_PATH} (共 {len(df_meta)} 只)")

    frames: List[pd.DataFrame] = []
    failed: List[str] = []

    for idx, row in df_meta.iterrows():
        ticker = row["ticker"]
        out_file = TICKERS_DIR / f"{ticker}.csv"
        if out_file.exists() and out_file.stat().st_size > 500:
            df_t = pd.read_csv(out_file)
            frames.append(df_t)
            continue

        df_t = download_20y_daily(ticker, start_date, end_date)
        if df_t.empty:
            failed.append(ticker)
            print(f"  [{idx+1}/500] {ticker}: 失败（数据为空）")
        else:
            df_t.to_csv(out_file, index=False)
            frames.append(df_t)
            if (idx + 1) % 25 == 0 or idx < 5:
                print(f"  [{idx+1}/500] {ticker}: 成功 ({len(df_t)} 行, {df_t['date'].iloc[0]} ~ {df_t['date'].iloc[-1]})")
        time.sleep(0.06)

    if frames:
        df_all = pd.concat(frames, ignore_index=True)
        df_all.to_csv(COMBINED_PATH, index=False)
        print(f"\n已保存前 500 市值 20 年日线汇总表: {COMBINED_PATH} ({len(df_all)} 行)")
    if failed:
        print(f"未获取到数据的标的 ({len(failed)} 只): {failed}")


if __name__ == "__main__":
    main()
