#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载纳斯达克（NASDAQ）、纽交所（NYSE）、道琼斯（DJIA）前20市值股票的10年日线交易数据。

数据源：
- NASDAQ / NYSE 市值排名：NASDAQ 官方 Screener API（按公司去重，保留主交易代码）
- DJIA 成分股列表：Slickcharts，并结合 NASDAQ Screener / Yahoo Finance 市值排序取前20
- 10年日线交易数据：Yahoo Finance (yfinance)

输出目录：data/top20_10y/
"""

import os
import sys
import time
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "top20_10y"
TICKERS_DIR = OUTPUT_DIR / "tickers"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

# 多类别股份去重规则：同一家公司只保留一个主代表代码
DUPLICATE_SHARE_CLASS_SKIP = {
    "GOOG": "GOOGL",   # Alphabet 保留 GOOGL
    "GOOGM": "GOOGL",  # Alphabet 优先股存托股份
    "GOOGN": "GOOGL",  # Alphabet 优先股存托股份
    "BRK/A": "BRK/B",  # Berkshire Hathaway 保留流动性更好的 BRK-B
    "BRK-A": "BRK-B",
    "FOX": "FOXA",
    "NWS": "NWSA",
}


def normalize_yf_ticker(symbol: str) -> str:
    """将交易所代码格式转换为 Yahoo Finance 代码格式（如 BRK/B -> BRK-B）。"""
    return symbol.strip().replace("/", "-").replace(".", "-")


def parse_market_cap(val) -> float:
    """将市值字符串转换为浮点数（美元）。"""
    if val is None or val == "":
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).replace("$", "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return 0.0


def fetch_exchange_top20(exchange: str) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    从 NASDAQ 官方 Screener API 获取指定交易所（nasdaq 或 nyse）市值前20公司。
    同时返回该交易所前100只股票的市值映射，供 DJIA 排序使用。
    """
    url = (
        f"https://api.nasdaq.com/api/screener/stocks"
        f"?tableonly=true&limit=100&exchange={exchange.lower()}"
    )
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    rows = resp.json()["data"]["table"]["rows"]

    mcap_map: Dict[str, float] = {}
    records: List[Dict] = []
    seen_yf_tickers = set()

    for row in rows:
        raw_sym = row.get("symbol", "").strip()
        if not raw_sym:
            continue
        mcap = parse_market_cap(row.get("marketCap"))
        yf_sym = normalize_yf_ticker(raw_sym)
        if mcap > 0:
            mcap_map[yf_sym] = mcap

        # 跳过同一公司的次要/重复类别股份或优先股
        company_name = row.get("name", "").strip()
        if (
            raw_sym in DUPLICATE_SHARE_CLASS_SKIP
            or yf_sym in DUPLICATE_SHARE_CLASS_SKIP
            or "Preferred Stock" in company_name
        ):
            continue
        if yf_sym in seen_yf_tickers:
            continue

        seen_yf_tickers.add(yf_sym)
        if len(records) < 20:
            records.append(
                {
                    "market_index": exchange.upper(),
                    "rank": len(records) + 1,
                    "ticker": yf_sym,
                    "raw_symbol": raw_sym,
                    "company_name": row.get("name", "").strip(),
                    "market_cap": mcap,
                    "last_sale": row.get("lastsale", ""),
                    "sector": row.get("sector", ""),
                    "industry": row.get("industry", ""),
                }
            )

    return pd.DataFrame(records), mcap_map


def fetch_djia_top20(known_mcaps: Dict[str, float]) -> pd.DataFrame:
    """获取道琼斯工业平均指数（DJIA）30只成分股，并按市值排序取前20。"""
    url = "https://www.slickcharts.com/dowjones"
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    df_djia = tables[0]

    items: List[Dict] = []
    for _, row in df_djia.iterrows():
        raw_sym = str(row["Symbol"]).strip()
        yf_sym = normalize_yf_ticker(raw_sym)
        company = str(row["Company"]).strip()
        mcap = known_mcaps.get(yf_sym, 0.0)

        if mcap <= 0:
            try:
                tk = yf.Ticker(yf_sym)
                mcap = float(tk.fast_info.get("marketCap") or 0.0)
                if mcap <= 0:
                    mcap = float(tk.info.get("marketCap") or 0.0)
            except Exception as e:
                print(f"  [警告] 获取 {yf_sym} 市值失败: {e}")

        items.append(
            {
                "market_index": "DJIA",
                "ticker": yf_sym,
                "raw_symbol": raw_sym,
                "company_name": company,
                "market_cap": mcap,
                "last_sale": str(row.get("Price", "")),
                "sector": "",
                "industry": "",
            }
        )

    df_sorted = pd.DataFrame(items).sort_values("market_cap", ascending=False).head(20).reset_index(drop=True)
    df_sorted["rank"] = df_sorted.index + 1
    cols = [
        "market_index",
        "rank",
        "ticker",
        "raw_symbol",
        "company_name",
        "market_cap",
        "last_sale",
        "sector",
        "industry",
    ]
    return df_sorted[cols]


def download_ticker_10y(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """下载单只股票10年日线交易数据，返回标准化 DataFrame。"""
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
    # 兼容可能的多级列名
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    rename_map = {
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    df = df.rename(columns=rename_map)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["ticker"] = ticker

    keep_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    for col in keep_cols:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep_cols].sort_values("date").reset_index(drop=True)


def fetch_sp500_top20(known_mcaps: Dict[str, float]) -> pd.DataFrame:
    """获取标普500（S&P 500）成分股，按市值排序取前20独立公司。"""
    url = "https://www.slickcharts.com/sp500"
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    df_sp = tables[0]

    items: List[Dict] = []
    seen_yf_tickers = set()
    # 先扫描前40只按权重排名的成分股，结合总市值排序取前20
    for _, row in df_sp.head(40).iterrows():
        raw_sym = str(row["Symbol"]).strip()
        yf_sym = normalize_yf_ticker(raw_sym)
        if raw_sym in DUPLICATE_SHARE_CLASS_SKIP or yf_sym in DUPLICATE_SHARE_CLASS_SKIP:
            continue
        if yf_sym in seen_yf_tickers:
            continue
        seen_yf_tickers.add(yf_sym)

        company = str(row["Company"]).strip()
        mcap = known_mcaps.get(yf_sym, 0.0)
        if mcap <= 0:
            try:
                tk = yf.Ticker(yf_sym)
                mcap = float(tk.fast_info.get("marketCap") or 0.0)
                if mcap <= 0:
                    mcap = float(tk.info.get("marketCap") or 0.0)
            except Exception as e:
                print(f"  [警告] 获取 {yf_sym} 市值失败: {e}")

        items.append(
            {
                "market_index": "SP500",
                "ticker": yf_sym,
                "raw_symbol": raw_sym,
                "company_name": company,
                "market_cap": mcap,
                "last_sale": str(row.get("Price", "")),
                "sector": "",
                "industry": "",
            }
        )

    df_sorted = pd.DataFrame(items).sort_values("market_cap", ascending=False).head(20).reset_index(drop=True)
    df_sorted["rank"] = df_sorted.index + 1
    cols = [
        "market_index",
        "rank",
        "ticker",
        "raw_symbol",
        "company_name",
        "market_cap",
        "last_sale",
        "sector",
        "industry",
    ]
    return df_sorted[cols]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TICKERS_DIR.mkdir(parents=True, exist_ok=True)

    today = datetime.now()
    # 精确回溯10年（处理闰年2月29日）
    try:
        start_dt = today.replace(year=today.year - 10)
    except ValueError:
        start_dt = today.replace(year=today.year - 10, day=28)

    start_date = start_dt.strftime("%Y-%m-%d")
    # yfinance end 参数为开区间，加1天确保包含最新交易日
    end_date = (today + timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"数据时间范围: {start_date} 至 {today.strftime('%Y-%m-%d')}")
    print("1. 正在获取 NASDAQ 前20市值股票...")
    df_nasdaq, mcap_nasdaq = fetch_exchange_top20("nasdaq")

    print("2. 正在获取 NYSE 前20市值股票...")
    df_nyse, mcap_nyse = fetch_exchange_top20("nyse")

    known_mcaps = {**mcap_nasdaq, **mcap_nyse}
    print("3. 正在获取 DJIA（道琼斯）前20市值股票...")
    df_djia = fetch_djia_top20(known_mcaps)

    print("4. 正在获取 S&P 500（标普500）前20市值股票...")
    df_sp500 = fetch_sp500_top20(known_mcaps)

    df_meta = pd.concat([df_nasdaq, df_nyse, df_djia, df_sp500], ignore_index=True)
    meta_path = OUTPUT_DIR / "metadata_top20_summary.csv"
    df_meta.to_csv(meta_path, index=False, encoding="utf-8-sig")
    print(f"已保存股票元数据清单: {meta_path}")

    unique_tickers = sorted(df_meta["ticker"].unique().tolist())
    print(f"\n四大市场/指数前20共包含 {len(df_meta)} 条记录，去重后共 {len(unique_tickers)} 只独立股票。")
    print("5. 开始下载10年日线交易数据...")

    ticker_dfs: Dict[str, pd.DataFrame] = {}
    failed_tickers: List[str] = []

    for idx, ticker in enumerate(unique_tickers, start=1):
        print(f"  [{idx}/{len(unique_tickers)}] 下载 {ticker} ...", end="", flush=True)
        try:
            df_t = download_ticker_10y(ticker, start_date, end_date)
            if df_t.empty:
                print(" 失败（数据为空）")
                failed_tickers.append(ticker)
            else:
                ticker_path = TICKERS_DIR / f"{ticker}.csv"
                df_t.to_csv(ticker_path, index=False)
                ticker_dfs[ticker] = df_t
                print(f" 成功 ({len(df_t)} 行, {df_t['date'].iloc[0]} ~ {df_t['date'].iloc[-1]})")
        except Exception as exc:
            print(f" 异常: {exc}")
            failed_tickers.append(ticker)
        time.sleep(0.1)

    # 按市场/指数分别导出合并 CSV
    market_files = {
        "NASDAQ": ("nasdaq_top20_10y.csv", df_nasdaq["ticker"].tolist()),
        "NYSE": ("nyse_top20_10y.csv", df_nyse["ticker"].tolist()),
        "DJIA": ("djia_top20_10y.csv", df_djia["ticker"].tolist()),
        "SP500": ("sp500_top20_10y.csv", df_sp500["ticker"].tolist()),
    }

    for market_name, (filename, t_list) in market_files.items():
        frames = [ticker_dfs[t] for t in t_list if t in ticker_dfs]
        if frames:
            df_m = pd.concat(frames, ignore_index=True)
            out_path = OUTPUT_DIR / filename
            df_m.to_csv(out_path, index=False)
            print(f"已保存 {market_name} 合并数据: {out_path} ({len(df_m)} 行)")

    if ticker_dfs:
        df_all = pd.concat(ticker_dfs.values(), ignore_index=True)
        all_path = OUTPUT_DIR / "all_top20_combined_10y.csv"
        df_all.to_csv(all_path, index=False)
        print(f"已保存去重汇总数据: {all_path} ({len(df_all)} 行)")

    if failed_tickers:
        print(f"\n[警告] 以下股票下载失败: {failed_tickers}")
        sys.exit(1)
    else:
        print("\n全部股票10年交易数据下载完成！")


if __name__ == "__main__":
    main()
