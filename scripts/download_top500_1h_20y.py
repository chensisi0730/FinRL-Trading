#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载美股市值前 500 独立公司（NASDAQ + NYSE）的 20 年 1 小时线（1h）交易数据。

特点：
- 天然断点续传：自动复用 data/top200_1h/tickers/ 已有数据，跳过已覆盖至 2007-02-01 的标的。
- Phase 1: 确保 500 只股票清单与近 730 天 1h 数据就绪（yfinance）。
- Phase 2: 通过本地 IB Gateway (127.0.0.1:4002) 分段向前补齐至 2006-12-09，每只完成立即落盘。
"""

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf
from ib_insync import IB, Stock


PROJECT_ROOT = Path(__file__).resolve().parent.parent
META_500_PATH = PROJECT_ROOT / "data" / "top500_20y_daily" / "metadata_top500.csv"
OLD_200_DIR = PROJECT_ROOT / "data" / "top200_1h" / "tickers"
OUT_DIR = PROJECT_ROOT / "data" / "top500_20y_1h"
TICKERS_DIR = OUT_DIR / "tickers"
COMBINED_PATH = OUT_DIR / "top500_combined_1h_20y.csv"
SKIP_PATH = OUT_DIR / "skip_no_earlier.txt"  # 上市晚、确认补不到更早数据的标的

TARGET_START_DATE = "2006-12-09"


def to_ib_symbol(yf_ticker: str) -> str:
    return yf_ticker.replace("-", " ")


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


def run_phase1(df_meta: pd.DataFrame):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TICKERS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 1: 准备前 500 股票近 730 天 1h 数据（自动复用 top200_1h 已有数据） ===")
    for idx, row in df_meta.iterrows():
        ticker = row["ticker"]
        out_file = TICKERS_DIR / f"{ticker}_1h.csv"
        if out_file.exists() and out_file.stat().st_size > 1000:
            continue
        old_file = OLD_200_DIR / f"{ticker}_1h.csv"
        if old_file.exists() and old_file.stat().st_size > 1000:
            pd.read_csv(old_file).to_csv(out_file, index=False)
            continue
        df_t = download_yf_1h_recent(ticker)
        if not df_t.empty:
            df_t.to_csv(out_file, index=False)
        if (idx + 1) % 50 == 0:
            print(f"  Phase 1 进度: [{idx+1}/500]")
        time.sleep(0.06)
    print("Phase 1 完成！")


def effective_pace(base: float) -> float:
    """美东开盘后 2 小时内数据农场最拥堵，节流自动降到 10 秒，其余时段用基础值。"""
    et = pd.Timestamp.now(tz="UTC").tz_convert("US/Eastern")
    if et.weekday() < 5:
        open_t = et.normalize() + pd.Timedelta(hours=9, minutes=30)
        if open_t <= et < open_t + pd.Timedelta(hours=2):
            return max(base, 10.0)
    return base


def fetch_ib_1h_before(ib: IB, ticker: str, before_dt_str: str, target_start: str, pace_sleep: float) -> pd.DataFrame:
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
    for _ in range(22):
        if end_dt <= target_dt:
            break
        end_str = end_dt.tz_convert("US/Eastern").strftime("%Y%m%d %H:%M:%S US/Eastern")
        bars = []
        for _attempt in range(2):
            try:
                bars = ib.reqHistoricalData(
                    contract,
                    endDateTime=end_str,
                    durationStr="2 Y",
                    barSizeSetting="1 hour",
                    whatToShow="TRADES",
                    useRTH=True,
                    formatDate=1,
                    timeout=60,
                )
                break
            except Exception:
                time.sleep(10.0)
        time.sleep(effective_pace(pace_sleep))

        if not bars:
            empty_streak += 1
            if empty_streak >= 3:
                break
            end_dt = end_dt - pd.DateOffset(years=2)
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


def connect_ib_readonly(ib: IB, ib_port: int, client_id: int = 77):
    for attempt in range(5):
        try:
            if ib.isConnected():
                ib.disconnect()
            ib.connect("127.0.0.1", ib_port, clientId=client_id, timeout=30, readonly=True)
            return
        except Exception as exc:
            print(f"IB 连接失败 (第{attempt+1}次): {exc}，5秒后重试...")
            time.sleep(5.0)
    raise RuntimeError("连续 5 次连接 IB Gateway 失败")


def mark_skip(ticker: str):
    with SKIP_PATH.open("a") as f:
        f.write(f"{ticker}\n")


def get_head_date(ib: IB, ticker: str) -> Optional[str]:
    """查询 IB 提供的最早可用 K 线日期（YYYY-MM-DD），失败返回 None。"""
    contract = Stock(to_ib_symbol(ticker), "SMART", "USD")
    try:
        qualified = ib.qualifyContracts(contract)
        if qualified:
            contract = qualified[0]
    except Exception:
        return None
    for _ in range(2):
        try:
            ts = ib.reqHeadTimeStamp(contract, whatToShow="TRADES", useRTH=True, formatDate=2)
            if ts:
                return str(pd.Timestamp(ts))[:10]
        except Exception:
            time.sleep(5.0)
    return None


def run_phase2(df_meta: pd.DataFrame, ib_port: int, pace_sleep: float):
    print(f"\n=== Phase 2: 通过 IB Gateway (127.0.0.1:{ib_port}) 补齐前 500 股票 20 年 (2006-12-09~) 1h 数据 ===")
    ib = IB()
    connect_ib_readonly(ib, ib_port, client_id=77)
    print(f"IB 连接成功！账户: {ib.managedAccounts()}")

    skipped_late = set()
    if SKIP_PATH.exists():
        skipped_late = {ln.strip() for ln in SKIP_PATH.read_text().splitlines() if ln.strip()}

    try:
        tickers = df_meta["ticker"].tolist()
        for idx, ticker in enumerate(tickers, start=1):
            h1_path = TICKERS_DIR / f"{ticker}_1h.csv"
            df_existing = pd.read_csv(h1_path) if h1_path.exists() else pd.DataFrame()
            earliest_1h = str(df_existing["datetime"].min())[:10] if not df_existing.empty else "2026-12-08"

            if pd.to_datetime(earliest_1h) <= pd.Timestamp("2007-02-01"):
                print(f"  [{idx}/500] {ticker}: 已覆盖至 {earliest_1h} ({len(df_existing)} 行), 跳过")
                continue

            if ticker in skipped_late:
                print(f"  [{idx}/500] {ticker}: 上市晚无可补数据，已记录跳过 (最早 {earliest_1h})")
                continue

            print(f"  [{idx}/500] {ticker}: 从 {earliest_1h} 向前补齐至 {TARGET_START_DATE} ...", end="", flush=True)
            if idx > 1 and idx % 10 == 0:
                print(" [定期重连]", end="", flush=True)
                connect_ib_readonly(ib, ib_port, client_id=77)
            if not ib.isConnected():
                print(" [IB断线重连中]", end="", flush=True)
                connect_ib_readonly(ib, ib_port, client_id=77)
            df_back = fetch_ib_1h_before(ib, ticker, f"{earliest_1h} 00:00:00", TARGET_START_DATE, pace_sleep)
            if not df_back.empty:
                df_merged = pd.concat([df_back, df_existing], ignore_index=True)
                df_merged = df_merged.drop_duplicates(subset=["datetime"], keep="last").sort_values("datetime").reset_index(drop=True)
                df_merged.to_csv(h1_path, index=False)
                print(f" 完成 (+{len(df_back)} 行, 共 {len(df_merged)} 行, {df_merged['datetime'].iloc[0][:10]} ~ {df_merged['datetime'].iloc[-1][:10]})")
            else:
                # 用 IB 的最早可用时间二次确认，避免把网络瞬时无数据误判为“上市晚”
                head = get_head_date(ib, ticker)
                if head and head > "2007-02-01":
                    mark_skip(ticker)
                    print(f" 未获取到更早数据（IB 最早仅 {head}，已记录跳过）")
                else:
                    print(" 未获取到更早数据")
    finally:
        if ib.isConnected():
            ib.disconnect()
        print("已断开 IB 连接。")

    frames = [pd.read_csv(TICKERS_DIR / f"{t}_1h.csv") for t in df_meta["ticker"].tolist() if (TICKERS_DIR / f"{t}_1h.csv").exists()]
    if frames:
        df_all = pd.concat(frames, ignore_index=True)
        df_all.to_csv(COMBINED_PATH, index=False)
        print(f"已保存前 500 市值 20 年 1h 汇总总表: {COMBINED_PATH} ({len(df_all)} 行)")


def main():
    parser = argparse.ArgumentParser(description="下载美股市值前500股票20年1小时线数据")
    parser.add_argument("--ib-port", type=int, default=4002, help="IB 端口（默认 4002）")
    parser.add_argument("--pace-sleep", type=float, default=8.0, help="每次 IB 请求间隔秒数（默认 8.0s）")
    args = parser.parse_args()

    df_meta = pd.read_csv(META_500_PATH)
    run_phase1(df_meta)
    run_phase2(df_meta, args.ib_port, args.pace_sleep)


if __name__ == "__main__":
    main()
