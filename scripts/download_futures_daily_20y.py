#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载全球主流期货连续合约（continuous contract）的 20 年日线（1d）数据。

数据源：Yahoo Finance（yfinance），代码形如 ``ES=F`` 的连续主力合约。
用途：给 StockFormer 日线模型提供「市场状态」通道（macro / risk-on 环境），
      与 ``data/top500_20y_daily/`` 的股票日线在同一时间轴上联合训练。

关键说明（务必先读，否则回测结论会错）：
1. **Yahoo 的连续合约是「拼接但未复权」的**（spliced, NOT roll-adjusted）：
   每次换月（quarterly roll）都会出现几十点的人为跳空，这条跳空不是真实行情。
   因此禁止直接使用 close / adj_close 的价格水平做回归或排名，
   只应使用收益率、21/63 日动量（跳空被摊薄）或自行做比率回填（ratio back-adjust）。
   本脚本把 adj_close 直接置为 close，仅为与仓库其它数据表（data.py 读取 adj_close）
   保持列结构一致，**不代表已复权**。
2. **期货交易日历与股票不同**：期货周日晚开盘、节假日有电子盘，且没有收盘集合竞价，
   因此行数（约 6600 天）明显多于股票日线（约 5030 天）。下游必须
   ``reindex`` 到股票交易日历后再 ``ffill(limit=3)``，参考 ``src/stock_former/data.py``
   里 SPY 的处理方式。
3. **历史深度因品种而异**：ES/NQ/CL/GC 等主力品种可回溯到 2000 年（覆盖股票侧
   2006-12 起的全部区间，并多出约 6 年预热期）；RTY（2017）、微型合约 MES/MNQ/MYM/M2K
   （2019）、UB/TN/MGC（2010）、BZ（2007）、LBR（2022）上市较晚，历史不足 20 年，
   脚本会在 metadata 里标记 ``full_20y`` 字段。
4. MHG / MBT / MET 在 Yahoo 上只有 1 行无效数据，DA 返回 404，默认不下载。

输出目录：``data/futures_daily/``
  - ``tickers/{SYMBOL}.csv``     单品种，列：date,ticker,open,high,low,close,adj_close,volume
  - ``futures_daily_combined.csv`` 全品种汇总
  - ``metadata_futures_daily.csv`` 覆盖度与质量报告

用法：
  # 下载全部品种（默认 2000-01-01 起）
  /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py

  # 只下主力 8 个品种
  /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py --symbols ES,NQ,CL,GC,ZN,HG,SI,ZC

  # 指定区间 / 忽略已有文件全量重建 / 走本地代理
  /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py --start 2006-01-01
  /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py --fresh
  /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py --proxy http://127.0.0.1:7890
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "futures_daily"

DEFAULT_START = "2000-01-01"
# 行数下限：低于此值视为无效（Yahoo 对部分已退市/无流动性品种只返回 1 行）
MIN_VALID_ROWS = 100
# 判定「够 20 年」的阈值（交易日数量，20 年约 5030 个工作日）
FULL_20Y_MIN_ROWS = 4500

RETRY_TIMES = 3
RETRY_BACKOFF = (2.0, 5.0, 10.0)   # 每次重试前等待秒数，应对 Yahoo 429 限流
INTERVAL_SLEEP = 0.3               # 品种之间间隔，避免触发限流

COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]

# 期货品种定义：key 为品种代码（输出文件名用），yahoo 为 Yahoo 连续合约代码。
# first_year 为该品种在 Yahoo 上实测可得的最早年份（用于 metadata 参考，不参与下载逻辑）。
FUTURES: Dict[str, Dict] = {
    # ---- 股指 ----
    "ES":  {"yahoo": "ES=F",  "exchange": "CME",   "first_year": 2000, "name": "E-mini 标普500"},
    "NQ":  {"yahoo": "NQ=F",  "exchange": "CME",   "first_year": 2000, "name": "E-mini 纳斯达克100"},
    "YM":  {"yahoo": "YM=F",  "exchange": "CBOT",  "first_year": 2002, "name": "E-mini 道指"},
    "RTY": {"yahoo": "RTY=F", "exchange": "CME",   "first_year": 2017, "name": "E-mini 罗素2000"},
    # ---- 能源 ----
    "CL":  {"yahoo": "CL=F",  "exchange": "NYMEX", "first_year": 2000, "name": "WTI 原油"},
    "NG":  {"yahoo": "NG=F",  "exchange": "NYMEX", "first_year": 2000, "name": "天然气"},
    "RB":  {"yahoo": "RB=F",  "exchange": "NYMEX", "first_year": 2000, "name": "RBOB 汽油"},
    "HO":  {"yahoo": "HO=F",  "exchange": "NYMEX", "first_year": 2000, "name": "取暖油"},
    "BZ":  {"yahoo": "BZ=F",  "exchange": "NYMEX", "first_year": 2007, "name": "布伦特原油"},
    # ---- 贵金属 ----
    "GC":  {"yahoo": "GC=F",  "exchange": "COMEX", "first_year": 2000, "name": "黄金"},
    "SI":  {"yahoo": "SI=F",  "exchange": "COMEX", "first_year": 2000, "name": "白银"},
    "HG":  {"yahoo": "HG=F",  "exchange": "COMEX", "first_year": 2000, "name": "铜"},
    "PL":  {"yahoo": "PL=F",  "exchange": "NYMEX", "first_year": 1999, "name": "铂金"},
    # ---- 利率（国债）----
    "ZB":  {"yahoo": "ZB=F",  "exchange": "CBOT",  "first_year": 2000, "name": "30 年期美债"},
    "ZN":  {"yahoo": "ZN=F",  "exchange": "CBOT",  "first_year": 2000, "name": "10 年期美债"},
    "ZF":  {"yahoo": "ZF=F",  "exchange": "CBOT",  "first_year": 2000, "name": "5 年期美债"},
    "ZT":  {"yahoo": "ZT=F",  "exchange": "CBOT",  "first_year": 2000, "name": "2 年期美债"},
    "UB":  {"yahoo": "UB=F",  "exchange": "CBOT",  "first_year": 2010, "name": "超长期美债"},
    "TN":  {"yahoo": "TN=F",  "exchange": "CBOT",  "first_year": 2010, "name": "超 10 年期美债"},
    # ---- 农产品 ----
    "ZC":  {"yahoo": "ZC=F",  "exchange": "CBOT",  "first_year": 2000, "name": "玉米"},
    "ZS":  {"yahoo": "ZS=F",  "exchange": "CBOT",  "first_year": 2000, "name": "大豆"},
    "ZW":  {"yahoo": "ZW=F",  "exchange": "CBOT",  "first_year": 2000, "name": "小麦"},
    "ZM":  {"yahoo": "ZM=F",  "exchange": "CBOT",  "first_year": 2000, "name": "豆粕"},
    "KE":  {"yahoo": "KE=F",  "exchange": "CBOT",  "first_year": 2000, "name": "堪萨斯城小麦"},
    "ZO":  {"yahoo": "ZO=F",  "exchange": "CBOT",  "first_year": 1999, "name": "燕麦"},
    "LE":  {"yahoo": "LE=F",  "exchange": "CME",   "first_year": 2001, "name": "活牛"},
    "HE":  {"yahoo": "HE=F",  "exchange": "CME",   "first_year": 2000, "name": "瘦肉猪"},
    # ---- 微型股指（上市较晚，仅作补充）----
    "MES": {"yahoo": "MES=F", "exchange": "CME",   "first_year": 2019, "name": "微型 E-mini 标普500"},
    "MNQ": {"yahoo": "MNQ=F", "exchange": "CME",   "first_year": 2019, "name": "微型 E-mini 纳指100"},
    "MYM": {"yahoo": "MYM=F", "exchange": "CBOT",  "first_year": 2019, "name": "微型 E-mini 道指"},
    "M2K": {"yahoo": "M2K=F", "exchange": "CME",   "first_year": 2019, "name": "微型 E-mini 罗素2000"},
    "MGC": {"yahoo": "MGC=F", "exchange": "COMEX", "first_year": 2010, "name": "微型黄金"},
    # ---- 木材（流动性差，仅保留观察）----
    "LBR": {"yahoo": "LBR=F", "exchange": "CME",   "first_year": 2022, "name": "木材"},
}


def download_one(yahoo_symbol: str, start: str, end: str) -> pd.DataFrame:
    """下载单个连续合约的日线；失败时按退避策略重试，最终返回空表。"""
    import yfinance as yf

    for attempt in range(RETRY_TIMES):
        try:
            df = yf.download(
                yahoo_symbol,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                actions=False,
                progress=False,
                multi_level_index=False,
            )
            if df is not None and not df.empty:
                return df
        except Exception as exc:  # noqa: BLE001
            if attempt == RETRY_TIMES - 1:
                print(f"      重试耗尽: {type(exc).__name__}: {exc}")
        if attempt < RETRY_TIMES - 1:
            time.sleep(RETRY_BACKOFF[attempt])
    return pd.DataFrame()


def normalize_frame(raw: pd.DataFrame, code: str) -> pd.DataFrame:
    """把 yfinance 返回表统一成仓库标准列结构（与 top500_20y_daily 完全一致）。"""
    df = raw.reset_index()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.rename(
        columns={
            "Date": "date", "Open": "open", "High": "high",
            "Low": "low", "Close": "close", "Adj Close": "adj_close", "Volume": "volume",
        }
    )
    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            df[col] = 0.0

    # 期货连续合约在 Yahoo 上通常没有 Adj Close；此时用 close 占位（见文件头说明第 1 条）
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]

    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["ticker"] = code
    return (
        df[COLUMNS]
        .dropna(subset=["close"])
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Yahoo 期货连续合约 20 年日线下载器")
    parser.add_argument("--symbols", default=",".join(FUTURES),
                        help=f"期货代码，逗号分隔（默认全部 {len(FUTURES)} 个品种）")
    parser.add_argument("--start", default=DEFAULT_START,
                        help=f"起始日期 YYYY-MM-DD（默认 {DEFAULT_START}，早于股票 2006-12 起点以留预热期）")
    parser.add_argument("--end", default=None,
                        help="结束日期 YYYY-MM-DD（默认明天，确保包含今天）")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                        help=f"输出目录（默认 {DEFAULT_OUT_DIR}）")
    parser.add_argument("--fresh", action="store_true", help="忽略已有 CSV，全量重建")
    parser.add_argument("--proxy", default=None,
                        help="HTTP 代理，如 http://127.0.0.1:7890（Yahoo 直连 429 时使用）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印下载计划，不实际下载")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["http_proxy"] = args.proxy
        os.environ["https_proxy"] = args.proxy

    codes = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    invalid = [s for s in codes if s not in FUTURES]
    if invalid:
        raise SystemExit(f"未知期货代码: {invalid}\n可选: {list(FUTURES)}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    tickers_dir = out_dir / "tickers"

    end_date = args.end or (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

    print("=== 期货连续合约日线下载计划 ===")
    print(f"  品种({len(codes)}): {', '.join(codes)}")
    print(f"  区间: {args.start} ~ {end_date}")
    print(f"  输出: {out_dir}")
    if args.proxy:
        print(f"  代理: {args.proxy}")
    if args.dry_run:
        print("(dry-run：仅打印计划，未实际下载)")
        return

    tickers_dir.mkdir(parents=True, exist_ok=True)

    frames: List[pd.DataFrame] = []
    meta_rows: List[Dict] = []
    failed: List[str] = []

    for idx, code in enumerate(codes, start=1):
        spec = FUTURES[code]
        csv_path = tickers_dir / f"{code}.csv"

        # 断点续传：已有文件且行数达标则直接复用
        if not args.fresh and csv_path.exists() and csv_path.stat().st_size > 500:
            df = pd.read_csv(csv_path)
            if len(df) >= MIN_VALID_ROWS:
                frames.append(df)
                meta_rows.append(_build_meta(code, spec, df, source="cache"))
                print(f"  [{idx}/{len(codes)}] {code:4s} 已存在({len(df)} 行)，跳过")
                continue

        raw = download_one(spec["yahoo"], args.start, end_date)
        if raw.empty:
            failed.append(code)
            print(f"  [{idx}/{len(codes)}] {code:4s} 失败（Yahoo 无返回）")
            continue

        df = normalize_frame(raw, code)
        if len(df) < MIN_VALID_ROWS:
            failed.append(code)
            print(f"  [{idx}/{len(codes)}] {code:4s} 失败（仅 {len(df)} 行，疑似退市或无流动性）")
            continue

        df.to_csv(csv_path, index=False)
        frames.append(df)
        meta_rows.append(_build_meta(code, spec, df, source="yahoo"))
        print(
            f"  [{idx}/{len(codes)}] {code:4s} {len(df):5d} 行  "
            f"{df['date'].iloc[0]} ~ {df['date'].iloc[-1]}"
        )
        time.sleep(INTERVAL_SLEEP)

    if not frames:
        raise SystemExit("所有品种均下载失败，请检查网络或代理设置")

    df_all = pd.concat(frames, ignore_index=True)
    combined_path = out_dir / "futures_daily_combined.csv"
    df_all.to_csv(combined_path, index=False)

    df_meta = pd.DataFrame(meta_rows).sort_values("symbol").reset_index(drop=True)
    meta_path = out_dir / "metadata_futures_daily.csv"
    df_meta.to_csv(meta_path, index=False)

    print("\n=== 下载汇总 ===")
    full = df_meta[df_meta["full_20y"]]
    partial = df_meta[~df_meta["full_20y"]]
    print(f"  覆盖 20 年(≥{FULL_20Y_MIN_ROWS} 行): {len(full)} 个 → {', '.join(full['symbol'])}")
    if len(partial):
        print(f"  历史不足 20 年: {len(partial)} 个")
        for _, r in partial.iterrows():
            print(f"    {r['symbol']:4s} {r['rows']:5d} 行  {r['first_date']} ~ {r['last_date']}")
    print(f"\n  合并数据: {combined_path} ({len(df_all)} 行)")
    print(f"  元数据:   {meta_path}")
    if failed:
        print(f"  失败品种({len(failed)}): {failed}")
    print(
        "\n  提醒：Yahoo 连续合约未做换月复权（roll adjustment），换月日存在人为跳空。\n"
        "        下游请只用收益率 / 21、63 日动量，勿直接使用价格水平。"
    )


def _build_meta(code: str, spec: Dict, df: pd.DataFrame, source: str) -> Dict:
    """构造单品种覆盖度与质量元数据。"""
    return {
        "symbol": code,
        "name": spec["name"],
        "exchange": spec["exchange"],
        "yahoo_symbol": spec["yahoo"],
        "rows": len(df),
        "first_date": str(df["date"].iloc[0]),
        "last_date": str(df["date"].iloc[-1]),
        "full_20y": len(df) >= FULL_20Y_MIN_ROWS,
        "roll_adjusted": False,   # 明确标记：未复权
        "source": source,
    }


if __name__ == "__main__":
    main()
