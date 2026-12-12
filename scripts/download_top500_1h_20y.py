#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载美股市值前 500 独立公司（NASDAQ + NYSE）的 20 年 1 小时线（1h）交易数据。

特点：
- 天然断点续传：自动复用 data/top200_1h/tickers/ 已有数据，跳过已覆盖至 2007-02-01 的标的。
- Phase 1: 确保 500 只股票清单与近 730 天 1h 数据就绪（yfinance）。
- Phase 2: 通过本地 IB Gateway (127.0.0.1:4002) 分段向前补齐至 2006-12-09，每只完成立即落盘。
- 断点续跑：进度写入 progress_state.json，进程被看门狗杀掉后从断点继续，并记住卡死标的。
- 交易所回退：SMART 路由拿不到旧交易所数据时，依次尝试 NYSE / NASDAQ。
"""

import argparse
import json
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
STATE_PATH = OUT_DIR / "progress_state.json"  # 断点续跑 + 卡死失败记忆

TARGET_START_DATE = "2006-12-09"
COVERED_BEFORE = pd.Timestamp("2007-02-01")  # 早于此日期即认为已补齐
MAX_FAIL_BEFORE_SKIP = 2  # 同一标的累计失败达该次数后，本轮直接跳过
EXCHANGE_FALLBACKS = ("SMART", "NYSE", "NASDAQ")  # 历史交易所变更时的回退顺序
MIN_BARS_OK = 500  # 少于该根数视为交易所不匹配，继续换下一个交易所
MAX_SECONDS_PER_TICKER = 480  # 单只标的总耗时上限（含换交易所），超时即带已有数据落盘
REQ_TIMEOUT = 30  # 单次历史数据请求超时秒数
REQ_ATTEMPTS = 1  # 单次请求尝试次数（1 = 超时即放弃本轮）
MAX_EMPTY_STREAK = 2  # 连续空数据轮数上限，达到即停止向前翻页


def to_ib_symbol(yf_ticker: str) -> str:
    return yf_ticker.replace("-", " ")


def load_state() -> Dict:
    """读取断点状态；文件不存在或损坏时返回干净状态。"""
    state: Dict = {"last_index": 0, "inflight": None, "fail": {}}
    if not STATE_PATH.exists():
        return state
    try:
        state.update(json.loads(STATE_PATH.read_text()))
    except Exception:
        return {"last_index": 0, "inflight": None, "fail": {}}
    state.setdefault("last_index", 0)
    state.setdefault("inflight", None)
    state.setdefault("fail", {})
    return state


def save_state(state: Dict):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def attribute_last_crash(state: Dict):
    """上次进程被看门狗杀掉时 inflight 没清空，据此判定该标的卡死并累加失败次数。"""
    stuck = state.get("inflight")
    if not stuck:
        return
    state["fail"][stuck] = state["fail"].get(stuck, 0) + 1
    state["inflight"] = None
    save_state(state)
    print(f"  [断点] 上次卡死在 {stuck}，失败计数 -> {state['fail'][stuck]}")


def build_scan_order(tickers: List[str], state: Dict) -> List[tuple]:
    """先扫断点之后的新标的，再回补断点之前未完成的，避免每次从头重扫。"""
    start = int(state.get("last_index", 0) or 0)
    indexed = list(enumerate(tickers, start=1))
    return [item for item in indexed if item[0] > start] + [item for item in indexed if item[0] <= start]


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


def qualify_any(ib: IB, ticker: str, exchange: str):
    """按指定交易所限定合约，失败返回 None。"""
    try:
        qualified = ib.qualifyContracts(Stock(to_ib_symbol(ticker), exchange, "USD"))
        return qualified[0] if qualified else None
    except Exception:
        return None


def fetch_bars_chunked(ib: IB, contract, ticker: str, before_dt_str: str, target_start: str,
                       pace_sleep: float, deadline: float) -> pd.DataFrame:
    """从 before_dt_str 起按 2 年一段向前翻页，直到 target_start 或时间预算耗尽。"""
    all_rows: List[Dict] = []
    end_dt = pd.to_datetime(before_dt_str).tz_localize("UTC")
    target_dt = pd.to_datetime(target_start).tz_localize("UTC")

    empty_streak = 0
    for _ in range(22):
        if end_dt <= target_dt:
            break
        if time.time() > deadline:
            print(f" [单只预算 {MAX_SECONDS_PER_TICKER}s 用尽]", end="")
            break
        end_str = end_dt.tz_convert("US/Eastern").strftime("%Y%m%d %H:%M:%S US/Eastern")
        bars = []
        for attempt in range(REQ_ATTEMPTS):
            try:
                bars = ib.reqHistoricalData(
                    contract,
                    endDateTime=end_str,
                    durationStr="2 Y",
                    barSizeSetting="1 hour",
                    whatToShow="TRADES",
                    useRTH=True,
                    formatDate=1,
                    timeout=REQ_TIMEOUT,
                )
                break
            except Exception:
                if attempt < REQ_ATTEMPTS - 1:
                    time.sleep(5.0)
        time.sleep(effective_pace(pace_sleep))

        if not bars:
            empty_streak += 1
            if empty_streak >= MAX_EMPTY_STREAK:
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


def fetch_ib_1h_before(ib: IB, ticker: str, before_dt_str: str, target_start: str, pace_sleep: float) -> pd.DataFrame:
    """依次尝试 SMART / NYSE / NASDAQ，取数据最全的结果，整体受单只时间预算约束。

    历史交易所变更（如 MAR 从 NYSE 转到 NASDAQ）会让 SMART 路由只返回近年数据，
    因此数据量不足时继续换交易所重试。
    """
    best = pd.DataFrame()
    deadline = time.time() + MAX_SECONDS_PER_TICKER
    for exchange in EXCHANGE_FALLBACKS:
        if time.time() > deadline:
            print(" [预算耗尽，停止换交易所]", end="")
            break
        contract = qualify_any(ib, ticker, exchange)
        if contract is None:
            continue
        df = fetch_bars_chunked(ib, contract, ticker, before_dt_str, target_start, pace_sleep, deadline)
        if len(df) > len(best):
            best = df
        if len(best) >= MIN_BARS_OK:
            break
    return best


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
    """返回各交易所里最早可用的 K 线日期（YYYY-MM-DD），全部失败返回 None。"""
    heads: List[str] = []
    for exchange in EXCHANGE_FALLBACKS:
        contract = qualify_any(ib, ticker, exchange)
        if contract is None:
            continue
        for _ in range(2):
            try:
                ts = ib.reqHeadTimeStamp(contract, whatToShow="TRADES", useRTH=True, formatDate=2)
                if ts:
                    heads.append(str(pd.Timestamp(ts))[:10])
                    break
            except Exception:
                time.sleep(5.0)
    return min(heads) if heads else None


def run_phase2(df_meta: pd.DataFrame, ib_port: int, pace_sleep: float):
    print(f"\n=== Phase 2: 通过 IB Gateway (127.0.0.1:{ib_port}) 补齐前 500 股票 20 年 (2006-12-09~) 1h 数据 ===")
    ib = IB()
    connect_ib_readonly(ib, ib_port, client_id=77)
    print(f"IB 连接成功！账户: {ib.managedAccounts()}")

    skipped_late = set()
    if SKIP_PATH.exists():
        skipped_late = {ln.strip() for ln in SKIP_PATH.read_text().splitlines() if ln.strip()}

    state = load_state()
    attribute_last_crash(state)

    try:
        tickers = df_meta["ticker"].tolist()
        for idx, ticker in build_scan_order(tickers, state):
            h1_path = TICKERS_DIR / f"{ticker}_1h.csv"
            df_existing = pd.read_csv(h1_path) if h1_path.exists() else pd.DataFrame()
            earliest_1h = str(df_existing["datetime"].min())[:10] if not df_existing.empty else "2026-12-08"

            if pd.to_datetime(earliest_1h) <= COVERED_BEFORE:
                print(f"  [{idx}/500] {ticker}: 已覆盖至 {earliest_1h} ({len(df_existing)} 行), 跳过")
                continue

            if ticker in skipped_late:
                print(f"  [{idx}/500] {ticker}: 上市晚无可补数据，已记录跳过 (最早 {earliest_1h})")
                continue

            fail_n = int(state["fail"].get(ticker, 0))
            if fail_n >= MAX_FAIL_BEFORE_SKIP:
                print(f"  [{idx}/500] {ticker}: 已连续失败 {fail_n} 次，本轮跳过（删 {STATE_PATH.name} 可重置）")
                continue

            print(f"  [{idx}/500] {ticker}: 从 {earliest_1h} 向前补齐至 {TARGET_START_DATE} ...", end="", flush=True)
            if idx > 1 and idx % 10 == 0:
                print(" [定期重连]", end="", flush=True)
                connect_ib_readonly(ib, ib_port, client_id=77)
            if not ib.isConnected():
                print(" [IB断线重连中]", end="", flush=True)
                connect_ib_readonly(ib, ib_port, client_id=77)

            # 处理前先落盘 inflight，进程若被看门狗杀掉，下次启动即可归因到这只标的
            state["inflight"] = ticker
            save_state(state)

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

            # 收尾：更新失败记忆与断点
            state["inflight"] = None
            if df_back.empty:
                state["fail"][ticker] = fail_n + 1
            else:
                state["fail"].pop(ticker, None)
            state["last_index"] = idx
            save_state(state)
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
