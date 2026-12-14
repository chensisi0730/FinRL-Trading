#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从本地 IB Gateway 下载多品种期货的分钟线数据（支持 1m / 5m / 15m 等粒度），默认 5 分钟线回溯一年。

与 download_index_futures_1h.py 同一套「逐月合约拼接」架构，关键差异：
1. 5 分钟线单次请求上限约 1 个月（实测 1 M ≈ 5979 根），因此每个合约按 1 个月一段
   从到期日向前翻页，直到上一合约到期日（月度品种）或目标起始日。
2. 品种扩展到 16 个：股指（ES/NQ/YM/RTY）、能源（CL/NG）、金属（GC/SI/HG）、
   国债（ZB/ZN/ZF/ZT）、农产品（ZC/ZS/ZW）。外汇期货（6E/6J 等）模拟账户无
   合约定义，探测阶段自动跳过。
3. 注意：远月合约在非主力窗口没有 5 分钟数据（实测 ES 202612 合约在 2026-01 请求
   返回空），因此必须取「各合约自身临近到期」的窗口拼接，本脚本按合约链逐段处理，
   天然满足该约束。

用法：
  # 全部 16 品种，回溯一年（默认 RTH 常规时段）
  /Users/css/miniconda3/bin/python3 scripts/download_futures_5m.py

  # 只下载 ES / CL，含延长时段（ETH 近 24h）
  /Users/css/miniconda3/bin/python3 scripts/download_futures_5m.py --symbols ES,CL --eth

  # 忽略已有数据全量重建 / 仅打印计划
  /Users/css/miniconda3/bin/python3 scripts/download_futures_5m.py --fresh
  /Users/css/miniconda3/bin/python3 scripts/download_futures_5m.py --dry-run
"""

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from ib_insync import IB, Future

from download_index_futures_1h import IBErrorCollector


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.futures_roll_adjust import compute_ratio_back_adjusted_close
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "futures_5m"

IB_HOST = "127.0.0.1"
DEFAULT_IB_PORT = 4002
DEFAULT_CLIENT_ID = 96

PACING_SLEEP = 1.0        # 每次请求间隔（秒）；同时段还有 1h 下载在跑，略保守
CHUNK_DURATION = "1 M"    # 5 分钟线单次请求时长（实测上限即约 1 个月）
MAX_PAGES_PER_CONTRACT = 13
MAX_EMPTY_STREAK = 2
REQ_TIMEOUT = 60

# 粒度标签：输出文件命名用（futures_combined_5m.csv 等）
BAR_SIZE_LABELS = {
    "1 min": "1m", "2 mins": "2m", "3 mins": "3m", "5 mins": "5m",
    "15 mins": "15m", "30 mins": "30m", "1 hour": "1h",
}


def chunk_step_back(end: pd.Timestamp, chunk_duration: str) -> pd.Timestamp:
    """按单次请求时长回退翻页窗口起点（支持 S/D/W/M 单位）。"""
    amount_str, unit = chunk_duration.split()
    amount = int(amount_str)
    if unit == "M":
        return end - pd.DateOffset(months=amount)
    if unit == "W":
        return end - pd.Timedelta(weeks=amount)
    if unit == "D":
        return end - pd.Timedelta(days=amount)
    if unit == "S":
        return end - pd.Timedelta(seconds=amount)
    raise ValueError(f"不支持的请求时长单位: {chunk_duration}")


def chunk_days_estimate(chunk_duration: str) -> float:
    """估算单次请求时长的天数（M 按 30 天算），用于计算最大翻页数。"""
    amount_str, unit = chunk_duration.split()
    amount = int(amount_str)
    days_per_unit = {"S": 1 / 86400, "D": 1, "W": 7, "M": 30}
    if unit not in days_per_unit:
        raise ValueError(f"不支持的请求时长单位: {chunk_duration}")
    return amount * days_per_unit[unit]

COLUMNS = ["datetime", "ticker", "open", "high", "low", "close", "adj_close", "volume", "contract_month"]

# 期货品种定义（request_exchange 为真实清算所，历史请求必须用它，不能用路由交易所）
SYMBOLS: Dict[str, Dict] = {
    "ES": {"request_exchange": "CME", "name": "E-mini S&P 500"},
    "NQ": {"request_exchange": "CME", "name": "E-mini Nasdaq-100"},
    "YM": {"request_exchange": "CBOT", "name": "E-mini Dow ($5)"},
    "RTY": {"request_exchange": "CME", "name": "E-mini Russell 2000"},
    "CL": {"request_exchange": "NYMEX", "name": "WTI 原油"},
    "NG": {"request_exchange": "NYMEX", "name": "天然气"},
    "GC": {"request_exchange": "COMEX", "name": "黄金"},
    "SI": {"request_exchange": "COMEX", "name": "白银"},
    "HG": {"request_exchange": "COMEX", "name": "铜"},
    "ZB": {"request_exchange": "CBOT", "name": "30 年期国债"},
    "ZN": {"request_exchange": "CBOT", "name": "10 年期国债"},
    "ZF": {"request_exchange": "CBOT", "name": "5 年期国债"},
    "ZT": {"request_exchange": "CBOT", "name": "2 年期国债"},
    "ZC": {"request_exchange": "CBOT", "name": "玉米"},
    "ZS": {"request_exchange": "CBOT", "name": "大豆"},
    "ZW": {"request_exchange": "CBOT", "name": "小麦"},
    "MES": {"request_exchange": "CME", "name": "微型 E-mini 标普500"},
    "MNQ": {"request_exchange": "CME", "name": "微型 E-mini 纳指100"},
    "MYM": {"request_exchange": "CBOT", "name": "微型 E-mini 道指"},
    "M2K": {"request_exchange": "CME", "name": "微型 E-mini 罗素2000"},
    "ZM": {"request_exchange": "CBOT", "name": "豆粕"},
    "LE": {"request_exchange": "CME", "name": "活牛"},
    "HE": {"request_exchange": "CME", "name": "瘦肉猪"},
    "MGC": {"request_exchange": "COMEX", "name": "微型黄金"},
    "MBT": {"request_exchange": "CME", "name": "微型比特币"},
    "MET": {"request_exchange": "CME", "name": "微型以太坊"},
    "RB": {"request_exchange": "NYMEX", "name": "汽油"},
    "HO": {"request_exchange": "NYMEX", "name": "取暖油"},
    "BZ": {"request_exchange": "NYMEX", "name": "布伦特原油"},
    "UB": {"request_exchange": "CBOT", "name": "超长期国债"},
    "TN": {"request_exchange": "CBOT", "name": "超 10 年期国债"},
    "ZO": {"request_exchange": "CBOT", "name": "燕麦"},
    "KE": {"request_exchange": "CBOT", "name": "堪萨斯城小麦"},
    "DA": {"request_exchange": "CME", "name": "三类奶制品"},
    "LBR": {"request_exchange": "CME", "name": "木材"},
    "MHG": {"request_exchange": "COMEX", "name": "微型铜"},
}


def build_contract_chain(ib: IB, symbol: str, collector: IBErrorCollector) -> List[Tuple[object, object]]:
    """获取品种的完整合约链（含已到期），按到期日升序，强制回写真实清算所。"""
    exch = SYMBOLS[symbol]["request_exchange"]
    contracts = []
    # 空交易所查询最可靠；失败再用真实清算所兜底
    for query_exch in ("", exch):
        fut = Future(symbol, exchange=query_exch, currency="USD", includeExpired=True)
        try:
            details = ib.reqContractDetails(fut)
        except Exception:
            details = []
        time.sleep(PACING_SLEEP)
        collector.drain()
        if details:
            contracts = [d.contract for d in details]
            break

    chain: List[Tuple[object, object]] = []
    seen = set()
    for c in contracts:
        raw = str(getattr(c, "lastTradeDateOrContractMonth", "") or "").strip()
        if len(raw) < 8 or not raw[:8].isdigit():
            continue
        key = (raw[:8], str(getattr(c, "tradingClass", "") or ""))
        if key in seen:
            continue
        seen.add(key)
        c.exchange = exch  # 空查询返回的合约可能挂在 QBALGO 等路由交易所
        chain.append((c, pd.Timestamp(raw[:8]).date()))
    chain.sort(key=lambda pair: pair[1])
    return chain


def fetch_contract_5m(
    ib: IB, collector: IBErrorCollector, contract, symbol: str,
    end_et: pd.Timestamp, floor_et: pd.Timestamp, use_rth: bool,
    bar_size: str = "5 mins", chunk_duration: str = CHUNK_DURATION,
    max_pages: int = MAX_PAGES_PER_CONTRACT,
) -> pd.DataFrame:
    """从 end_et 向前按单次请求时长翻页拉取单个合约的分钟数据，直到 floor_et 或无更多数据。

    按天等细粒度翻页时空页容忍放宽到 3（容忍周末+节假日，避免误判数据终点）。
    """
    empty_limit = 3 if chunk_days_estimate(chunk_duration) <= 7 else MAX_EMPTY_STREAK
    all_rows: List[Dict] = []
    end = end_et
    empty_streak = 0

    for _ in range(max_pages):
        if end <= floor_et:
            break
        end_str = end.tz_convert("UTC").strftime("%Y%m%d %H:%M:%S UTC")
        bars = []
        for attempt in range(2):  # 数据场偶发中断重试一次
            try:
                bars = ib.reqHistoricalData(
                    contract, endDateTime=end_str, durationStr=chunk_duration,
                    barSizeSetting=bar_size, whatToShow="TRADES", useRTH=use_rth,
                    formatDate=1, timeout=REQ_TIMEOUT,
                )
                break
            except Exception:
                if attempt == 0:
                    time.sleep(3.0)
        time.sleep(PACING_SLEEP)

        if not bars:
            empty_streak += 1
            if empty_streak >= empty_limit:
                break
            end = chunk_step_back(end, chunk_duration)
            continue
        empty_streak = 0

        earliest = None
        for b in bars:
            dt = b.date
            if isinstance(dt, datetime):
                dt_utc = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
            else:
                dt_utc = pd.to_datetime(dt).tz_localize("UTC").to_pydatetime()
            if earliest is None or dt_utc < earliest:
                earliest = dt_utc
            all_rows.append({
                "datetime": dt_utc.replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S"),
                "ticker": symbol,
                "open": float(b.open), "high": float(b.high),
                "low": float(b.low), "close": float(b.close),
                "adj_close": float(b.close),
                "volume": int(b.volume) if pd.notna(b.volume) else 0,
                "contract_month": contract.lastTradeDateOrContractMonth or "",
            })
        if earliest is None:
            break
        next_end = pd.Timestamp(earliest) - pd.Timedelta(seconds=1)
        if next_end >= end:
            break
        end = next_end

    if not all_rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(all_rows)
    return df[df["datetime"] >= floor_et.strftime("%Y-%m-%d %H:%M:%S")]


def download_symbol(
    ib: IB, collector: IBErrorCollector, symbol: str, start_date,
    use_rth: bool, tickers_dir: Path, fresh: bool,
    bar_size: str = "5 mins", chunk_duration: str = CHUNK_DURATION, label: str = "5m",
) -> Optional[Dict]:
    """按合约链下载单品种分钟数据（含断点续传），落盘并返回元数据。"""
    csv_path = tickers_dir / f"{symbol}_{label}.csv"
    df_existing = pd.DataFrame()
    if not fresh and csv_path.exists():
        try:
            df_existing = pd.read_csv(csv_path)
        except Exception:
            df_existing = pd.DataFrame()

    now_et = pd.Timestamp.now(tz="US/Eastern")
    max_expiry = (now_et + pd.Timedelta(days=400)).date()
    chain = [(c, e) for c, e in build_contract_chain(ib, symbol, collector)
             if e >= start_date and e <= max_expiry]
    if not chain:
        print(f"  {symbol}: 目标区间内无合约，跳过")
        return None

    # 逐合约（从最早到最新）取「上一合约到期日 → 本合约到期日」窗口
    todo: List[Tuple[object, object, object, str]] = []
    for i, (c, e) in enumerate(chain):
        floor_date = chain[i - 1][1] if i > 0 else start_date
        tag = "全量"
        if not df_existing.empty:
            ws = pd.Timestamp(floor_date)
            we = pd.Timestamp(e)
            got = df_existing[
                (pd.to_datetime(df_existing["datetime"]) >= ws)
                & (pd.to_datetime(df_existing["datetime"]) <= we)
            ]
            expected_days = int(pd.bdate_range(ws, we).size)
            got_days = got["datetime"].str[:10].nunique()
            if expected_days > 0 and got_days >= expected_days * 0.75:
                continue  # 该窗口已有数据覆盖，断点续传跳过
            tag = "补缺口"
        todo.append((c, e, floor_date, tag))

    if not todo and not df_existing.empty:
        print(f"  {symbol}: 已全部覆盖 ({len(df_existing)} 行)")
        df = df_existing
    else:
        pieces = []
        for i, (contract, expiry, floor_date, tag) in enumerate(todo, start=1):
            end_et = min(
                pd.Timestamp(expiry) + pd.Timedelta(hours=23, minutes=59),
                now_et.tz_localize(None),
            ).tz_localize("US/Eastern")
            floor_et = pd.Timestamp(floor_date).tz_localize("US/Eastern")
            # 最大翻页数按窗口长度动态计算（1 分钟线按天翻页一个 3 个月窗口约需 90+ 页）
            window_days = (end_et - floor_et).total_seconds() / 86400
            max_pages = int(window_days / chunk_days_estimate(chunk_duration)) + 3
            df_seg = fetch_contract_5m(
                ib, collector, contract, symbol, end_et, floor_et, use_rth,
                bar_size=bar_size, chunk_duration=chunk_duration, max_pages=max_pages,
            )
            print(f"    [{i}/{len(todo)}] {contract.lastTradeDateOrContractMonth} ({tag}): {len(df_seg)} 行")
            if not df_seg.empty:
                pieces.append(df_seg)

        if pieces:
            df_new = pd.concat(pieces, ignore_index=True)
            df = pd.concat([df_existing, df_new], ignore_index=True) if not df_existing.empty else df_new
        elif not df_existing.empty:
            df = df_existing
        else:
            print(f"  {symbol}: 未获取到任何数据（可能无行情权限）")
            return None

    df = df.drop_duplicates(subset=["datetime"], keep="first")
    df = df[df["datetime"] >= f"{pd.Timestamp(start_date).date()} 00:00:00"]
    if df.empty:
        return None
    df = df.sort_values("datetime").reset_index(drop=True)
    df, _ = compute_ratio_back_adjusted_close(df)
    df.to_csv(csv_path, index=False)

    return {
        "symbol": symbol,
        "name": SYMBOLS[symbol]["name"],
        "exchange": SYMBOLS[symbol]["request_exchange"],
        "bar_size": label,
        "session": "RTH" if use_rth else "ETH",
        "rows": len(df),
        "first_datetime": str(df["datetime"].iloc[0]),
        "last_datetime": str(df["datetime"].iloc[-1]),
        "source": "IB",
    }


def parse_args() -> argparse.Namespace:
    default_start = (pd.Timestamp.now().normalize() - pd.Timedelta(days=365)).date()
    parser = argparse.ArgumentParser(description="IB 多品种期货 5 分钟线一年数据下载器")
    parser.add_argument("--symbols", default=",".join(SYMBOLS),
                        help=f"期货代码，逗号分隔（默认全部 {len(SYMBOLS)} 品种）")
    parser.add_argument("--start", default=str(default_start),
                        help=f"回溯起始日期 YYYY-MM-DD（默认一年前 {default_start}）")
    parser.add_argument("--ib-port", type=int, default=DEFAULT_IB_PORT)
    parser.add_argument("--client-id", type=int, default=DEFAULT_CLIENT_ID)
    parser.add_argument("--eth", action="store_true",
                        help="包含延长交易时段（ETH）；默认仅 RTH 常规时段")
    parser.add_argument("--fresh", action="store_true", help="忽略已有 CSV，全量重建")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--bar-size", default="5 mins",
                        choices=sorted(BAR_SIZE_LABELS),
                        help="K 线粒度（默认 5 mins；注意单次请求上限：1 min=1天, 5 mins=1月, 15 mins=6月）")
    parser.add_argument("--chunk-duration", default=CHUNK_DURATION,
                        help="单次请求时长，如 '1 M' / '1 D' / '6 M'（默认 1 M，应与粒度上限匹配）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印下载计划，不连接 IB")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.getLogger("ib_insync").setLevel(logging.CRITICAL)

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    invalid = [s for s in symbols if s not in SYMBOLS]
    if invalid:
        raise SystemExit(f"未知期货代码: {invalid}，可选品种: {list(SYMBOLS)}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    tickers_dir = out_dir / "tickers"
    use_rth = not args.eth
    label = BAR_SIZE_LABELS.get(args.bar_size, args.bar_size.replace(" ", ""))

    print(f"=== IB 期货分钟线下载计划（{label}） ===")
    print(f"  品种({len(symbols)}): {', '.join(symbols)}")
    print(f"  回溯起始: {args.start} | 粒度: {args.bar_size} | 单次请求: {args.chunk_duration}")
    print(f"  时段: {'RTH 常规时段' if use_rth else 'ETH 全时段'}")
    print(f"  输出: {out_dir}")
    if args.dry_run:
        print("(dry-run：未连接 IB)")
        return

    tickers_dir.mkdir(parents=True, exist_ok=True)
    ib = IB()
    collector = IBErrorCollector(ib)
    print(f"正在连接 IB ({IB_HOST}:{args.ib_port}, clientId={args.client_id})...")
    ib.connect(IB_HOST, args.ib_port, clientId=args.client_id, timeout=15, readonly=True)
    print(f"连接成功！账户: {ib.managedAccounts()}")
    time.sleep(1)

    start_date = pd.Timestamp(args.start).date()
    results: List[Dict] = []
    try:
        for idx, symbol in enumerate(symbols, start=1):
            print(f"[{idx}/{len(symbols)}] {symbol} ({SYMBOLS[symbol]['name']}) ...")
            try:
                meta = download_symbol(
                    ib, collector, symbol, start_date, use_rth, tickers_dir, args.fresh,
                    bar_size=args.bar_size, chunk_duration=args.chunk_duration, label=label,
                )
                if meta:
                    results.append(meta)
            except Exception as exc:
                print(f"  失败: {exc}")
                for m in collector.drain():
                    print(f"    {m}")
            time.sleep(1)
    finally:
        ib.disconnect()
        print("已断开 IB 连接。")

    if results:
        frames = [pd.read_csv(tickers_dir / f"{m['symbol']}_{label}.csv") for m in results]
        df_all = pd.concat(frames, ignore_index=True)
        combined_path = out_dir / f"futures_combined_{label}.csv"
        df_all.to_csv(combined_path, index=False)
        pd.DataFrame(results).to_csv(out_dir / f"metadata_futures_{label}.csv", index=False)

        print("\n=== 下载汇总 ===")
        for m in results:
            print(f"  {m['symbol']} ({m['name']}): {m['rows']} 行, {m['first_datetime']} ~ {m['last_datetime']}")
        print(f"合并数据: {combined_path} ({len(df_all)} 行)")


if __name__ == "__main__":
    main()
