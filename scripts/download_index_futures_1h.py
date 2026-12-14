#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从本地 IB TWS / IB Gateway 下载主流美股股指期货连续合约的 1 小时线（1h）数据。

默认品种：ES（E-mini 标普500）、NQ（E-mini 纳指100）、YM（E-mini 道指$5）、RTY（E-mini 罗素2000）。

关键设计（与 backfill_1h_from_ib.py / download_top200_1h_10y.py 保持一致）：
1. 逐月合约拼接方案：拉取每个期货月度合约（含已到期）各自的历史，同一时间戳保留
   「当时的近月合约」价格，拼接成未复权的连续主力序列（与 IB 连续合约口径一致，适合回测）。
   注：IB 不允许对连续合约（CONTFUT）的历史88请求指定 endDateTime（错误 10339），无法分段
   回溯，因此必须逐月合约拉取。
2. 每个合约一次请求（duration 1 Y，足以覆盖其完整生命周期），按到期日从近到远处理；
   合并采用「合约段」策略：每个合约只保留「前一合约到期日 → 本合约到期日」窗口内的行，
   确保每段时间序列来自同一合约，避免碎片化归档与次近月数据交叉造成人为价格跳变；
   空响应自动重试一次（应对数据场偶发中断 Error 1100/162）。
   
   ⚠ 实测限制（2026-12 验证）：IB 的证券定义服务只保留约 2 年内到期的期货合约，
   因此实际可回溯深度约 2~3 年（ES/NQ/YM ≈ 2023-12 起，RTY ≈ 2024-06 起）；
   --start 更早的日期拉不到更多数据，更早历史需改用其他数据源（CME DataMine、Databento 等）。
3. 天然支持断点续传：已有数据只重拉「尾部（最新）」与「头部（更早历史）」的合约，
   中间已被覆盖的合约自动跳过；每只品种完成后立即落盘。
4. 稳健速率控制（每请求 sleep 0.5s，防止 Pacing Violation）。
5. 输出列：datetime,ticker,open,high,low,close,adj_close,volume,contract_month
   （前 8 列与 data/top20_1h/ 完全一致；contract_month 标记该 bar 来自的月份合约，
    datetime 为 UTC 无时区字符串，与 Yahoo Finance 1h 数据时间轴对齐）。

前置条件：
- 本地 IB Gateway（默认 127.0.0.1:4002 模拟盘）或 TWS（7497）已登录运行；
- 账户需有对应交易所的期货权限（ES/NQ/RTY → CME，YM → CBOT）。若报
  「Error 200 未找到该请求的证券定义」，请到 Client Portal 检查交易权限并同步模拟账户配置。

用法：
  # 下载全部四品种，回溯至 2016-12-08（默认 RTH 常规交易时段）
  /Users/css/miniconda3/bin/python3 scripts/download_index_futures_1h.py

  # 只下载 ES / NQ，回溯至 2010-01-01，并包含延长交易时段（ETH，近 24h）
  /Users/css/miniconda3/bin/python3 scripts/download_index_futures_1h.py --symbols ES,NQ --start 2010-01-01 --eth

  # 连接 TWS 模拟盘端口；仅打印下载计划不实际连接（--dry-run）
  /Users/css/miniconda3/bin/python3 scripts/download_index_futures_1h.py --ib-port 7497 --dry-run

  # 忽略已有数据全量重建
  /Users/css/miniconda3/bin/python3 scripts/download_index_futures_1h.py --fresh
"""

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from ib_insync import IB, Future


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.futures_roll_adjust import compute_ratio_back_adjusted_close
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "index_futures_1h"

IB_HOST = "127.0.0.1"
DEFAULT_IB_PORT = 4002
DEFAULT_CLIENT_ID = 89

DEFAULT_START_DATE = "2016-12-08"
PACING_SLEEP = 0.5        # 每次历史请求之间的稳健间隔（秒），防 Pacing Violation

COLUMNS = ["datetime", "ticker", "open", "high", "low", "close", "adj_close", "volume", "contract_month"]

# 主流股指期货合约定义（request_exchange 为真实清算所；clearing 用于权限诊断提示）
# 注: 用空交易所查询合约链最可靠（显式 GLOBEX 在部分 Gateway 会报 Error 200），
#     但返回的合约可能挂在 QBALGO 等路由交易所且同月重复，须过滤并强制回写真实交易所。
FUTURES: Dict[str, Dict] = {
    "ES": {"request_exchange": "CME", "currency": "USD", "clearing": "CME", "name": "E-mini S&P 500"},
    "NQ": {"request_exchange": "CME", "currency": "USD", "clearing": "CME", "name": "E-mini Nasdaq-100"},
    "YM": {"request_exchange": "CBOT", "currency": "USD", "clearing": "CBOT", "name": "E-mini Dow ($5)"},
    "RTY": {"request_exchange": "CME", "currency": "USD", "clearing": "CME", "name": "E-mini Russell 2000"},
}



class IBErrorCollector:
    """收集 IB 返回的实质性错误（忽略 21xx 连接状态类提示），便于诊断行情订阅权限等问题。"""

    IGNORED_CODES = {2100, 2103, 2104, 2105, 2106, 2107, 2108, 2109, 2119, 2158}

    def __init__(self, ib: IB) -> None:
        self.messages: List[str] = []
        ib.errorEvent += self._on_error

    def _on_error(self, *args) -> None:
        # 兼容不同 ib_insync 版本的回调签名 (reqId, errorCode, errorString[, contract])
        if len(args) >= 3:
            code, msg = args[1], args[2]
            try:
                code = int(code)
            except (TypeError, ValueError):
                pass
            if isinstance(code, int) and code in self.IGNORED_CODES:
                return
            self.messages.append(f"IB错误 {code}: {msg}")

    def drain(self) -> List[str]:
        msgs, self.messages = self.messages, []
        return msgs


def build_contract_chain(
    ib: IB, symbol: str, collector: IBErrorCollector,
) -> Tuple[List[Tuple[object, object]], str]:
    """获取期货品种的完整月度合约链（含已到期合约），按到期日升序。

    返回 ([(contract, expiry_date), ...], used_exchange)。找不到合约时抛出带诊断信息的异常。
    """
    spec = FUTURES[symbol]
    req_exch = spec["request_exchange"]
    # 空交易所查询最可靠（显式 GLOBEX 等在部分 Gateway 会报 Error 200）；失败时再用真实清算所显式兜底
    candidates = ["", req_exch]
    contracts: List[object] = []
    last_err = ""
    for exch in candidates:
        fut = Future(symbol, exchange=exch, currency=spec["currency"], includeExpired=True)
        try:
            details = ib.reqContractDetails(fut)
        except Exception as exc:
            details = []
            last_err = str(exc)
        time.sleep(PACING_SLEEP)
        for m in collector.drain():
            last_err = last_err or m
        if details:
            contracts = [d.contract for d in details]
            break

    # 解析到期日、按 (月份, tradingClass) 去重，并强制回写真实清算所
    chain: List[Tuple[object, object]] = []
    seen = set()
    for c in contracts:
        # ib_insync 的 Contract 只有 lastTradeDateOrContractMonth 字段（格式 YYYYMMDD[...])
        raw = str(getattr(c, "lastTradeDateOrContractMonth", "") or "").strip()
        if not raw:
            continue
        try:
            if len(raw) >= 8 and raw[:8].isdigit():
                expiry = datetime.strptime(raw[:8], "%Y%m%d").date()
            elif len(raw) == 6 and raw.isdigit():
                expiry = (pd.Timestamp(raw + "01") + pd.offsets.MonthEnd(0)).date()
            else:
                expiry = pd.Timestamp(raw).date()
        except Exception:
            continue
        key = (raw[:8], str(getattr(c, "tradingClass", "") or ""))
        if key in seen:
            continue
        seen.add(key)
        c.exchange = req_exch  # 空查询可能返回 QBALGO 等路由交易所，历史请求须用真实清算所
        chain.append((c, expiry))
    chain.sort(key=lambda pair: pair[1])

    if not chain:
        raise RuntimeError(
            f"无法获取 {symbol} 合约链（{last_err or 'Error 200 证券未定义'}）。\n"
            f"  可能原因: ① 账户未开通 {spec['clearing']} 期货交易/行情权限（ES/NQ/RTY→CME, YM→CBOT）；\n"
            f"          ② 模拟账户权限未同步（Client Portal → 设置 → 交易权限 / 模拟账户配置）；\n"
            f"          ③ 该 Gateway 未登录或连接异常。"
        )
    return chain, req_exch


def fetch_contract_history(
    ib: IB, collector: IBErrorCollector, contract, symbol: str,
    end_et: pd.Timestamp, use_rth: bool,
) -> pd.DataFrame:
    """拉取单个期货合约截至 end_et（US/Eastern）的 1h 历史（duration 1 Y，覆盖其完整生命周期）。

    返回标准列结构（datetime 为 UTC 无时区字符串），附 contract_month 列。
    注: endDateTime 使用 UTC 后缀格式（部分 Gateway 对 'US/Eastern' 后缀报 Error 10314）。
    """
    end_utc = end_et.tz_convert("UTC").strftime("%Y%m%d %H:%M:%S UTC")
    bars = ib.reqHistoricalData(
        contract,
        endDateTime=end_utc,
        durationStr="1 Y",
        barSizeSetting="1 hour",
        whatToShow="TRADES",
        useRTH=use_rth,
        formatDate=1,
        timeout=30,
    )
    if not bars:
        # 数据场偶发中断/抖动（Error 1100/162 等），等待后重试一次
        time.sleep(2.0)
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end_utc,
            durationStr="1 Y",
            barSizeSetting="1 hour",
            whatToShow="TRADES",
            useRTH=use_rth,
            formatDate=1,
            timeout=30,
        )
    time.sleep(PACING_SLEEP)

    if not bars:
        for m in collector.drain():
            print(f"      {m}")
        return pd.DataFrame(columns=COLUMNS)

    contract_month = contract.lastTradeDateOrContractMonth or ""
    rows: List[Dict] = []
    for b in bars:
        dt = b.date
        if isinstance(dt, datetime):
            if dt.tzinfo is None:
                dt_utc = dt.replace(tzinfo=timezone.utc)
            else:
                dt_utc = dt.astimezone(timezone.utc)
        else:
            dt_utc = pd.to_datetime(dt).tz_localize("UTC").to_pydatetime()

        rows.append(
            {
                "datetime": dt_utc.replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S"),
                "ticker": symbol,
                "open": float(b.open),
                "high": float(b.high),
                "low": float(b.low),
                "close": float(b.close),
                "adj_close": float(b.close),
                "volume": int(b.volume) if pd.notna(b.volume) else 0,
                "contract_month": contract_month,
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def download_symbol(
    ib: IB, collector: IBErrorCollector, chain: List[Tuple[object, object]],
    used_exchange: str, symbol: str, target_start: str,
    use_rth: bool, tickers_dir: Path, fresh: bool,
) -> Optional[Dict]:
    """按合约链下载单个期货品种（含断点续传与近月拼接），落盘并返回元数据。"""
    spec = FUTURES[symbol]
    csv_path = tickers_dir / f"{symbol}_1h.csv"

    df_existing = pd.DataFrame()
    if not fresh and csv_path.exists():
        try:
            df_existing = pd.read_csv(csv_path)
        except Exception:
            df_existing = pd.DataFrame()

    now_et = pd.Timestamp.now(tz="US/Eastern")
    start_date = pd.Timestamp(target_start).date()
    # 过滤未上市的远月合约（如 ES 2031 年远月，请求无意义且可能触发异常错误）
    max_expiry = (now_et + pd.Timedelta(days=400)).date()

    # 目标合约：到期日 >= start 且未远超当前（in_range 升序，todo 降序最新优先）
    in_range = [(c, e) for c, e in chain if e >= start_date and e <= max_expiry]
    todo = list(reversed(in_range))

    if not df_existing.empty and todo:
        latest_known = pd.Timestamp(str(df_existing["datetime"].max())).date()
        existing_days = set(pd.to_datetime(df_existing["datetime"]).dt.date)
        kept, skipped = [], 0
        for c, e in todo:
            # 尾部：到期日晚于已有数据最后时间附近（补最新缺口/当前活跃合约）
            if e > latest_known - pd.Timedelta(days=45):
                kept.append((c, e, "补最新"))
                continue
            # 头部/中部：检查该合约 1Y 窗口内现有数据的工作日覆盖率，
            # 不足则说明存在缺口（如上次请求因连接中断失败），重拉
            ws = (pd.Timestamp(e) - pd.Timedelta(days=365)).date()
            expected = int(np.busday_count(ws, e))
            got = sum(1 for d in existing_days if ws <= d <= e)
            if expected > 0 and got < expected * 0.75:
                kept.append((c, e, "补缺口"))
            else:
                skipped += 1  # 窗口已被现有数据充分覆盖，跳过
        todo = kept
        print(f"  断点续传: 需请求 {len(todo)} 个合约（跳过已覆盖 {skipped} 个）")

    pieces: List[pd.DataFrame] = []
    for i, item in enumerate(todo, start=1):
        contract, expiry = item[0], item[1]
        # 请求终点：该合约到期日 23:59 ET（未到期则取当前时间）
        end_et = min(
            pd.Timestamp(expiry).tz_localize(None) + pd.Timedelta(hours=23, minutes=59),
            now_et.tz_localize(None),
        ).tz_localize("US/Eastern")
        df_seg = fetch_contract_history(ib, collector, contract, symbol, end_et, use_rth)
        tag = item[2] if len(item) > 2 else "全量"
        print(f"    [{i}/{len(todo)}] {contract.lastTradeDateOrContractMonth} ({tag}): {len(df_seg)} 行")
        if not df_seg.empty:
            pieces.append(df_seg)

    if not pieces and df_existing.empty:
        print("  未获取到任何数据（请检查期货权限或 --start 设置）")
        return None

    # 合并（合约段策略）：每个合约只保留「前一合约到期日 → 本合约到期日」窗口内的行，
    # 避免碎片化归档与次近月数据交叉造成人为价格跳变；现有数据优先保留（与
    # backfill_1h_from_ib.py 的"现有优先"惯例一致）。
    df_new = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=COLUMNS)
    if not df_new.empty and in_range:
        prev_map: Dict[str, object] = {}
        for i in range(len(in_range)):
            cm = in_range[i][0].lastTradeDateOrContractMonth or ""
            prev_map[cm] = in_range[i - 1][1] if i > 0 else None
        prev_series = df_new["contract_month"].map(prev_map)
        dt_date = pd.to_datetime(df_new["datetime"]).dt.date
        mask = prev_series.isna() | (dt_date > pd.to_datetime(prev_series).dt.date)
        df_new = df_new[mask]
    df_new["_prio"] = 1
    if not df_existing.empty:
        if "contract_month" not in df_existing.columns:
            df_existing["contract_month"] = ""
        df_existing["_prio"] = 0
        df_existing = df_existing.drop_duplicates(subset=["datetime"], keep="first")
        df = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df = df_new

    df = df.drop_duplicates(subset=["datetime"], keep="first")  # existing(_prio=0) 在前，优先保留
    df = df[df["datetime"] >= f"{target_start} 00:00:00"]
    df = df.drop(columns=["_prio"]).sort_values("datetime").reset_index(drop=True)
    df, _ = compute_ratio_back_adjusted_close(df)
    df.to_csv(csv_path, index=False)

    meta = {
        "symbol": symbol,
        "name": spec["name"],
        "exchange": used_exchange,
        "contract_mode": "合约段拼接",
        "bar_size": "1h",
        "session": "RTH" if use_rth else "ETH",
        "contracts_used": len(todo),
        "rows": len(df),
        "first_datetime": str(df["datetime"].iloc[0]),
        "last_datetime": str(df["datetime"].iloc[-1]),
        "source": "IB",
    }
    print(
        f"  完成: {meta['rows']} 行, {meta['first_datetime']} ~ {meta['last_datetime']} → {csv_path.name}"
    )
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IB 股指期货连续合约 1h 历史数据下载器")
    parser.add_argument("--symbols", default="ES,NQ,YM,RTY",
                        help="期货代码，逗号分隔（默认 ES,NQ,YM,RTY）")
    parser.add_argument("--start", default=DEFAULT_START_DATE,
                        help=f"回溯起始日期 YYYY-MM-DD（默认 {DEFAULT_START_DATE}）")
    parser.add_argument("--ib-port", type=int, default=DEFAULT_IB_PORT,
                        help=f"IB 端口：Gateway 模拟盘 4002 / TWS 模拟盘 7497（默认 {DEFAULT_IB_PORT}）")
    parser.add_argument("--client-id", type=int, default=DEFAULT_CLIENT_ID,
                        help=f"IB clientId（默认 {DEFAULT_CLIENT_ID}，避免与其他脚本冲突）")
    parser.add_argument("--eth", action="store_true",
                        help="包含延长交易时段（ETH，近24h）；默认仅 RTH 常规时段（9:30-16:00 ET）")
    parser.add_argument("--fresh", action="store_true", help="忽略已有 CSV，全量重建")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                        help=f"输出目录（默认 {DEFAULT_OUT_DIR}）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印下载计划，不连接 IB")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # 静默 ib_insync 自身的错误日志（由 IBErrorCollector 统一收集输出）
    logging.getLogger("ib_insync").setLevel(logging.CRITICAL)

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    invalid = [s for s in symbols if s not in FUTURES]
    if invalid:
        raise SystemExit(f"未知期货代码: {invalid}，可选品种: {list(FUTURES)}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    tickers_dir = out_dir / "tickers"

    use_rth = not args.eth
    print("=== IB 股指期货 1h 数据下载计划 ===")
    print(f"  品种: {', '.join(symbols)}")
    print(f"  回溯起始: {args.start} | 时段: {'RTH 常规时段' if use_rth else 'ETH 全时段(近24h)'}")
    print(f"  连接: {IB_HOST}:{args.ib_port} (clientId={args.client_id})")
    print(f"  输出: {out_dir}")
    if args.dry_run:
        print("(dry-run 模式：未连接 IB，仅打印计划)")
        return

    tickers_dir.mkdir(parents=True, exist_ok=True)

    ib = IB()
    collector = IBErrorCollector(ib)
    print(f"正在连接 IB ({IB_HOST}:{args.ib_port}, clientId={args.client_id})...")
    ib.connect(IB_HOST, args.ib_port, clientId=args.client_id, timeout=15)
    print(f"连接成功！账户: {ib.managedAccounts()}")
    time.sleep(1)

    results: List[Dict] = []
    try:
        # 阶段一：探测各品种合约链可用性（含权限诊断）
        print("\n--- 阶段一: 合约链探测 ---")
        available: Dict[str, Tuple[List[Tuple[object, object]], str]] = {}
        for symbol in symbols:
            try:
                chain, used_exchange = build_contract_chain(ib, symbol, collector)
                n_target = sum(1 for _, e in chain if e >= pd.Timestamp(args.start).date())
                print(
                    f"  {symbol}: 可用 @ {used_exchange}，共 {len(chain)} 个月度合约"
                    f"（{args.start} 之后 {n_target} 个）"
                )
                available[symbol] = (chain, used_exchange)
            except Exception as exc:
                print(f"  {symbol}: 不可用")
                print(f"{exc}")
                collector.drain()
        if not available:
            raise SystemExit(
                "所有品种合约链均不可用。请检查: ① IB Gateway/TWS 是否已登录；"
                "② 账户是否开通 CME/CBOT 期货权限；③ 模拟账户权限是否同步。"
            )
        unavailable = [s for s in symbols if s not in available]
        if unavailable:
            print(f"  注意: {'/'.join(unavailable)} 将跳过（其余品种正常下载）")

        # 阶段二：逐品种下载
        print("\n--- 阶段二: 下载 ---")
        for idx, symbol in enumerate([s for s in symbols if s in available], start=1):
            chain, used_exchange = available[symbol]
            print(f"[{idx}/{len(available)}] {symbol} ({FUTURES[symbol]['name']}) ...")
            try:
                meta = download_symbol(
                    ib, collector, chain, used_exchange, symbol,
                    args.start, use_rth, tickers_dir, args.fresh,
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
        frames = [pd.read_csv(tickers_dir / f"{m['symbol']}_1h.csv") for m in results]
        df_all = pd.concat(frames, ignore_index=True)
        combined_path = out_dir / "index_futures_combined_1h.csv"
        df_all.to_csv(combined_path, index=False)

        meta_path = out_dir / "metadata_index_futures.csv"
        pd.DataFrame(results).to_csv(meta_path, index=False)

        print("\n=== 下载汇总 ===")
        for m in results:
            print(
                f"  {m['symbol']} ({m['name']}): {m['rows']} 行, "
                f"{m['first_datetime']} ~ {m['last_datetime']} "
                f"[{m['exchange']}, {m['contracts_used']} 合约, {m['session']}]"
            )
        print(f"合并数据: {combined_path} ({len(df_all)} 行)")
        print(f"元数据:   {meta_path}")


if __name__ == "__main__":
    main()
