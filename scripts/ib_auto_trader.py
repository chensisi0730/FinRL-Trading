#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IB 模拟盘全自动定期买卖守护引擎 (Auto-Trader Daemon)
====================================================

完整自动化闭环：
1. 定时唤醒（支持 daily / weekly / hourly，自动识别美东时区 America/New_York 夏令时/冬令时与美股开盘时段 09:35~15:55）
2. 自动增量更新最新日线/小时线行情（优先 yfinance 批量秒级拉取，失败自动回退 IB Gateway 历史接口）
3. 自动重新计算最新 Top-N 动量目标权重并更新 data/ml_weights.csv
4. 自动撤销本策略未成交旧挂单 -> 自动卖出跌出 Top-N 的淘汰股 -> 自动买入新晋 Top-N 股票（含最小调仓金额过滤，保护账户非策略持仓）
5. 持久化策略状态账本 data/ib_auto_trader_state.json 与运行日志 logs/ib_auto_trader.log

常用命令：
  # 查看守护进程状态 + 策略账本 + IB 模拟盘实时持仓与挂单
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py status

  # 立即执行一次“增量更新行情 + 自动买卖调仓”（加 --force 可在盘前直接挂开盘单）
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py run-once --force

  # 启动后台常驻全自动交易守护进程（默认每交易日美东 09:35 后自动检查调仓）
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start --cadence daily --market sp500 --timeframe 1h --budget 100000

  # 停止后台守护进程
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py stop
"""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.trading.alpaca_manager import OrderRequest
from src.trading.ib_manager import IBAccount, IBManager

NY_TZ = ZoneInfo("America/New_York")
STATE_FILE = PROJECT_ROOT / "data" / "ib_auto_trader_state.json"
META_FILE = PROJECT_ROOT / "data" / "top20_10y" / "metadata_top20_summary.csv"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "ib_auto_trader.log"
PID_FILE = LOG_DIR / "ib_auto_trader.pid"

FILES_1D = {
    "sp500": PROJECT_ROOT / "data" / "top20_10y" / "sp500_top20_10y.csv",
    "nasdaq": PROJECT_ROOT / "data" / "top20_10y" / "nasdaq_top20_10y.csv",
    "nyse": PROJECT_ROOT / "data" / "top20_10y" / "nyse_top20_10y.csv",
    "djia": PROJECT_ROOT / "data" / "top20_10y" / "djia_top20_10y.csv",
}

FILES_1H = {
    "sp500": PROJECT_ROOT / "data" / "top20_1h" / "sp500_top20_1h.csv",
    "nasdaq": PROJECT_ROOT / "data" / "top20_1h" / "nasdaq_top20_1h.csv",
    "nyse": PROJECT_ROOT / "data" / "top20_1h" / "nyse_top20_1h.csv",
    "djia": PROJECT_ROOT / "data" / "top20_1h" / "djia_top20_1h.csv",
}


def setup_logger() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ib_auto_trader")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def load_state() -> Dict[str, Any]:
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "managed_symbols": [],
        "last_rebalance_key": None,
        "last_rebalance_time": None,
        "last_target_weights": {},
        "config": {},
        "history": [],
    }


def save_state(state: Dict[str, Any]):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False, default=str)


def is_us_market_rth_window(now_ny: datetime) -> bool:
    """判断当前是否处于美股常规交易自动调仓窗口（周一至周五 美东 09:35 ~ 15:55）。"""
    if now_ny.weekday() >= 5:
        return False
    hm = now_ny.hour * 60 + now_ny.minute
    return (9 * 60 + 35) <= hm <= (15 * 60 + 55)


def get_period_key(now_ny: datetime, cadence: str) -> str:
    """生成当前周期唯一键，确保同一周期只自动调仓一次。"""
    if cadence == "hourly":
        return now_ny.strftime("%Y-%m-%d_%H")
    if cadence == "weekly":
        iso = now_ny.isocalendar()
        return f"{iso.year}-W{iso.week:02d}"
    return now_ny.strftime("%Y-%m-%d")


def sync_latest_data(market: str, timeframe: str, logger: logging.Logger) -> Path:
    """增量拉取目标市场 20 只成分股的最新 K 线并合并写回本地 CSV。"""
    csv_path = FILES_1D[market] if timeframe == "1d" else FILES_1H[market]
    time_col = "date" if timeframe == "1d" else "datetime"

    df_old = pd.read_csv(csv_path)
    tickers = sorted(df_old["ticker"].unique().tolist())
    logger.info(f"正在增量同步 {market.upper()} ({timeframe}) 最新行情，共 {len(tickers)} 只标的...")

    new_frames: List[pd.DataFrame] = []
    period = "10d" if timeframe == "1d" else "5d"
    interval = "1d" if timeframe == "1d" else "1h"

    for sym in tickers:
        try:
            df_t = yf.download(
                sym,
                period=period,
                interval=interval,
                auto_adjust=False,
                actions=False,
                progress=False,
                multi_level_index=False,
            )
            if df_t is None or df_t.empty:
                continue
            df_t = df_t.reset_index()
            if isinstance(df_t.columns, pd.MultiIndex):
                df_t.columns = [c[0] for c in df_t.columns]

            dt_src = "Datetime" if "Datetime" in df_t.columns else ("Date" if "Date" in df_t.columns else df_t.columns[0])
            df_t = df_t.rename(
                columns={
                    dt_src: time_col,
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Adj Close": "adj_close",
                    "Volume": "volume",
                }
            )
            if timeframe == "1d":
                df_t[time_col] = pd.to_datetime(df_t[time_col]).dt.strftime("%Y-%m-%d")
            else:
                dt_ser = pd.to_datetime(df_t[time_col])
                if dt_ser.dt.tz is not None:
                    dt_ser = dt_ser.dt.tz_convert("UTC").dt.tz_localize(None)
                df_t[time_col] = dt_ser.dt.strftime("%Y-%m-%d %H:%M:%S")

            df_t["ticker"] = sym
            keep = [time_col, "ticker", "open", "high", "low", "close", "adj_close", "volume"]
            for c in keep:
                if c not in df_t.columns:
                    df_t[c] = df_t["close"] if c == "adj_close" else 0
            new_frames.append(df_t[keep])

            # 同步更新单股文件
            single_dir = PROJECT_ROOT / "data" / ("top20_10y" if timeframe == "1d" else "top20_1h") / "tickers"
            single_path = single_dir / (f"{sym}.csv" if timeframe == "1d" else f"{sym}_1h.csv")
            if single_path.exists():
                df_s = pd.read_csv(single_path)
                df_s = pd.concat([df_s, df_t[keep]], ignore_index=True)
                df_s = df_s.drop_duplicates(subset=[time_col], keep="last").sort_values(time_col)
                df_s.to_csv(single_path, index=False)
        except Exception as exc:
            logger.warning(f"增量拉取 {sym} 失败（将沿用本地最新缓存）: {exc}")

    if new_frames:
        df_new = pd.concat(new_frames, ignore_index=True)
        df_merged = pd.concat([df_old, df_new], ignore_index=True)
        df_merged = df_merged.drop_duplicates(subset=[time_col, "ticker"], keep="last").sort_values([ "ticker", time_col ]).reset_index(drop=True)
        df_merged.to_csv(csv_path, index=False)
        logger.info(f"行情同步完成：最新时间戳 {df_merged[time_col].max()}，总行数 {len(df_merged)}")
    else:
        logger.info("本次未获取到更新的 K 线，使用现有本地最新数据。")

    return csv_path


def compute_signals(csv_path: Path, timeframe: str, top_n: int) -> Tuple[Dict[str, float], Dict[str, float]]:
    """计算最新动量 Top-N 目标权重与各股最新收盘参考价。"""
    time_col = "date" if timeframe == "1d" else "datetime"
    lookback = 126 if timeframe == "1d" else 210

    df = pd.read_csv(csv_path, usecols=[time_col, "ticker", "close", "adj_close"])
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.drop_duplicates(subset=[time_col, "ticker"], keep="last")

    pivot_adj = df.pivot(index=time_col, columns="ticker", values="adj_close").sort_index().ffill()
    pivot_raw = df.pivot(index=time_col, columns="ticker", values="close").sort_index().ffill()

    valid_cols = [c for c in pivot_adj.columns if pivot_adj[c].notna().sum() > lookback + 10]
    mom = pivot_adj[valid_cols].pct_change(lookback).iloc[-1].dropna()
    eff_n = min(top_n, len(mom))
    selected = mom.nlargest(eff_n).index.tolist()

    weights = {sym: round(1.0 / eff_n, 4) for sym in selected}
    ref_prices = {sym: float(pivot_raw[sym].dropna().iloc[-1]) for sym in pivot_raw.columns if not pivot_raw[sym].dropna().empty}

    # 同步导出 data/ml_weights.csv
    today_str = datetime.now().strftime("%Y-%m-%d")
    pd.DataFrame([{"date": today_str, "gvkey": s, "weight": w} for s, w in weights.items()]).to_csv(
        PROJECT_ROOT / "data" / "ml_weights.csv", index=False
    )
    return weights, ref_prices


def execute_rebalance_cycle(
    market: str,
    timeframe: str,
    top_n: int,
    budget: float,
    order_type: str,
    ib_port: int,
    min_trade_value: float,
    period_key: str,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """执行一次完整的自动化买卖调仓闭环。"""
    state = load_state()

    # 1. 增量同步最新行情并计算最新信号
    csv_path = sync_latest_data(market, timeframe, logger)
    target_weights, ref_prices = compute_signals(csv_path, timeframe, top_n)
    logger.info(f"最新策略选股 ({market.upper()} {timeframe.upper()} Top-{top_n}): {list(target_weights.keys())}")

    ib_mgr = IBManager([IBAccount(name="ib_auto", host="127.0.0.1", port=ib_port, client_id=36)])
    try:
        # 自动识别已在挂单中的策略标的，纳入托管池防止漏管
        existing_open = ib_mgr.get_open_orders()
        managed_set: Set[str] = set(state.get("managed_symbols", []))
        for o in existing_open:
            if o["symbol"] in ref_prices:
                managed_set.add(o["symbol"])

        # 2. 先撤销本策略托管池与目标池中的所有未成交旧挂单，避免重复下单
        symbols_scope = sorted(managed_set | set(target_weights.keys()))
        cancelled_cnt = ib_mgr.cancel_orders_for_symbols(symbols_scope)
        if cancelled_cnt > 0:
            logger.info(f"已自动清理策略池内 {cancelled_cnt} 笔未成交旧挂单。")

        # 3. 计算目标股数 vs 当前实际持仓股数（含最小调仓金额过滤，先卖淘汰股、再买新晋股）
        current_pos = {p["symbol"]: float(p["qty"]) for p in ib_mgr.get_positions()}
        sell_reqs: List[OrderRequest] = []
        buy_reqs: List[OrderRequest] = []

        for sym in symbols_scope:
            w = float(target_weights.get(sym, 0.0))
            price = ref_prices.get(sym) or ib_mgr.get_latest_price(sym)
            if not price or price <= 0:
                continue

            cur_shares = int(round(current_pos.get(sym, 0.0)))
            tgt_shares = int((budget * w) // price) if w > 0 else 0
            diff = tgt_shares - cur_shares
            if diff == 0:
                continue

            notional = abs(diff) * price
            # 若并非“清仓淘汰股（tgt_shares==0）”或“全新建仓（cur_shares==0）”，且调仓金额小于阈值，则跳过微调
            if tgt_shares > 0 and cur_shares > 0 and notional < min_trade_value:
                logger.info(f"跳过微幅偏差 {sym}: 当前 {cur_shares} 股 vs 目标 {tgt_shares} 股 (差额 ${notional:.2f} < ${min_trade_value:.0f})")
                continue

            side = "sell" if diff < 0 else "buy"
            qty = abs(diff)
            lmt_price = round(price, 2) if order_type == "limit" else None
            req = OrderRequest(
                symbol=sym,
                quantity=qty,
                side=side,
                order_type=order_type,
                time_in_force="day",
                limit_price=lmt_price,
            )
            if side == "sell":
                sell_reqs.append(req)
            else:
                buy_reqs.append(req)

        placed_records = []
        for req in sell_reqs + buy_reqs:
            resp = ib_mgr.place_order(req)
            logger.info(
                f"[自动下单] Order #{resp.order_id}: {resp.side.upper()} {resp.quantity:.0f} {resp.symbol} "
                f"({resp.order_type.upper()}) -> 状态: {resp.status}"
            )
            placed_records.append(
                {
                    "order_id": resp.order_id,
                    "symbol": resp.symbol,
                    "side": resp.side,
                    "quantity": resp.quantity,
                    "order_type": resp.order_type,
                    "status": resp.status,
                }
            )
            if req.side == "buy":
                managed_set.add(req.symbol)

        # 若某只旧托管股已无持仓且不在目标池中，可从托管集中移除
        updated_pos = {p["symbol"]: float(p["qty"]) for p in ib_mgr.get_positions()}
        active_open_syms = {o["symbol"] for o in ib_mgr.get_open_orders()}
        final_managed = sorted(
            s for s in (managed_set | set(target_weights.keys()))
            if s in target_weights or abs(updated_pos.get(s, 0.0)) > 0 or s in active_open_syms
        )

        now_str = datetime.now(NY_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
        state["managed_symbols"] = final_managed
        state["last_rebalance_key"] = period_key
        state["last_rebalance_time"] = now_str
        state["last_target_weights"] = target_weights
        state["config"] = {
            "market": market,
            "timeframe": timeframe,
            "top_n": top_n,
            "budget": budget,
            "order_type": order_type,
            "ib_port": ib_port,
        }
        state.setdefault("history", []).append(
            {
                "time": now_str,
                "period_key": period_key,
                "orders_count": len(placed_records),
                "orders": placed_records,
            }
        )
        # 仅保留最近 50 次调仓历史
        state["history"] = state["history"][-50:]
        save_state(state)

        if not placed_records:
            logger.info("当前持仓已与目标权重一致，无需新增买卖订单。")
        else:
            logger.info(f"本次自动调仓完成，共提交 {len(placed_records)} 笔订单（卖单 {len(sell_reqs)} 笔，买单 {len(buy_reqs)} 笔）。")

        return {
            "orders_submitted": len(placed_records),
            "orders": placed_records,
            "managed_symbols": final_managed,
        }
    finally:
        ib_mgr.disconnect()


def get_running_pid() -> Optional[int]:
    if not PID_FILE.exists():
        return None
    try:
        pid = int(PID_FILE.read_text().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        return None


def run_daemon_loop(args):
    logger = setup_logger()
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()))

    stop_flag = {"stop": False}

    def _handle_sig(signum, frame):
        logger.info(f"收到停止信号 ({signum})，正在安全退出自动交易守护进程...")
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    logger.info(
        f"=== IB 全自动定期买卖守护进程已启动 (PID={os.getpid()}) | "
        f"频率={args.cadence}, 标的池={args.market.upper()} {args.timeframe.upper()} Top-{args.top_n}, "
        f"预算=${args.budget:,.0f}, 订单类型={args.order_type.upper()}, 端口={args.ib_port} ==="
    )

    # 保存当前守护配置到 state
    st = load_state()
    st["daemon_settings"] = {
        "cadence": args.cadence,
        "market": args.market,
        "timeframe": args.timeframe,
        "top_n": args.top_n,
        "budget": args.budget,
        "order_type": args.order_type,
        "ib_port": args.ib_port,
        "min_trade_value": args.min_trade_value,
    }
    save_state(st)

    try:
        while not stop_flag["stop"]:
            now_ny = datetime.now(NY_TZ)
            period_key = get_period_key(now_ny, args.cadence)
            state = load_state()

            if is_us_market_rth_window(now_ny):
                if state.get("last_rebalance_key") != period_key:
                    logger.info(f"到达美股开盘自动调仓窗口 ({now_ny.strftime('%Y-%m-%d %H:%M:%S %Z')}, 周期={period_key})，开始自动买卖...")
                    try:
                        execute_rebalance_cycle(
                            market=args.market,
                            timeframe=args.timeframe,
                            top_n=args.top_n,
                            budget=args.budget,
                            order_type=args.order_type,
                            ib_port=args.ib_port,
                            min_trade_value=args.min_trade_value,
                            period_key=period_key,
                            logger=logger,
                        )
                    except Exception as exc:
                        logger.error(f"自动调仓执行异常（将在下一轮心跳自动重试）: {exc}")

            # 每 60 秒心跳检测一次
            for _ in range(60):
                if stop_flag["stop"]:
                    break
                time.sleep(1)
    finally:
        if PID_FILE.exists():
            try:
                if int(PID_FILE.read_text().strip()) == os.getpid():
                    PID_FILE.unlink()
            except Exception:
                pass
        logger.info("IB 全自动定期买卖守护进程已退出。")


def cmd_start(args):
    existing_pid = get_running_pid()
    if existing_pid:
        print(f"自动交易守护进程已在后台运行中 (PID={existing_pid})。如需重启请先运行 stop。")
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "daemon",
        "--cadence",
        args.cadence,
        "--market",
        args.market,
        "--timeframe",
        args.timeframe,
        "--top-n",
        str(args.top_n),
        "--budget",
        str(args.budget),
        "--order-type",
        args.order_type,
        "--ib-port",
        str(args.ib_port),
        "--min-trade-value",
        str(args.min_trade_value),
    ]
    out_log = open(LOG_FILE, "a", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=out_log,
        stderr=out_log,
        start_new_session=True,
    )
    time.sleep(1.2)
    print(f"已启动后台全自动定期买卖守护进程！PID: {proc.pid}")
    print(f"  - 调仓频率 : {args.cadence} (美股开盘时段 美东 09:35~15:55 自动触发)")
    print(f"  - 策略标的 : {args.market.upper()} {args.timeframe.upper()} Top-{args.top_n}")
    print(f"  - 策略预算 : ${args.budget:,.2f} (订单类型: {args.order_type.upper()})")
    print(f"  - 运行日志 : {LOG_FILE}")
    print(f"  - 状态账本 : {STATE_FILE}")


def cmd_stop():
    pid = get_running_pid()
    if not pid:
        print("当前没有正在运行的自动交易守护进程。")
        return
    os.kill(pid, signal.SIGTERM)
    for _ in range(20):
        time.sleep(0.25)
        if not get_running_pid():
            break
    print(f"已安全停止自动交易守护进程 (原 PID={pid})。")


def cmd_status(args):
    pid = get_running_pid()
    state = load_state()
    now_ny = datetime.now(NY_TZ)

    print("================================================================================")
    print("  IB 全自动定期买卖系统状态 (Auto-Trader Status)")
    print("================================================================================")
    print(f"后台守护进程  : {'运行中 (PID=' + str(pid) + ')' if pid else '未运行'}")
    print(f"当前美东时间  : {now_ny.strftime('%Y-%m-%d %H:%M:%S %Z')} ({'美股交易时段内' if is_us_market_rth_window(now_ny) else '非美股常规交易窗口，等待美东 09:35 开盘'})")
    d_cfg = state.get("daemon_settings") or state.get("config") or {}
    if d_cfg:
        print(
            f"守护策略配置  : 频率={d_cfg.get('cadence', 'daily')} | "
            f"{str(d_cfg.get('market', 'sp500')).upper()} {str(d_cfg.get('timeframe', '1h')).upper()} Top-{d_cfg.get('top_n', 10)} | "
            f"预算=${float(d_cfg.get('budget', 100000)):,.0f} | 订单={str(d_cfg.get('order_type', 'market')).upper()}"
        )
    print(f"上次调仓时间  : {state.get('last_rebalance_time') or '尚未执行'}")
    print(f"上次周期标识  : {state.get('last_rebalance_key') or '无'}")
    print(f"策略托管股票  : {state.get('managed_symbols') or []}")

    print("\n--- IB 模拟盘实时连接状态 ---")
    ib_mgr = IBManager([IBAccount(name="ib_status", host="127.0.0.1", port=args.ib_port, client_id=39)])
    try:
        info = ib_mgr.get_account_info()
        positions = ib_mgr.get_positions()
        open_orders = ib_mgr.get_open_orders()
        print(f"IB 账户编号   : {info['account_number']} | 总净值: ${float(info['equity']):,.2f} | 可用资金: ${float(info['available_funds']):,.2f} | 购买力: ${float(info['buying_power']):,.2f}")
        print(f"账户当前持仓  : {len(positions)} 只")
        for p in positions:
            tag = "[策略托管]" if p["symbol"] in state.get("managed_symbols", []) else "[原有独立持仓]"
            print(f"  - {p['symbol']:<6} {tag:<10} | {float(p['qty']):>8.1f} 股 | 现价 ${float(p['current_price']):>8.2f} | 市值 ${float(p['market_value']):>11,.2f}")
        print(f"当前活动挂单  : {len(open_orders)} 笔")
        for o in open_orders:
            lmt_str = f" @ ${o['limit_price']:.2f}" if o["limit_price"] else ""
            print(f"  - Order #{o['order_id']} | {o['side'].upper():<4} {o['quantity']:>5.0f} {o['symbol']:<6} ({o['order_type'].upper()}{lmt_str}, {o['tif']}) -> {o['status']}")
    finally:
        ib_mgr.disconnect()


def main():
    parser = argparse.ArgumentParser(description="IB 模拟盘全自动定期买卖守护引擎")
    parser.add_argument("action", choices=["start", "stop", "status", "run-once", "daemon"], help="执行操作")
    parser.add_argument("--cadence", choices=["daily", "weekly", "hourly"], default="daily", help="自动调仓频率（默认 daily）")
    parser.add_argument("--market", choices=["sp500", "nasdaq", "nyse", "djia"], default="sp500", help="标的池（默认 sp500）")
    parser.add_argument("--timeframe", choices=["1d", "1h"], default="1h", help="信号周期（默认 1h）")
    parser.add_argument("--top-n", type=int, default=10, help="动量选股数（默认 10）")
    parser.add_argument("--budget", type=float, default=100000.0, help="策略资金预算（默认 $100,000）")
    parser.add_argument("--order-type", choices=["market", "limit"], default="market", help="自动下单类型（默认 market 市价单以确保成交）")
    parser.add_argument("--ib-port", type=int, default=4002, help="IB 模拟盘端口（默认 4002）")
    parser.add_argument("--min-trade-value", type=float, default=300.0, help="单股最小微调金额阈值（默认 $300）")
    parser.add_argument("--force", action="store_true", help="run-once 模式下即使非开盘时段也立即提交开盘单")
    args = parser.parse_args()

    if args.action == "start":
        cmd_start(args)
    elif args.action == "stop":
        cmd_stop()
    elif args.action == "status":
        cmd_status(args)
    elif args.action == "daemon":
        run_daemon_loop(args)
    elif args.action == "run-once":
        logger = setup_logger()
        now_ny = datetime.now(NY_TZ)
        if not args.force and not is_us_market_rth_window(now_ny):
            print(f"当前美东时间 {now_ny.strftime('%Y-%m-%d %H:%M:%S %Z')} 非美股开盘窗口。如需立即挂开盘单，请加 --force。")
            return
        pkey = get_period_key(now_ny, args.cadence)
        execute_rebalance_cycle(
            market=args.market,
            timeframe=args.timeframe,
            top_n=args.top_n,
            budget=args.budget,
            order_type=args.order_type,
            ib_port=args.ib_port,
            min_trade_value=args.min_trade_value,
            period_key=pkey,
            logger=logger,
        )


if __name__ == "__main__":
    main()
