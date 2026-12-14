#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IB 期货手工试单与权限诊断工具（Interactive Brokers futures order sandbox）
=====================================================================

设计目标：用**最小风险**的一笔期货成交，把 IB 账户的期货链路打通并验证
（合约解析 → 行情权限 → 保证金口径 → 下单 → 成交 → 平仓），
同时把 IB 返回的错误码翻译成"该去 Client Portal 点什么"。

与仓库现有模块的关系（刻意低耦合）：
- 不改 ``src/trading/ib_manager.py``：那个类只支持 ``Stock``（SMART 路由），
  期货必须走真实清算所（CME / CBOT / NYMEX / COMEX）且带合约月份，硬塞进去会污染股票主链路。
- 合约链解析思路与 ``scripts/download_index_futures_1h.py`` 一致（空交易所查询 + 回写清算所）。

子命令
------
  check      权限 / 合约链 / 行情 / 历史深度 / 保证金 五项体检（不下单）
  quote      单合约报价 + 一手保证金与佣金预估
  order      下单（**默认 dry-run 只打印计划**，必须显式 --execute 才提交）
  positions  查看期货持仓（含乘数、名义市值）
  close      按当前持仓反向市价平仓（**同样默认 dry-run**）

典型用法（IB Gateway 模拟盘 4002）
---------------------------------
  PY=/home/css/miniconda3/bin/python3

  # 1) 体检：能不能拿到合约、能不能读行情、一手保证金多少
  $PY scripts/ib_futures_trade.py check --symbol MES

  # 2) 报价与保证金
  $PY scripts/ib_futures_trade.py quote --symbol MES

  # 3) 试单（先看计划，不提交）
  $PY scripts/ib_futures_trade.py order --symbol MES --side buy --qty 1

  # 4) 真的提交一手微型合约（限价单，挂近月，偏离 0.75% 以内会成交）
  $PY scripts/ib_futures_trade.py order --symbol MES --side buy --qty 1 \
      --order-type limit --limit-offset-pct 0.75 --execute

  # 5) 看持仓 → 平掉
  $PY scripts/ib_futures_trade.py positions --symbol MES
  $PY scripts/ib_futures_trade.py close --symbol MES --execute

安全护栏
--------
- 端口 4002 / 7497 视为模拟盘；其他端口必须是 ``--allow-live`` 才继续。
- ``order`` / ``close`` 默认 dry-run；``--execute`` 才会真的 ``placeOrder``。
- ``--max-qty`` 默认 5，防止手滑把数量写成 500。
- 期货没有"股"的概念：``--qty`` 是**合约张数**（contracts），1 张 MES 名义约 5 × 指数点位。

中文提示里的英文术语释义
------------------------
  multiplier      合约乘数（每 1 点价格变动对应多少美元）
  min tick        最小变动价位（ES/MES 为 0.25 点）
  margin          保证金（开一手占用的资金，随波动率动态调整）
  front month     近月/主力合约（流动性最好、最先到期）
  roll            换月（平掉近月、开到远月）
  RTH             Regular Trading Hours，常规交易时段
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_IB_HOST = "127.0.0.1"
FALLBACK_IB_PORT = 4002         # 自动探测失败时的兜底：4002 = IB Gateway 模拟盘
DEFAULT_CLIENT_ID = 92          # 避开 1（ib_manager）与 89（下载脚本）
PAPER_PORTS = (4000, 4002, 7497)   # 4000 = 本机 IB Gateway 自定义模拟端口
LIVE_PORTS = (4001, 7496)
JTS_INI_PATH = Path.home() / "Jts" / "jts.ini"

# 品种定义：exchange 必须是真实清算所（期货不能用 SMART 路由）
# margin_hint 仅为量级参考（美元/张），真实值由 whatIfOrder 现算
FUTURES: Dict[str, Dict[str, Any]] = {
    # ---- 微型股指（推荐先用这个练手，1 张保证金 ≈ 1300~4000 美元）----
    "MES": {"exchange": "CME", "name": "微型 E-mini 标普500", "margin_hint": 1600},
    "MNQ": {"exchange": "CME", "name": "微型 E-mini 纳指100", "margin_hint": 3000},
    "MYM": {"exchange": "CBOT", "name": "微型 E-mini 道指", "margin_hint": 1300},
    "M2K": {"exchange": "CME", "name": "微型 E-mini 罗素2000", "margin_hint": 900},
    # ---- 标准股指（1 张保证金 ≈ 1.5~3 万美元，别拿来试单）----
    "ES": {"exchange": "CME", "name": "E-mini 标普500", "margin_hint": 16000},
    "NQ": {"exchange": "CME", "name": "E-mini 纳指100", "margin_hint": 30000},
    "YM": {"exchange": "CBOT", "name": "E-mini 道指", "margin_hint": 13000},
    "RTY": {"exchange": "CME", "name": "E-mini 罗素2000", "margin_hint": 9000},
    # ---- 能源 ----
    "MCL": {"exchange": "NYMEX", "name": "微型 WTI 原油", "margin_hint": 700},
    "CL": {"exchange": "NYMEX", "name": "WTI 原油", "margin_hint": 7000},
    "NG": {"exchange": "NYMEX", "name": "天然气", "margin_hint": 2000},
    # ---- 贵金属 ----
    "MGC": {"exchange": "COMEX", "name": "微型黄金", "margin_hint": 1500},
    "GC": {"exchange": "COMEX", "name": "黄金", "margin_hint": 15000},
    "SIL": {"exchange": "COMEX", "name": "微型白银", "margin_hint": 2000},
    "HG": {"exchange": "COMEX", "name": "铜", "margin_hint": 6000},
    # ---- 利率 ----
    "ZN": {"exchange": "CBOT", "name": "10 年期美债", "margin_hint": 2200},
    "ZB": {"exchange": "CBOT", "name": "30 年期美债", "margin_hint": 4000},
    "ZF": {"exchange": "CBOT", "name": "5 年期美债", "margin_hint": 1600},
    "SR3": {"exchange": "CME", "name": "3 个月 SOFR", "margin_hint": 1200},
    # ---- 农产品 ----
    "ZC": {"exchange": "CBOT", "name": "玉米", "margin_hint": 2000},
    "ZS": {"exchange": "CBOT", "name": "大豆", "margin_hint": 3500},
    "ZW": {"exchange": "CBOT", "name": "小麦", "margin_hint": 3000},
    # ---- 加密 ----
    "MBT": {"exchange": "CME", "name": "微型比特币", "margin_hint": 5000},
}


# ---------------------------------------------------------------------------
# IB 错误码 → 中文处置建议（体检时最有用的部分）
# ---------------------------------------------------------------------------
ERROR_HINTS: Dict[int, str] = {
    200: "证券定义缺失：多为未开通该交易所期货权限，或数据场断开（错误 2103/2105）",
    321: "合约不合法：交易所（exchange）填错，或合约月份已到期",
    354: "行情订阅缺失：Client Portal → Settings → Market Data Subscriptions 里没有该交易所期货包",
    10167: "模拟账户不支持该品种的实时行情：可改用延迟数据，或同步模拟账户权限",
    10197: "无市场数据订阅（No market data during competing live session）",
    10314: "历史数据参数不合法：换月日期/时区格式不被接受",
    162: "历史数据会话冲突：同一账户有另一台设备（手机 App）在登录，需先登出",
    10168: "请求超时：行情服务器忙，重试或降低频率",
    10148: "订单在等待下一轮询价/模拟账户整点撮合",
    10349: "订单被 IB 自动取消：常见于 TIF=DAY 且已过当日收盘",
}


class IBErrorCollector:
    """收集 IB 实质性错误（过滤 21xx 连接状态类噪音），供体检报告使用。"""

    IGNORED_CODES = {2100, 2101, 2103, 2104, 2105, 2106, 2107, 2108, 2109, 2119, 2158, 2102}

    def __init__(self, ib) -> None:
        self.messages: List[str] = []
        self.codes: List[int] = []
        ib.errorEvent += self._on_error

    def _on_error(self, *args) -> None:
        if len(args) >= 3:
            code, msg = args[1], args[2]
            try:
                code_int = int(code)
            except (TypeError, ValueError):
                code_int = 0
            if code_int in self.IGNORED_CODES:
                return
            self.codes.append(code_int)
            hint = ERROR_HINTS.get(code_int, "")
            self.messages.append(f"IB错误 {code_int}: {msg}" + (f"  → {hint}" if hint else ""))

    def drain(self) -> List[str]:
        msgs, self.messages = self.messages, []
        return msgs


# ---------------------------------------------------------------------------
# 连接
# ---------------------------------------------------------------------------
def detect_gateway_settings() -> Dict[str, Any]:
    """从本机 ``~/Jts/jts.ini`` 读出 IB Gateway 的 API 端口与交易模式。

    实测本机 ``LocalServerPort=4000``（不是常见的 4002），写死端口必然连不上，
    所以这里优先读配置文件；读不到才退回 4002。``tradingMode`` 中 p=paper，l=live。
    """
    info: Dict[str, Any] = {"port": None, "trading_mode": None, "source": "fallback"}
    if not JTS_INI_PATH.exists():
        return info
    try:
        text = JTS_INI_PATH.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return info

    section = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].lower()
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().lower()
        value = value.strip()
        if section == "ibgateway" and key == "localserverport":
            try:
                info["port"] = int(value)
                info["source"] = str(JTS_INI_PATH)
            except ValueError:
                pass
        elif section == "logon" and key == "tradingmode":
            info["trading_mode"] = value.lower()
    return info


@dataclass
class ConnectionConfig:
    host: str = DEFAULT_IB_HOST
    port: int = FALLBACK_IB_PORT
    client_id: int = DEFAULT_CLIENT_ID
    timeout: float = 20.0
    is_paper: bool = True

    @classmethod
    def build(cls, host: str, port: Optional[int], client_id: int) -> "ConnectionConfig":
        """构造连接配置，端口/模拟盘判定按「显式参数 > jts.ini > 兜底 4002」的优先级。"""
        detected = detect_gateway_settings()
        resolved_port = int(port) if port else int(detected["port"] or FALLBACK_IB_PORT)
        if resolved_port in LIVE_PORTS:
            is_paper = False
        elif resolved_port in PAPER_PORTS:
            is_paper = True
        else:
            # 自定义端口只能靠 jts.ini 的 tradingMode 判断，读不到就按实盘处理（保守）
            is_paper = detected["trading_mode"] == "p"
        return cls(host=host, port=resolved_port, client_id=client_id, is_paper=is_paper)


def connect_ib(cfg: ConnectionConfig, allow_live: bool):
    """建立 IB 连接并做实盘护栏校验。"""
    from ib_insync import IB

    if not cfg.is_paper and not allow_live:
        raise SystemExit(
            f"端口 {cfg.port} 判定为实盘（live）。确认要用真钱下单请显式加 --allow-live。"
        )

    ib = IB()
    print(f"正在连接 IB {cfg.host}:{cfg.port} (clientId={cfg.client_id}) ...")
    try:
        ib.connect(cfg.host, cfg.port, clientId=cfg.client_id, timeout=int(cfg.timeout))
    except Exception as exc:  # noqa: BLE001
        detected = detect_gateway_settings()
        raise SystemExit(
            f"连接失败：{type(exc).__name__}: {exc}\n"
            f"  本机 jts.ini 记录的 API 端口：{detected['port'] or '未读到'}"
            f"（交易模式 {detected['trading_mode'] or '未知'}）\n"
            "  处置：① 先启动 IB Gateway 并完成登录（仅端口监听不代表已登录）；\n"
            "        ② 端口不一致就加 --ib-port <端口>；\n"
            "        ③ 网关/IBKR 设置里需勾选 Enable ActiveX and Socket Clients，并信任 127.0.0.1。"
        )
    ib.RequestTimeout = 15
    ib.sleep(1.0)
    mode = "模拟盘（paper）" if cfg.is_paper else "实盘（live）⚠️"
    accounts = ib.managedAccounts() or []
    print(f"已连接：{mode}，托管账户 {accounts}")
    return ib


# ---------------------------------------------------------------------------
# 合约解析
# ---------------------------------------------------------------------------
def _parse_expiry(contract) -> Optional[date]:
    """从 lastTradeDateOrContractMonth 解析到期日（兼容 YYYYMM / YYYYMMDD 两种格式）。"""
    raw = str(getattr(contract, "lastTradeDateOrContractMonth", "") or "").strip()
    if not raw:
        return None
    try:
        if len(raw) >= 8 and raw[:8].isdigit():
            return datetime.strptime(raw[:8], "%Y%m%d").date()
        if len(raw) == 6 and raw.isdigit():
            # 只给月份时取该月最后一天（保守：不会早于真实到期日很久）
            return (datetime.strptime(raw + "01", "%Y%m%d") + timedelta(days=31)).date().replace(day=1) - timedelta(days=1)
    except ValueError:
        return None
    return None


def list_contract_months(
    ib, symbol: str, collector: IBErrorCollector
) -> Tuple[List[Dict[str, Any]], str]:
    """列出该品种所有可交易月度合约（每月取到期日最晚的那一张 = 月度标准合约）。

    返回 (月份列表, 实际使用的交易所)。空交易所查询最可靠（显式 GLOBEX 在部分网关报 200）。
    """
    from ib_insync import Future

    spec = FUTURES[symbol]
    req_exchange = spec["exchange"]

    details = []
    for exch in ("", req_exchange):
        probe = Future(symbol, exchange=exch, currency="USD", includeExpired=False)
        try:
            details = ib.reqContractDetails(probe)
        except Exception:  # noqa: BLE001
            details = []
        time.sleep(0.4)
        collector.drain()
        if details:
            break

    if not details:
        raise SystemExit(
            f"拿不到 {symbol} 的任何合约定义（Error 200）。逐项排查：\n"
            f"  ① Client Portal → Settings → Account Settings → Trading Permissions 是否勾选 Futures 的 {req_exchange}；\n"
            "  ② 模拟账户权限是否同步（Paper Trading Account → 同步/重置配置）；\n"
            "  ③ 网关是否连上美国数据场（日志出现 2103/2105 broken 时先关掉 Clash 等 TUN 代理）。"
        )

    # 按「合约月份」聚合，同一月份里取到期日最晚的一张 → 月度标准合约（避开周合约）
    by_month: Dict[str, Dict[str, Any]] = {}
    for detail in details:
        contract = detail.contract
        expiry = _parse_expiry(contract)
        if expiry is None:
            continue
        month_key = str(getattr(contract, "lastTradeDateOrContractMonth", ""))[:6]
        prev = by_month.get(month_key)
        if prev is None or expiry > prev["expiry"]:
            by_month[month_key] = {
                "month": month_key,
                "expiry": expiry,
                "contract": contract,
                "multiplier": getattr(detail, "multiplier", "") or getattr(contract, "multiplier", ""),
                "min_tick": getattr(detail, "minTick", None),
                "trading_class": getattr(contract, "tradingClass", ""),
            }

    months = sorted(by_month.values(), key=lambda item: item["expiry"])
    for item in months:
        # 空交易所查出来的合约可能挂着 QBALGO 等路由交易所，下单/查行情必须回写清算所
        item["contract"].exchange = req_exchange
    return months, req_exchange


def select_contract(
    ib,
    collector: IBErrorCollector,
    symbol: str,
    month: Optional[str],
    days_before_expiry: int,
) -> Dict[str, Any]:
    """选合约：显式 --month 优先，否则取「距到期 > days_before_expiry」的最早月份（近月主力）。"""
    months, exchange = list_contract_months(ib, symbol, collector)

    if month:
        picked = next((m for m in months if m["month"] == month), None)
        if picked is None:
            available = ", ".join(m["month"] for m in months)
            raise SystemExit(f"{symbol} 没有 {month} 合约。可选：{available}")
        return {**picked, "exchange": exchange}

    today = date.today()
    safe = [m for m in months if m["expiry"] >= today + timedelta(days=days_before_expiry)]
    if not safe:
        raise SystemExit(
            f"{symbol} 所有合约都在 {days_before_expiry} 天内到期，换月窗口已到，请检查合约链。"
        )
    return {**safe[0], "exchange": exchange}


def qualify(ib, contract) -> Any:
    """qualifyContracts 拿到 conId（IB 内部唯一合约编号），失败则返回原合约。"""
    try:
        qualified = ib.qualifyContracts(contract)
        if qualified:
            return qualified[0]
    except Exception:  # noqa: BLE001
        pass
    return contract


def describe_contract(info: Dict[str, Any]) -> str:
    contract = info["contract"]
    return (
        f"{contract.localSymbol or contract.symbol}  "
        f"到期 {info['expiry']}  交易所 {contract.exchange}  "
        f"乘数 {info['multiplier'] or '?'}  最小变动 {info['min_tick']}"
    )


# ---------------------------------------------------------------------------
# 行情 / 保证金
# ---------------------------------------------------------------------------
def fetch_snapshot_price(ib, contract, collector: IBErrorCollector) -> Optional[float]:
    """取最新参考价：优先快照（reqTickers），不行再退回最近日线（延迟数据也可）。"""
    try:
        tickers = ib.reqTickers(contract)
        ib.sleep(0.5)
        if tickers:
            ticker = tickers[0]
            price = ticker.marketPrice()
            if price and price > 0 and price == price:  # 排除 NaN
                return float(price)
    except Exception:  # noqa: BLE001
        pass

    try:
        bars = ib.reqHistoricalData(
            contract,
            endDateTime="",
            durationStr="3 D",
            barSizeSetting="1 day",
            whatToShow="TRADES",
            useRTH=False,
            formatDate=1,
            timeout=15,
        )
        if bars:
            return float(bars[-1].close)
    except Exception:  # noqa: BLE001
        pass
    collector.drain()
    return None


def estimate_margin(ib, contract, quantity: int = 1) -> Dict[str, Any]:
    """用 whatIfOrder 现算开仓保证金与预估佣金（IB 官方口径，随波动率浮动）。"""
    from ib_insync import MarketOrder

    out: Dict[str, Any] = {}
    try:
        state = ib.whatIfOrder(contract, MarketOrder("BUY", quantity))
        ib.sleep(0.4)
        if state is not None:
            out = {
                "init_margin_change": _to_float(state.initMarginChange),
                "maint_margin_change": _to_float(state.maintMarginChange),
                "equity_with_loan_change": _to_float(state.equityWithLoanChange),
                "commission": _to_float(state.commission),
                "commission_currency": state.commissionCurrency,
            }
    except Exception as exc:  # noqa: BLE001
        out = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def _to_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def account_funds(ib) -> Dict[str, Any]:
    """读取账户可用资金/净值和期货相关字段（优先本地缓存，避免阻塞）。"""
    values: Dict[str, str] = {}
    for item in ib.accountValues():
        if item.currency in ("USD", "BASE", ""):
            if item.tag not in values or item.currency == "USD":
                values[item.tag] = item.value
    keys = [
        "NetLiquidation", "TotalCashValue", "AvailableFunds", "BuyingPower",
        "MaintMarginReq", "ExcessLiquidity", "FullInitMarginReq",
    ]
    return {k: values.get(k) for k in keys if k in values}


# ---------------------------------------------------------------------------
# 下单
# ---------------------------------------------------------------------------
def place_futures_order(
    ib,
    contract,
    side: str,
    quantity: int,
    order_type: str = "market",
    limit_price: Optional[float] = None,
    tif: str = "day",
    wait_seconds: int = 20,
) -> Dict[str, Any]:
    """提交期货订单并等待成交/超时，返回状态字典（不抛异常，交给上层打印）。"""
    from ib_insync import LimitOrder, MarketOrder

    action = "BUY" if side.lower() == "buy" else "SELL"
    if order_type == "limit":
        if limit_price is None:
            raise SystemExit("限价单必须提供 --limit-price 或 --limit-offset-pct")
        order = LimitOrder(action, quantity, round(float(limit_price), 6))
    else:
        order = MarketOrder(action, quantity)

    order.tif = tif.upper()
    order.transmit = True
    # 期货默认在 Globex 全天候撮合，不需要 outsideRth；这里保持 False 以免被误判

    trade = ib.placeOrder(contract, order)
    ib.sleep(0.8)

    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        status = (trade.orderStatus.status or "").lower()
        if status in ("filled", "cancelled", "apicancelled", "inactive"):
            break
        ib.sleep(0.7)

    fills = [
        {
            "time": str(f.execution.time),
            "price": f.execution.price,
            "shares": f.execution.shares,
            "commission": _to_float(f.commissionReport.commission) if f.commissionReport else None,
        }
        for f in trade.fills
    ]
    return {
        "order_id": trade.order.orderId,
        "perm_id": trade.order.permId,
        "status": trade.orderStatus.status,
        "filled": float(trade.orderStatus.filled or 0),
        "remaining": float(trade.orderStatus.remaining or 0),
        "avg_fill_price": _to_float(trade.orderStatus.avgFillPrice),
        "last_fill_price": _to_float(trade.orderStatus.lastFillPrice),
        "why_held": trade.orderStatus.whyHeld,
        "fills": fills,
        "trade": trade,
    }


def cancel_order(ib, trade) -> None:
    try:
        ib.cancelOrder(trade.order)
        ib.sleep(1.0)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# 子命令实现
# ---------------------------------------------------------------------------
def cmd_check(ib, args, collector: IBErrorCollector) -> None:
    print("\n" + "=" * 78)
    print("IB 期货链路体检")
    print("=" * 78)

    # 1) 账户资金
    funds = account_funds(ib)
    print("\n[1/5] 账户资金")
    if funds:
        for key, value in funds.items():
            print(f"      {key:22s} {value}")
    else:
        print("      读不到 accountValues（可能网关尚未完成账户同步）")

    # 2) 合约链
    print(f"\n[2/5] 合约链（{FUTURES[args.symbol]['name']} / {args.symbol}）")
    months, exchange = list_contract_months(ib, args.symbol, collector)
    print(f"      交易所 {exchange}，共 {len(months)} 个月度合约可交易")
    for item in months[:6]:
        marker = " ← 近月" if item is months[0] else ""
        print(f"      {item['month']}  到期 {item['expiry']}  乘数 {item['multiplier'] or '?'}{marker}")

    info = select_contract(ib, collector, args.symbol, args.month, args.days_before_expiry)
    contract = qualify(ib, info["contract"])
    print(f"      本次选中：{describe_contract({**info, 'contract': contract})}  conId={contract.conId}")

    # 3) 行情权限
    print("\n[3/5] 行情权限")
    price = fetch_snapshot_price(ib, contract, collector)
    if price:
        print(f"      最新参考价 {price}")
    else:
        print("      拿不到价格 → 大概率没有该交易所的行情订阅（看下面的错误码）")

    # 4) 历史数据深度
    print("\n[4/5] 历史数据深度（决定训练能拿到多少年）")
    for duration in ("1 M", "1 Y", "3 Y"):
        try:
            bars = ib.reqHistoricalData(
                contract, endDateTime="", durationStr=duration, barSizeSetting="1 day",
                whatToShow="TRADES", useRTH=False, formatDate=1, timeout=20,
            )
        except Exception:  # noqa: BLE001
            bars = []
        time.sleep(0.5)
        if bars:
            print(f"      请求 {duration:3s} → 返回 {len(bars):5d} 根，起始 {bars[0].date}")
        else:
            print(f"      请求 {duration:3s} → 0 根（超出订阅/合约链覆盖范围）")
        errors = collector.drain()
        for msg in errors:
            print(f"        {msg}")

    # 5) 保证金
    print("\n[5/5] 一手保证金（whatIfOrder 现算）")
    margin = estimate_margin(ib, contract, 1)
    if "error" in margin:
        print(f"      计算失败：{margin['error']}")
    else:
        for key, value in margin.items():
            print(f"      {key:24s} {value}")
    hint = FUTURES[args.symbol].get("margin_hint")
    if hint:
        print(f"      参考量级：约 {hint} 美元/张（实际以上面的 init_margin_change 为准）")

    print("\n体检结束。若要真正试单：order --symbol %s --side buy --qty 1 --execute" % args.symbol)


def cmd_quote(ib, args, collector: IBErrorCollector) -> None:
    info = select_contract(ib, collector, args.symbol, args.month, args.days_before_expiry)
    contract = qualify(ib, info["contract"])
    price = fetch_snapshot_price(ib, contract, collector)

    print("\n" + "=" * 78)
    print(f"报价：{FUTURES[args.symbol]['name']} ({args.symbol})")
    print("=" * 78)
    print(f"  合约      {describe_contract({**info, 'contract': contract})}")
    print(f"  conId     {contract.conId}")
    print(f"  参考价    {price if price else '不可用（无行情订阅或数据场断开）'}")

    margin = estimate_margin(ib, contract, args.qty)
    if "error" in margin:
        print(f"  保证金    计算失败：{margin['error']}")
    else:
        init = margin.get("init_margin_change") or 0.0
        print(f"  {args.qty} 张初始保证金  {init:.2f} USD")
        print(f"  {args.qty} 张维持保证金  {margin.get('maint_margin_change')}")
        print(f"  预估佣金  {margin.get('commission')} {margin.get('commission_currency') or ''}")
        if price:
            multiplier = float(info["multiplier"] or 0) or 1.0
            notional = price * multiplier * args.qty
            print(f"  名义市值  {notional:,.2f} USD（价格 × 乘数 {multiplier:g} × {args.qty} 张）")
            if init:
                print(f"  杠杆倍数  约 {notional / init:.1f} 倍")

    for msg in collector.drain():
        print(f"  {msg}")


def cmd_order(ib, args, collector: IBErrorCollector) -> None:
    if args.qty > args.max_qty:
        raise SystemExit(f"数量 {args.qty} 超过 --max-qty={args.max_qty} 护栏，请显式调高再试")

    info = select_contract(ib, collector, args.symbol, args.month, args.days_before_expiry)
    contract = qualify(ib, info["contract"])
    price = fetch_snapshot_price(ib, contract, collector)

    print("\n" + "=" * 78)
    print(f"下单计划：{args.side.upper()} {args.qty} 张 {args.symbol}")
    print("=" * 78)
    print(f"  合约      {describe_contract({**info, 'contract': contract})}")
    print(f"  参考价    {price}")
    print(f"  订单类型  {args.order_type}  TIF {args.tif.upper()}")

    limit_price: Optional[float] = None
    if args.order_type == "limit":
        if args.limit_price:
            limit_price = float(args.limit_price)
        elif price:
            offset = args.limit_offset_pct / 100.0
            # 买单往上让价、卖单往下让价，保证能成交
            limit_price = price * (1 + offset) if args.side.lower() == "buy" else price * (1 - offset)
        else:
            raise SystemExit("没有参考价，无法按百分比算限价，请直接给 --limit-price")
        print(f"  限价      {limit_price}")

    margin = estimate_margin(ib, contract, args.qty)
    if "error" not in margin:
        print(f"  初始保证金 {margin.get('init_margin_change')} USD   预估佣金 {margin.get('commission')}")

    for msg in collector.drain():
        print(f"  {msg}")

    if not args.execute:
        print("\n[dry-run] 未提交任何订单。确认无误后加 --execute 真正下单。")
        return

    result = place_futures_order(
        ib, contract, args.side, args.qty,
        order_type=args.order_type, limit_price=limit_price,
        tif=args.tif, wait_seconds=args.wait_seconds,
    )
    print("\n下单结果")
    print(f"  orderId {result['order_id']}  permId {result['perm_id']}  状态 {result['status']}")
    print(f"  成交 {result['filled']} 张 / 剩 {result['remaining']} 张   均价 {result['avg_fill_price']}")
    if result["why_held"]:
        print(f"  挂起原因 {result['why_held']}")
    for fill in result["fills"]:
        print(f"  成交明细 {fill['time']} {fill['price']} × {fill['shares']}  佣金 {fill['commission']}")

    pending = (result["status"] or "").lower() not in ("filled", "cancelled", "apicancelled", "inactive")
    if pending and args.cancel_unfilled:
        print("  未完全成交，按 --cancel-unfilled 撤单 ...")
        cancel_order(ib, result["trade"])
    elif pending:
        print("  订单仍挂着。撤单：重新运行本命令加 --cancel-unfilled，或在 TWS/Gateway 里手工撤。")

    for msg in collector.drain():
        print(f"  {msg}")


def cmd_positions(ib, args, collector: IBErrorCollector) -> None:
    print("\n" + "=" * 78)
    print("期货持仓")
    print("=" * 78)
    rows = []
    for pos in ib.positions():
        contract = pos.contract
        if str(getattr(contract, "secType", "")) != "FUT":
            continue
        if args.symbol and str(contract.symbol).upper() != args.symbol.upper():
            continue
        multiplier = float(getattr(contract, "multiplier", 0) or 0) or 1.0
        rows.append(
            {
                "contract": contract.localSymbol or contract.symbol,
                "month": str(getattr(contract, "lastTradeDateOrContractMonth", "")),
                "qty": float(pos.position),
                "avg_cost": float(pos.avgCost),
                "multiplier": multiplier,
                "notional": float(pos.position) * float(pos.avgCost) * multiplier,
                "account": pos.account,
            }
        )

    if not rows:
        print("  （无期货持仓）")
    else:
        for row in rows:
            print(
                f"  {row['contract']:12s} {row['month']:8s} 数量 {row['qty']:+7.2f} 张  "
                f"均价 {row['avg_cost']:,.4f}  乘数 {row['multiplier']:g}  "
                f"名义 {row['notional']:,.2f} USD  账户 {row['account']}"
            )

    open_trades = [t for t in ib.openTrades() if str(getattr(t.contract, "secType", "")) == "FUT"]
    if open_trades:
        print("\n  期货挂单：")
        for trade in open_trades:
            print(
                f"    #{trade.order.orderId} {trade.contract.localSymbol:12s} "
                f"{trade.order.action} {trade.order.totalQuantity} "
                f"{trade.order.orderType} {trade.orderStatus.status}"
            )
    for msg in collector.drain():
        print(f"  {msg}")


def cmd_close(ib, args, collector: IBErrorCollector) -> None:
    targets = []
    for pos in ib.positions():
        contract = pos.contract
        if str(getattr(contract, "secType", "")) != "FUT":
            continue
        if args.symbol and str(contract.symbol).upper() != args.symbol.upper():
            continue
        if abs(float(pos.position)) < 1e-9:
            continue
        targets.append((contract, float(pos.position)))

    if not targets:
        print("没有需要平的期货持仓。")
        return

    print("\n" + "=" * 78)
    print("平仓计划")
    print("=" * 78)
    for contract, position in targets:
        side = "sell" if position > 0 else "buy"
        qty = int(abs(position))
        print(f"  {contract.localSymbol or contract.symbol}: 持仓 {position:+.0f} 张 → {side.upper()} {qty} 张市价")

    if not args.execute:
        print("\n[dry-run] 未提交。确认后加 --execute。")
        return

    for contract, position in targets:
        side = "sell" if position > 0 else "buy"
        qty = int(abs(position))
        result = place_futures_order(ib, contract, side, qty, wait_seconds=args.wait_seconds)
        print(f"  {contract.localSymbol or contract.symbol}: 状态 {result['status']} 成交 {result['filled']} 张 均价 {result['avg_fill_price']}")
    for msg in collector.drain():
        print(f"  {msg}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="IB 期货手工试单与权限诊断工具（默认模拟盘、默认 dry-run）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("action", choices=["check", "quote", "order", "positions", "close"],
                        help="check=体检 / quote=报价 / order=下单 / positions=持仓 / close=平仓")
    parser.add_argument("--symbol", default="MES",
                        help=f"期货品种（默认 MES 微型标普500），可选：{', '.join(FUTURES)}")
    parser.add_argument("--month", default=None,
                        help="指定合约月份 YYYYMM（默认自动选近月主力）")
    parser.add_argument("--days-before-expiry", type=int, default=10,
                        help="近月合约距到期不足该天数则自动跳下一月（默认 10 天，避免换月风险）")

    group = parser.add_argument_group("连接")
    group.add_argument("--ib-host", default=DEFAULT_IB_HOST, help=f"IB 主机（默认 {DEFAULT_IB_HOST}）")
    group.add_argument("--ib-port", type=int, default=None,
                       help="IB 端口（默认从 ~/Jts/jts.ini 的 LocalServerPort 读，读不到用 4002）")
    group.add_argument("--ib-client-id", type=int, default=DEFAULT_CLIENT_ID,
                       help=f"clientId（默认 {DEFAULT_CLIENT_ID}，避开其他脚本）")
    group.add_argument("--allow-live", action="store_true", help="允许连接实盘端口（危险，需显式确认）")

    group = parser.add_argument_group("下单")
    group.add_argument("--side", default="buy", choices=["buy", "sell"], help="方向（默认 buy）")
    group.add_argument("--qty", type=int, default=1, help="合约张数（默认 1；期货没有'股'）")
    group.add_argument("--max-qty", type=int, default=5, help="数量护栏（默认 5 张）")
    group.add_argument("--order-type", default="market", choices=["market", "limit"], help="订单类型")
    group.add_argument("--limit-price", type=float, default=None, help="限价（绝对价格）")
    group.add_argument("--limit-offset-pct", type=float, default=0.5,
                       help="限价相对参考价的让价百分比（默认 0.5%%，买单往上让）")
    group.add_argument("--tif", default="day", help="有效期 DAY / GTC（默认 DAY）")
    group.add_argument("--wait-seconds", type=int, default=20, help="等待成交秒数（默认 20）")
    group.add_argument("--cancel-unfilled", action="store_true", help="未完全成交则撤单")
    group.add_argument("--execute", action="store_true", help="真正提交订单（不加则只打印计划）")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    symbol = args.symbol.upper()
    if symbol not in FUTURES:
        raise SystemExit(f"未知期货品种 {symbol}。可选：{', '.join(FUTURES)}")
    args.symbol = symbol

    cfg = ConnectionConfig.build(args.ib_host, args.ib_port, args.ib_client_id)
    ib = connect_ib(cfg, allow_live=args.allow_live)
    collector = IBErrorCollector(ib)

    try:
        handlers = {
            "check": cmd_check,
            "quote": cmd_quote,
            "order": cmd_order,
            "positions": cmd_positions,
            "close": cmd_close,
        }
        handlers[args.action](ib, args, collector)
    finally:
        ib.disconnect()


if __name__ == "__main__":
    main()
