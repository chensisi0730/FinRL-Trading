"""
Interactive Brokers (IB) Trading Manager Module
=============================================

基于 ib_insync 实现 IB TWS / IB Gateway 模拟盘与实盘交易管理，
接口完全对齐 AlpacaManager，可直接配合 TradeExecutor 使用：
- 连接管理与超时保护（默认支持 IB Gateway 模拟盘端口 4002 与 TWS 模拟盘端口 7497）
- 账户净值、现金、购买力与持仓查询（支持本地网关缓存读取，防止远端短暂断线阻塞）
- 市价单 / 限价单 / 止损单下单、挂单查询、撤单与成交等待
- 目标权重组合再平衡（支持 dry_run 预览、独立资金预算 capital_budget 与非策略持仓保护）
"""

import logging
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from ib_insync import IB, LimitOrder, MarketOrder, Stock, StopOrder

try:
    from .alpaca_manager import OrderRequest, OrderResponse
except ImportError:
    from alpaca_manager import OrderRequest, OrderResponse

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_DAILY_TICKERS_DIR = PROJECT_ROOT / "data" / "top20_10y" / "tickers"


@dataclass
class IBAccount:
    """Interactive Brokers 连接配置。"""

    name: str = "default"
    host: str = "127.0.0.1"
    port: int = 4002  # 4002: IB Gateway Paper, 7497: TWS Paper
    client_id: int = 1
    account_id: Optional[str] = None  # 为空时自动使用第一个托管账户
    request_timeout: float = 10.0

    @property
    def is_paper(self) -> bool:
        return self.port in (4002, 7497)


def create_ib_account_from_env(name: str = "default") -> IBAccount:
    """从环境变量创建 IBAccount 配置。"""
    load_dotenv()
    host = os.getenv("IB_HOST", "127.0.0.1")
    port = int(os.getenv("IB_PORT", "4002"))
    client_id = int(os.getenv("IB_CLIENT_ID", "1"))
    account_id = os.getenv("IB_ACCOUNT_ID") or None
    return IBAccount(
        name=name,
        host=host,
        port=port,
        client_id=client_id,
        account_id=account_id,
    )


class IBManager:
    """Interactive Brokers 交易管理器（接口兼容 AlpacaManager）。"""

    def __init__(self, accounts: Optional[List[IBAccount]] = None):
        if not accounts:
            accounts = [create_ib_account_from_env()]
        self.accounts: Dict[str, IBAccount] = {acc.name: acc for acc in accounts}
        self.current_account: IBAccount = list(self.accounts.values())[0]
        self._clients: Dict[str, IB] = {}
        self._trades: Dict[str, Any] = {}
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    @staticmethod
    def to_ib_symbol(symbol: str) -> str:
        """将常见美股代码（如 BRK-B / BRK.B）转换为 IB 格式（BRK B）。"""
        return symbol.strip().replace("-", " ").replace(".", " ")

    @staticmethod
    def from_ib_symbol(symbol: str) -> str:
        """将 IB 代码格式转回标准连字符格式。"""
        return symbol.strip().replace(" ", "-")

    def get_available_accounts(self) -> List[str]:
        """返回已配置的账户名称列表。"""
        return list(self.accounts.keys())

    def _get_account(self, account_name: Optional[str] = None) -> IBAccount:
        if account_name is None:
            return self.current_account
        if account_name not in self.accounts:
            # 若传入 'default' 但仅配置了一个账户，则回退至当前账户
            if account_name == "default" and len(self.accounts) == 1:
                return self.current_account
            raise ValueError(f"Account '{account_name}' not found")
        return self.accounts[account_name]

    def set_account(self, account_name: str):
        """切换当前活动账户。"""
        self.current_account = self._get_account(account_name)
        self.logger.info(f"Switched IB account to: {self.current_account.name}")

    def connect(self, account_name: Optional[str] = None, timeout: int = 25) -> IB:
        """确保连接到 IB TWS / IB Gateway，并在连接完成后启用请求超时保护。"""
        acc = self._get_account(account_name)
        ib = self._clients.get(acc.name)
        if ib is not None and ib.isConnected():
            return ib

        ib = IB()
        # 连接阶段不设过短的 RequestTimeout，防止 IB Gateway 同步已完成订单时超时
        ib.connect(acc.host, acc.port, clientId=acc.client_id, timeout=timeout)
        ib.RequestTimeout = acc.request_timeout
        ib.sleep(0.5)
        if not acc.account_id:
            managed = ib.managedAccounts()
            if managed:
                acc.account_id = managed[0]
        self._clients[acc.name] = ib
        self.logger.info(
            f"Connected to IB ({acc.host}:{acc.port}, clientId={acc.client_id}, account={acc.account_id})"
        )
        return ib

    def disconnect(self, account_name: Optional[str] = None):
        """断开 IB 连接。"""
        if account_name is not None:
            ib = self._clients.pop(account_name, None)
            if ib is not None and ib.isConnected():
                ib.disconnect()
            return
        for ib in self._clients.values():
            if ib.isConnected():
                ib.disconnect()
        self._clients.clear()

    def _qualify_stock(self, ib: IB, symbol: str) -> Stock:
        contract = Stock(self.to_ib_symbol(symbol), "SMART", "USD")
        try:
            qualified = ib.qualifyContracts(contract)
            if qualified:
                return qualified[0]
        except Exception as exc:
            self.logger.warning(f"qualifyContracts 超时或异常 ({symbol}): {exc}，回退基础美股合约")
        return contract

    def get_account_info(self, account_name: Optional[str] = None) -> Dict[str, Any]:
        """获取账户摘要信息（优先从 accountValues 本地缓存读取，避免阻塞）。"""
        acc = self._get_account(account_name)
        ib = self.connect(acc.name)

        values: Dict[str, str] = {}
        # 优先使用连接后自动同步的 accountValues 缓存
        acc_vals = ib.accountValues(acc.account_id or "")
        if not acc_vals:
            ib.sleep(1.0)
            acc_vals = ib.accountValues(acc.account_id or "")

        for item in acc_vals:
            if item.currency in ("USD", "BASE", "") and (not acc.account_id or item.account == acc.account_id):
                # 优先保留 USD 计价字段
                if item.tag not in values or item.currency == "USD":
                    values[item.tag] = item.value

        if "NetLiquidation" not in values:
            try:
                for item in ib.accountSummary(acc.account_id or ""):
                    if not acc.account_id or item.account == acc.account_id:
                        values[item.tag] = item.value
            except Exception as exc:
                self.logger.warning(f"accountSummary 请求超时或失败: {exc}")

        def _f(key: str, default: float = 0.0) -> float:
            try:
                return float(values.get(key, default))
            except (TypeError, ValueError):
                return default

        net_liq = _f("NetLiquidation", 0.0)
        cash = _f("TotalCashValue", 0.0)
        buying_power = _f("BuyingPower", max(net_liq, cash))
        avail_funds = _f("AvailableFunds", cash)

        return {
            "account_number": acc.account_id or "",
            "status": "ACTIVE",
            "currency": "USD",
            "equity": str(net_liq),
            "portfolio_value": str(net_liq),
            "cash": str(cash),
            "buying_power": str(buying_power),
            "available_funds": str(avail_funds),
            "is_paper": acc.is_paper,
            "raw_summary": values,
        }

    def get_portfolio_value(self, account_name: Optional[str] = None) -> float:
        """获取账户总净值（NetLiquidation）。"""
        info = self.get_account_info(account_name)
        return float(info.get("portfolio_value", 0.0))

    def get_positions(self, account_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """获取当前持仓列表（字段兼容 AlpacaManager）。"""
        acc = self._get_account(account_name)
        ib = self.connect(acc.name)
        portfolio_items = ib.portfolio(acc.account_id or "")

        positions: List[Dict[str, Any]] = []
        if portfolio_items:
            for p in portfolio_items:
                if abs(p.position) < 1e-9:
                    continue
                sym = self.from_ib_symbol(p.contract.symbol)
                positions.append(
                    {
                        "symbol": sym,
                        "qty": str(p.position),
                        "avg_entry_price": str(p.averageCost),
                        "current_price": str(p.marketPrice),
                        "market_value": str(p.marketValue),
                        "unrealized_pl": str(p.unrealizedPNL),
                        "realized_pl": str(p.realizedPNL),
                    }
                )
        else:
            for pos in ib.positions(acc.account_id or ""):
                if abs(pos.position) < 1e-9:
                    continue
                sym = self.from_ib_symbol(pos.contract.symbol)
                positions.append(
                    {
                        "symbol": sym,
                        "qty": str(pos.position),
                        "avg_entry_price": str(pos.avgCost),
                        "current_price": str(pos.avgCost),
                        "market_value": str(float(pos.position) * float(pos.avgCost)),
                        "unrealized_pl": "0.0",
                        "realized_pl": "0.0",
                    }
                )
        return positions

    @staticmethod
    def _get_local_cached_price(symbol: str) -> Optional[float]:
        """从本地 data/top20_10y/tickers/<SYMBOL>.csv 快速读取最新收盘价作为参考回退。"""
        csv_file = LOCAL_DAILY_TICKERS_DIR / f"{symbol}.csv"
        if csv_file.exists():
            try:
                df = pd.read_csv(csv_file, usecols=["close"])
                if not df.empty:
                    val = float(df["close"].iloc[-1])
                    if val > 0:
                        return val
            except Exception:
                pass
        return None

    def get_latest_price(
        self, symbol: str, account_name: Optional[str] = None, prefer_local_fallback: bool = True
    ) -> Optional[float]:
        """获取标的最新参考价格（优先账户持仓市价 -> 本地最新日线收盘价/IB快照）。"""
        # 1. 若已在持仓中且有最新 marketPrice，直接使用
        try:
            for pos in self.get_positions(account_name):
                if pos["symbol"] == symbol and float(pos["current_price"]) > 0:
                    return float(pos["current_price"])
        except Exception:
            pass

        # 2. 如果开启快速本地回退（盘前/休市/批量算单极快）
        if prefer_local_fallback:
            local_p = self._get_local_cached_price(symbol)
            if local_p:
                return local_p

        # 3. 请求 IB 快照或最近日线
        acc = self._get_account(account_name)
        ib = self.connect(acc.name)
        contract = self._qualify_stock(ib, symbol)

        try:
            ticker_data = ib.reqMktData(contract, "", True, False)
            ib.sleep(0.8)
            price = ticker_data.marketPrice()
            if price is not None and not math.isnan(price) and price > 0:
                return float(price)
        except Exception:
            pass

        try:
            bars = ib.reqHistoricalData(
                contract,
                endDateTime="",
                durationStr="3 D",
                barSizeSetting="1 day",
                whatToShow="TRADES",
                useRTH=True,
                formatDate=1,
                timeout=8,
            )
            if bars:
                return float(bars[-1].close)
        except Exception:
            pass

        return self._get_local_cached_price(symbol)

    def get_open_orders(self, account_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """查询当前 IB 账户中的所有活动挂单。"""
        acc = self._get_account(account_name)
        ib = self.connect(acc.name)
        try:
            ib.reqAllOpenOrders()
            ib.sleep(0.6)
        except Exception:
            pass

        orders: List[Dict[str, Any]] = []
        for t in ib.openTrades():
            if acc.account_id and t.order.account and t.order.account != acc.account_id:
                continue
            orders.append(
                {
                    "order_id": str(t.order.orderId),
                    "perm_id": str(t.order.permId),
                    "client_id": t.order.clientId,
                    "symbol": self.from_ib_symbol(t.contract.symbol),
                    "side": t.order.action.lower(),
                    "quantity": float(t.order.totalQuantity),
                    "filled_quantity": float(t.orderStatus.filled or 0.0),
                    "order_type": t.order.orderType.lower(),
                    "limit_price": float(t.order.lmtPrice) if getattr(t.order, "lmtPrice", 0) else None,
                    "tif": t.order.tif,
                    "status": t.orderStatus.status,
                }
            )
        return orders

    def cancel_all_orders(self, account_name: Optional[str] = None) -> int:
        """撤销所有当前未成交挂单（全局撤单 reqGlobalCancel）。"""
        acc = self._get_account(account_name)
        ib = self.connect(acc.name)
        open_before = len(ib.openTrades())
        ib.reqGlobalCancel()
        ib.sleep(1.0)
        return open_before

    def cancel_orders_for_symbols(self, symbols: List[str], account_name: Optional[str] = None) -> int:
        """仅撤销指定标的集合的未成交挂单（支持自动按订单所属 clientId 精准撤单），不影响账户其他手动挂单。"""
        target_set = {s.upper() for s in symbols}
        if not target_set:
            return 0
        acc = self._get_account(account_name)
        ib = self.connect(acc.name)
        try:
            ib.reqAllOpenOrders()
            ib.sleep(0.6)
        except Exception:
            pass

        cancelled = 0
        other_client_orders: Dict[int, List[int]] = {}

        for t in list(ib.openTrades()):
            if acc.account_id and t.order.account and t.order.account != acc.account_id:
                continue
            sym = self.from_ib_symbol(t.contract.symbol).upper()
            status = (t.orderStatus.status or "").lower()
            if sym in target_set and status not in ("filled", "cancelled", "apicancelled", "inactive"):
                if t.order.clientId == acc.client_id:
                    try:
                        ib.cancelOrder(t.order)
                        cancelled += 1
                    except Exception as exc:
                        self.logger.warning(f"撤单失败 ({sym} #{t.order.orderId}): {exc}")
                else:
                    other_client_orders.setdefault(int(t.order.clientId), []).append(int(t.order.orderId))

        if cancelled > 0:
            ib.sleep(0.8)

        # 若存在其他 clientId 创建的同标的旧挂单，临时用对应 clientId 连接精准撤销
        for cid, oid_list in other_client_orders.items():
            if cid == acc.client_id:
                continue
            tmp_ib = IB()
            try:
                tmp_ib.connect(acc.host, acc.port, clientId=cid, timeout=10)
                tmp_ib.sleep(0.5)
                for t in list(tmp_ib.openTrades()):
                    if int(t.order.orderId) in oid_list:
                        tmp_ib.cancelOrder(t.order)
                        cancelled += 1
                tmp_ib.sleep(0.8)
            except Exception as exc:
                self.logger.warning(f"跨 clientId={cid} 撤单失败: {exc}")
            finally:
                if tmp_ib.isConnected():
                    tmp_ib.disconnect()

        return cancelled

    def place_order(self, order: OrderRequest, account_name: Optional[str] = None) -> OrderResponse:
        """提交订单到 IB TWS / IB Gateway。"""
        acc = self._get_account(account_name)
        ib = self.connect(acc.name)
        contract = self._qualify_stock(ib, order.symbol)

        action = "BUY" if order.side.lower() == "buy" else "SELL"
        qty = int(round(float(order.quantity))) if float(order.quantity).is_integer() else round(float(order.quantity), 4)
        otype = order.order_type.lower()

        if otype == "market":
            ib_order = MarketOrder(action, qty)
        elif otype == "limit":
            if order.limit_price is None:
                raise ValueError("Limit order requires limit_price")
            ib_order = LimitOrder(action, qty, round(float(order.limit_price), 2))
        elif otype == "stop":
            if order.stop_price is None:
                raise ValueError("Stop order requires stop_price")
            ib_order = StopOrder(action, qty, round(float(order.stop_price), 2))
        else:
            raise ValueError(f"Unsupported order_type for IBManager: {order.order_type}")

        ib_order.tif = order.time_in_force.upper()
        ib_order.outsideRth = bool(order.extended_hours)
        if acc.account_id:
            ib_order.account = acc.account_id

        trade = ib.placeOrder(contract, ib_order)
        ib.sleep(0.6)

        order_id = str(trade.order.orderId)
        self._trades[order_id] = trade

        status = trade.orderStatus.status or "Submitted"
        filled_qty = float(trade.orderStatus.filled or 0.0)
        avg_price = float(trade.orderStatus.avgFillPrice or 0.0) or None

        return OrderResponse(
            order_id=order_id,
            status=status.lower(),
            symbol=order.symbol,
            quantity=float(qty),
            filled_quantity=filled_qty,
            side=order.side.lower(),
            order_type=otype,
            submitted_at=datetime.now(),
            filled_at=datetime.now() if status.lower() == "filled" else None,
            average_fill_price=avg_price,
        )

    def wait_for_order_fill(
        self, order_id: str, account_name: Optional[str] = None, timeout: int = 30
    ) -> OrderResponse:
        """等待订单成交或超时返回当前状态。"""
        acc = self._get_account(account_name)
        ib = self.connect(acc.name)
        trade = self._trades.get(str(order_id))
        if trade is None:
            raise ValueError(f"Order {order_id} not found in IBManager")

        deadline = time.time() + timeout
        while time.time() < deadline:
            ib.sleep(0.5)
            status = (trade.orderStatus.status or "").lower()
            if status in ("filled", "cancelled", "apicancelled", "inactive", "presubmitted"):
                # 非交易时段 PreSubmitted 说明网关已接受挂单等待开盘，无需死等 300s
                if status == "presubmitted":
                    break
                if status in ("filled", "cancelled", "apicancelled", "inactive"):
                    break

        status = (trade.orderStatus.status or "unknown").lower()
        filled_qty = float(trade.orderStatus.filled or 0.0)
        avg_price = float(trade.orderStatus.avgFillPrice or 0.0) or None
        symbol = self.from_ib_symbol(trade.contract.symbol)
        side = "buy" if trade.order.action.upper() == "BUY" else "sell"

        return OrderResponse(
            order_id=str(order_id),
            status=status,
            symbol=symbol,
            quantity=float(trade.order.totalQuantity),
            filled_quantity=filled_qty,
            side=side,
            order_type=str(trade.order.orderType).lower(),
            submitted_at=datetime.now(),
            filled_at=datetime.now() if status == "filled" else None,
            average_fill_price=avg_price,
        )

    def execute_portfolio_rebalance(
        self,
        target_weights: Dict[str, float],
        account_name: Optional[str] = None,
        dry_run: bool = False,
        capital_budget: Optional[float] = None,
        preserve_unlisted: bool = True,
        managed_symbols: Optional[List[str]] = None,
        order_type: str = "market",
        time_in_force: str = "day",
        extended_hours: bool = False,
        reference_prices: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        根据目标权重对 IB 账户执行组合再平衡（先卖淘汰/超配股，再买新晋/低配股）。

        Args:
            target_weights: 目标权重字典 {symbol: weight}
            account_name: 账户名
            dry_run: True 时仅生成调仓计划，不实际提交订单
            capital_budget: 分配给本策略的资金预算（美元）；为空时使用账户总净值 NetLiquidation
            preserve_unlisted: True 时保留不在 target_weights 和 managed_symbols 中的账户原有其他持仓
            managed_symbols: 本策略历史已建仓托管的股票列表；若某股在此列表中但不在 target_weights 中，会自动卖出清仓
            order_type: 'market' 或 'limit'
            time_in_force: 'day' 或 'gtc'
            extended_hours: 是否允许盘前盘后成交（限价单有效）
            reference_prices: 可选外部参考价格字典
        """
        acc = self._get_account(account_name)
        portfolio_value = self.get_portfolio_value(acc.name)
        alloc_capital = float(capital_budget) if (capital_budget and capital_budget > 0) else portfolio_value
        if alloc_capital <= 0:
            raise RuntimeError("可用策略资金预算 <= 0，无法执行再平衡")

        current_positions = {p["symbol"]: float(p["qty"]) for p in self.get_positions(acc.name)}
        managed_set = set(managed_symbols or [])
        if preserve_unlisted:
            symbols_to_manage = sorted(set(target_weights.keys()) | (managed_set & set(current_positions.keys())))
        else:
            symbols_to_manage = sorted(set(current_positions.keys()) | set(target_weights.keys()))

        plan_sell: List[Dict[str, Any]] = []
        plan_buy: List[Dict[str, Any]] = []
        sell_orders: List[OrderRequest] = []
        buy_orders: List[OrderRequest] = []

        for sym in symbols_to_manage:
            target_w = float(target_weights.get(sym, 0.0))
            price = (reference_prices or {}).get(sym) or self.get_latest_price(sym, acc.name)
            if not price or price <= 0:
                self.logger.warning(f"无法获取 {sym} 参考价格，跳过调仓")
                continue

            target_shares = int((alloc_capital * target_w) // price)
            current_shares = int(round(current_positions.get(sym, 0.0)))
            diff = target_shares - current_shares

            if diff == 0:
                continue

            side = "sell" if diff < 0 else "buy"
            qty = abs(diff)
            lmt_price = round(price, 2) if order_type.lower() == "limit" else None

            req = OrderRequest(
                symbol=sym,
                quantity=qty,
                side=side,
                order_type=order_type.lower(),
                time_in_force=time_in_force.lower(),
                limit_price=lmt_price,
                extended_hours=extended_hours,
            )
            item_info = {
                "symbol": sym,
                "side": side,
                "current_shares": current_shares,
                "target_shares": target_shares,
                "order_qty": qty,
                "ref_price": round(price, 2),
                "est_notional": round(qty * price, 2),
                "target_weight": target_w,
            }
            if diff < 0:
                plan_sell.append(item_info)
                sell_orders.append(req)
            else:
                plan_buy.append(item_info)
                buy_orders.append(req)

        if dry_run:
            return {
                "account": acc.account_id or acc.name,
                "dry_run": True,
                "portfolio_value": portfolio_value,
                "allocated_capital": alloc_capital,
                "preserve_unlisted": preserve_unlisted,
                "orders_plan": {"sell": plan_sell, "buy": plan_buy},
                "orders_submitted": 0,
                "orders": [],
            }

        placed_responses: List[OrderResponse] = []
        for req in sell_orders + buy_orders:
            resp = self.place_order(req, acc.name)
            placed_responses.append(resp)

        return {
            "account": acc.account_id or acc.name,
            "dry_run": False,
            "portfolio_value": portfolio_value,
            "allocated_capital": alloc_capital,
            "preserve_unlisted": preserve_unlisted,
            "orders_plan": {"sell": plan_sell, "buy": plan_buy},
            "orders_submitted": len(placed_responses),
            "orders_placed": len(placed_responses),
            "orders": placed_responses,
        }
