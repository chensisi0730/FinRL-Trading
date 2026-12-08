"""
Trading Layer Module
===================

Manages live and paper trading operations:
- Interactive Brokers (TWS / IB Gateway) integration
- Alpaca API integration
- Multi-account support
- Order management and execution
- Risk management & Position tracking
"""

from .alpaca_manager import AlpacaAccount, AlpacaManager, OrderRequest, OrderResponse
from .ib_manager import IBAccount, IBManager, create_ib_account_from_env
from .trade_executor import ExecutionConfig, ExecutionResult, TradeExecutor, create_trade_executor_from_env

__all__ = [
    "AlpacaAccount",
    "AlpacaManager",
    "IBAccount",
    "IBManager",
    "create_ib_account_from_env",
    "OrderRequest",
    "OrderResponse",
    "ExecutionConfig",
    "ExecutionResult",
    "TradeExecutor",
    "create_trade_executor_from_env",
]
