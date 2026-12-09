"""GPU-native deep portfolio allocator for FinRL-Trading.

End-to-end pipeline:
  download -> features -> walk-forward training -> OOS backtest -> IB execution
"""

from .config import RLConfig, DEFAULT_UNIVERSE

__all__ = ["RLConfig", "DEFAULT_UNIVERSE"]
