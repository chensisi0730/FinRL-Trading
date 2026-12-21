"""Configuration for the GPU portfolio allocator."""

from dataclasses import dataclass, field
from typing import List

# Liquid, long-history ETFs (all exist since ~2007, no survivorship bias).
DEFAULT_UNIVERSE: List[str] = [
    # Broad equity
    "SPY", "QQQ", "IWM", "EFA", "EEM",
    # US sectors
    "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLU", "XLB", "XLI",
    # Macro / defensive / credit
    "TLT", "IEF", "GLD", "DBC", "VNQ", "HYG",
]

FEATURE_NAMES: List[str] = [
    "ret_1d", "ret_5d", "ret_21d", "ret_63d", "ret_126d",
    "vol_21d", "vol_63d", "rsi_14", "macd_hist", "close_ma20",
    "close_ma63", "dd_63d", "volume_z20", "beta_60d", "corr_60d", "ret_252d", "ret_252_raw",
]

MARKET_NAMES: List[str] = [
    "spy_vs_ma200", "qqq_vs_ma200", "spy_ret_21d", "spy_ret_63d",
    "spy_vol_21d", "breadth_ma50",
]


@dataclass
class RLConfig:
    universe: List[str] = field(default_factory=lambda: list(DEFAULT_UNIVERSE))
    start: str = "2010-01-01"
    end: str = ""                      # "" -> today

    # Feature window / model
    lookback: int = 60                 # trading days fed to the encoder
    hidden: int = 128                  # per-asset embedding width
    layers: int = 2                    # temporal conv blocks
    heads: int = 4                     # cross-asset attention heads
    dropout: float = 0.15
    temp: float = 0.3                  # softmax temperature
    top_k: int = 2                     # sparse momentum allocation
    gate_trend_weight: float = 4.0     # gate anchor to SPY/QQQ trend rule
    use_learned_gate: bool = False     # pure rule gate is more robust out-of-sample

    # Training
    batch_size: int = 1024
    epochs: int = 40
    lr: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 8
    objective: str = "log_growth"      # log_growth | sharpe | utility
    risk_aversion: float = 2.0         # for objective=utility
    aux_weight: float = 0.02           # auxiliary next-return MSE
    concentration_penalty: float = 0.01
    seed: int = 42
    device: str = "cuda"
    compile: bool = False              # torch.compile (slower first step)

    # Evaluation
    cost_bps: float = 10.0             # per unit turnover, one-way
    smooth: float = 0.3                # EMA rate for weights (1.0 = raw, no smoothing)
    test_years: List[int] = field(default_factory=lambda: [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025])

    # Individual-stock mode (20-year daily universe instead of the 20 ETFs)
    universe_mode: str = "etf"         # "etf" (default, Yahoo 20 ETFs) | "stocks" (20y daily individual stocks)
    raw_csv: str = "data/top500_20y_daily/top500_combined_20y_daily.csv"
    membership_csv: str = "data/sp500_historical_constituents.csv"
    use_membership: bool = True        # filter by historical S&P 500 membership (survivorship-bias control)
    min_history: int = 252             # min trading days of history before a stock is eligible

    # Paths
    data_dir: str = "data/rl_portfolio"
    out_dir: str = "src/strategies/output/rl_portfolio"
