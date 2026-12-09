"""Configuration for the cross-sectional StockFormer (GPU stock-selection model)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class SFConfig:
    # ------------------------------------------------------------------ data
    raw_csv: str = "data/top500_20y_daily/top500_combined_20y_daily.csv"
    membership_csv: str = "data/sp500_historical_constituents.csv"
    spy_parquet: str = "data/rl_portfolio/prices.parquet"   # SPY for benchmark / trend gate
    data_dir: str = "data/stock_former"
    out_dir: str = "src/strategies/output/stock_former"
    start: str = "2007-01-01"
    use_membership: bool = True        # only stocks that were in the S&P 500 on date t (reduces survivorship bias)
    min_history: int = 252             # days of price history required before a stock is eligible

    # ----------------------------------------------------------------- model
    lookback: int = 64                 # trading days per sample
    patch: int = 4                     # PatchTST-style temporal patches (64/4 = 16 tokens)
    d_model: int = 256
    t_layers: int = 3                  # temporal transformer layers (per stock)
    x_layers: int = 2                  # cross-sectional transformer layers (across stocks)
    heads: int = 8
    dropout: float = 0.15

    # -------------------------------------------------------------- training
    horizon: int = 21                  # main label: forward 21-day return rank
    batch_dates: int = 64              # dates per step -> 64 x ~500 stocks x 17 tokens = ~0.54M tokens (sweet spot on 32GB 5090)
    epochs: int = 16
    lr: float = 2e-4
    weight_decay: float = 0.05
    warmup_steps: int = 30
    grad_clip: float = 1.0
    patience: int = 5
    stock_dropout: float = 0.2         # randomly hide stocks per sample (cross-section augmentation)
    feat_noise: float = 0.05
    listnet_weight: float = 0.5
    aux_weight: float = 0.3
    ensemble: int = 3                  # seeds per fold, averaged at inference
    seed: int = 7
    device: str = "cuda"
    compile: bool = False

    # -------------------------------------------------------------- portfolio
    top_k: int = 25
    hold_buffer: float = 2.0           # keep a holding while its rank <= top_k * hold_buffer (cuts turnover)
    rebalance_days: int = 5
    cost_bps: float = 10.0             # one-way, per unit turnover
    trend_gate: bool = False           # scale to cash when SPY < MA200
    gate_exposure: float = 0.0         # equity exposure when gate is off
    test_years: List[int] = field(default_factory=lambda: list(range(2015, 2027)))
