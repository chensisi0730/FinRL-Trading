"""Configuration dataclass for the intraday short-horizon futures model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

# High-liquidity cross-asset RTH futures universe (20 liquid contracts, zero-vol metals & noisy crypto excluded)
DEFAULT_INTRADAY_SYMBOLS: Tuple[str, ...] = (
    # Equity Index (4)
    "ES",
    "NQ",
    "RTY",
    "YM",
    # Energy (5)
    "CL",
    "BZ",
    "NG",
    "HO",
    "RB",
    # US Treasuries (6)
    "ZN",
    "ZB",
    "ZF",
    "ZT",
    "TN",
    "UB",
    # Precious Metals (1 - MGC has real intraday volume vs GC)
    "MGC",
    # Agriculture & Livestock (4)
    "ZC",
    "ZS",
    "ZW",
    "LE",
)

# Realistic per-symbol one-way IBKR commission + slippage estimates in bps
TIERED_COST_BPS_BY_SYMBOL = {
    "ES": 0.5, "MES": 0.6, "NQ": 0.5, "MNQ": 0.6,
    "ZN": 0.5, "ZB": 0.5, "ZF": 0.5, "ZT": 0.5, "CL": 0.6,
    "YM": 0.8, "RTY": 0.8, "TN": 0.8, "UB": 0.8,
    "NG": 0.8, "ZC": 0.8, "ZS": 0.8, "ZW": 0.8, "MGC": 0.8,
    "RB": 1.2, "HO": 1.2, "BZ": 1.2, "LE": 1.2, "HE": 1.2,
}


@dataclass
class FuturesIntradayConfig:
    """Hyperparameters and strict zero-overnight trading rules for intraday futures."""

    # Data & universe
    timeframe: str = "5m"
    combined_csv_path: str = "data/futures_5m/futures_combined_5m.csv"
    cache_dir: str = "data/futures_intraday"
    output_dir: str = "src/strategies/output/futures_intraday_5m"
    symbols: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_INTRADAY_SYMBOLS)

    # Intraday short-horizon & overnight control
    allow_overnight: bool = False           # False = strictly flat at close; True = allow 24h ETH overnight swing
    lookback_bars: int = 32                 # 8 hours on 15m (or 2.7h on 5m)
    target_mode: str = "to_close"           # "to_close" (predict return to EOD flatten) or "horizon"
    prediction_horizon_bars: int = 8        # Used when target_mode == "horizon"
    aux_horizon_bars: int = 2               # Short-horizon auxiliary target
    min_bars_after_open: int = 1            # Observe opening bar before entering
    flatten_bars_before_close: int = 1      # Force flat before session close (ZERO overnight)
    min_active_assets_per_bar: int = 4      # Keep union timeline where >= 4 contracts are live

    # Portfolio & risk management (30% max short ratio per user policy)
    rebalance_every_bars: int = 4           # Check/rebalance every 1h on 15m to control turnover
    signal_threshold: float = 0.45          # Entry threshold on standardized score (high-conviction filter)
    exit_threshold: float = 0.05            # Hold buffer: keep existing position until score crosses exit_threshold
    top_long_count: int = 5                 # Max simultaneous long contracts
    top_short_count: int = 3                # Max simultaneous short contracts
    max_gross_leverage: float = 1.00        # Sum(|w|) <= 1.0
    max_short_ratio: float = 0.30           # Hard cap: short exposure <= 30% of gross budget
    transaction_cost_bps: float = 1.0       # Flat one-way bps if use_tiered_cost is False
    use_tiered_cost: bool = True            # Use realistic per-symbol IBKR commission+spread bps

    # Model architecture (Patch Temporal + Cross-Asset Transformer)
    patch_size: int = 4
    d_model: int = 128
    temporal_layers: int = 3
    cross_asset_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.15

    # Training & purged walk-forward schedule
    walk_forward_folds: int = 5
    min_train_ratio: float = 0.35
    val_ratio_of_train: float = 0.15
    purge_gap_bars: int = 90                # 1 full RTH session gap between train/val/test
    batch_size: int = 256
    epochs: int = 22
    patience: int = 5
    learning_rate: float = 6e-4
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    feature_noise_std: float = 0.02
    ensemble_seeds: int = 2
    base_seed: int = 42
    device: str = "cuda"
    use_bf16: bool = True

    def panel_cache_path(self) -> str:
        ov_tag = "overnight" if self.allow_overnight else "flat"
        return f"{self.cache_dir}/panel_{self.timeframe}_{self.target_mode}_{ov_tag}_{len(self.symbols)}sym.npz"
