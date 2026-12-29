"""Configuration for the 26-year full-universe cross-asset futures CTA model (v2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

# All 28 independent futures contracts in futures_daily (2000-2026; micro clones excluded)
DEFAULT_CTA_SYMBOLS: Tuple[str, ...] = (
    # Equity Index (4)
    "ES",
    "NQ",
    "YM",
    "RTY",
    # Energy (5)
    "CL",
    "BZ",
    "NG",
    "HO",
    "RB",
    # Metals (4)
    "GC",
    "SI",
    "HG",
    "PL",
    # US Treasuries (6)
    "ZT",
    "ZF",
    "ZN",
    "TN",
    "ZB",
    "UB",
    # Agriculture, Livestock & Softs (9)
    "ZC",
    "ZS",
    "ZW",
    "ZM",
    "KE",
    "ZO",
    "LE",
    "HE",
    "LBR",
)

CTA_TIERED_COST_BPS = {
    "ES": 0.5, "NQ": 0.5, "ZN": 0.5, "ZB": 0.5, "ZF": 0.5, "ZT": 0.5, "CL": 0.6,
    "YM": 0.8, "RTY": 0.8, "GC": 0.6, "SI": 0.8, "HG": 0.8, "TN": 0.8, "UB": 0.8,
    "NG": 0.8, "ZC": 0.8, "ZS": 0.8, "ZW": 0.8, "ZM": 1.0,
    "RB": 1.2, "HO": 1.2, "BZ": 1.2, "KE": 1.2, "LE": 1.2, "HE": 1.2,
    "PL": 1.5, "ZO": 1.5, "LBR": 1.5,
}


@dataclass
class FuturesCTAConfig:
    """Hyperparameters and risk controls for the 26-year 28-contract futures CTA model."""

    daily_csv_path: str = "data/futures_daily/futures_daily_combined.csv"
    us_macro_dir: str = "data/us_macro"
    intraday_15m_csv_path: str = "data/futures_15m/futures_combined_15m.csv"
    intraday_15m_eth_csv_path: str = "data/futures_15m_eth/futures_combined_15m.csv"
    intraday_5m_csv_path: str = "data/futures_5m/futures_combined_5m.csv"
    cache_dir: str = "data/futures_cta"
    output_dir: str = "src/strategies/output/runs/20261229_futures_cta_v2_28sym"
    symbols: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_CTA_SYMBOLS)

    # Optional low-coupling multi-scale & market-implied macro switches (default off for backward compat)
    enable_enhanced_macro_features: bool = False
    enable_intraday_15m_features: bool = False
    enable_intraday_5m_features: bool = False

    # Sequence & multi-horizon swing targets
    lookback_bars: int = 60                 # 60 trading days (~3 months)
    prediction_horizon_days: int = 10       # 10-day (2-week) primary CTA swing target
    aux_horizon_days: int = 5               # 5-day (1-week) auxiliary target
    purge_gap_days: int = 15                # 3-week purge gap between train/val/test

    # Expanding-window OOS span (16 years: 2011..2026)
    oos_start_year: int = 2011
    val_years: int = 1

    # Hybrid Alpha & Portfolio construction (30% hard short cap)
    tsmom_blend_weight: float = 0.45        # Weight of causal TSMOM trend prior blended with NN ensemble
    rebalance_every_days: int = 5           # Weekly rebalance with hold buffer (ultra-low turnover)
    signal_threshold: float = 0.25          # Entry threshold on combined z-score
    exit_threshold: float = 0.0             # Hold buffer: keep holding until score flips sign
    top_long_count: int = 10                # Diversified long basket across sectors
    top_short_count: int = 5                # Diversified short basket (hard-capped at 30% of gross)
    max_gross_leverage: float = 2.00        # Futures margin gross notional cap (also reports 1.0x unlevered)
    target_ann_vol: float = 0.16            # Causal 16% annual volatility target (0.0 disables vol targeting)
    max_short_ratio: float = 0.30           # Hard cap: short exposure <= 30% of gross exposure
    transaction_cost_bps: float = 1.0
    use_tiered_cost: bool = True

    # Backbone architecture (IntradayFuturesTransformer)
    patch_size: int = 5                     # 60 / 5 = 12 weekly patches
    d_model: int = 128
    temporal_layers: int = 3
    cross_asset_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.20

    # Training
    batch_size: int = 128
    epochs: int = 30
    patience: int = 6
    learning_rate: float = 5e-4
    weight_decay: float = 2e-3
    grad_clip: float = 1.0
    feature_noise_std: float = 0.03
    ensemble_seeds: int = 5
    base_seed: int = 42
    device: str = "cuda"
    use_bf16: bool = True

    def panel_cache_path(self) -> str:
        suffix_parts = []
        if self.enable_enhanced_macro_features:
            suffix_parts.append("emac")
        if self.enable_intraday_15m_features:
            suffix_parts.append("15m")
        if self.enable_intraday_5m_features:
            suffix_parts.append("5m")
        suffix = ("_" + "_".join(suffix_parts)) if suffix_parts else ""
        return f"{self.cache_dir}/panel_daily_v2_{len(self.symbols)}sym_h{self.prediction_horizon_days}{suffix}.npz"
