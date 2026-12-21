"""Causal VIX & Buffett Indicator training emphasis (feature scaling + regime date loss weights).

Provides a strictly low-coupled, zero-lookahead mechanism to increase the training weight of
VIX volatility panic regimes and Buffett Indicator macro valuation regimes in StockFormer:

1. Input Feature-Channel Emphasis (``apply_vix_buffett_feature_emphasis``):
   Amplifies the 6 causal VIX channels (``macro_vix_*``) and 2 causal Buffett Indicator
   channels (``macro_buffett_*``) inside ``panel["market"]`` in memory so they are not diluted
   by 20~38 other macro/market channels during linear projection and FiLM/Cross-Attention
   conditioning. Automatically synced from ``final_model.pt`` at inference time.

2. Regime-Aware Date-Level Loss Weighting (``build_macro_regime_date_weights``):
   Constructs a strictly causal per-timestamp loss weight vector ``[D]`` (normalized to mean
   1.0 and capped at ``macro_loss_max_weight``) that boosts backpropagation gradient weight on:
   - High-VIX panic & volatility-spike timestamps (``macro_vix_level_log``,
     ``macro_vix_ma21_ratio``, ``macro_vix_term_proxy``)
   - Extreme Buffett Indicator valuation-cycle & inflection timestamps
     (``macro_buffett_ratio_log``, ``macro_buffett_ratio_delta``)

Zero baseline regression: when ``vix_feature_weight == 1.0``, ``buffett_feature_weight == 1.0``,
and ``vix_loss_weight == 0.0`` & ``buffett_loss_weight == 0.0``, both functions are exact no-ops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

VIX_CHANNEL_NAMES: Tuple[str, ...] = (
    "macro_vix_level_log",
    "macro_vix_return_5d",
    "macro_vix_ma21_ratio",
    "macro_vix_ma63_ratio",
    "macro_vix_intraday_range",
    "macro_vix_term_proxy",
)

BUFFETT_CHANNEL_NAMES: Tuple[str, ...] = (
    "macro_buffett_ratio_log",
    "macro_buffett_ratio_delta",
)


@dataclass(frozen=True)
class MacroRegimeWeightConfig:
    """Configuration for VIX and Buffett Indicator feature-level and loss-level weighting."""

    vix_feature_weight: float = 1.0
    buffett_feature_weight: float = 1.0
    use_macro_regime_loss_weights: bool = False
    vix_loss_weight: float = 0.0
    buffett_loss_weight: float = 0.0
    macro_loss_max_weight: float = 3.5
    feature_clip_limit: float = 8.0

    def has_feature_emphasis(self) -> bool:
        return abs(float(self.vix_feature_weight) - 1.0) > 1e-6 or abs(float(self.buffett_feature_weight) - 1.0) > 1e-6

    def has_loss_weighting(self) -> bool:
        return bool(self.use_macro_regime_loss_weights) and (
            float(self.vix_loss_weight) > 0.0 or float(self.buffett_loss_weight) > 0.0
        )


def _locate_channel_indices(market_names: List[str], target_names: Tuple[str, ...]) -> List[int]:
    name_to_index = {str(name): idx for idx, name in enumerate(market_names)}
    return [name_to_index[name] for name in target_names if name in name_to_index]


def build_macro_regime_date_weights(
    panel: Dict[str, np.ndarray],
    weight_config: MacroRegimeWeightConfig,
) -> Optional[np.ndarray]:
    """Compute strictly causal per-timestamp loss weights ``[D]`` emphasizing VIX & Buffett regimes.

    Must be called BEFORE ``apply_vix_buffett_feature_emphasis`` so stress scores are computed
    on original standardized z-score channels (preventing double-scaling).
    """
    if not weight_config.has_loss_weighting():
        return None

    market_matrix = panel.get("market")
    raw_market_names = panel.get("market_names")
    if market_matrix is None or raw_market_names is None:
        return None

    market_names = [str(name) for name in raw_market_names]
    name_to_index = {name: idx for idx, name in enumerate(market_names)}
    num_timestamps = market_matrix.shape[0]

    vix_stress = np.zeros(num_timestamps, dtype=np.float64)
    vix_components: List[Tuple[str, float, float]] = [
        ("macro_vix_level_log", 0.50, 0.35),
        ("macro_vix_ma21_ratio", 0.30, 0.35),
        ("macro_vix_term_proxy", 0.20, 0.35),
    ]
    vix_found = False
    for channel_name, component_share, threshold in vix_components:
        if channel_name in name_to_index:
            channel_values = np.nan_to_num(
                market_matrix[:, name_to_index[channel_name]].astype(np.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            vix_stress += component_share * np.maximum(channel_values - threshold, 0.0)
            vix_found = True

    buffett_stress = np.zeros(num_timestamps, dtype=np.float64)
    buffett_found = False
    if "macro_buffett_ratio_log" in name_to_index:
        buffett_level = np.nan_to_num(
            market_matrix[:, name_to_index["macro_buffett_ratio_log"]].astype(np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        # Focus on upper-quartile extreme overvaluation or deep undervaluation regimes (|z| > 1.25)
        buffett_stress += 0.65 * np.maximum(np.abs(buffett_level) - 1.25, 0.0)
        buffett_found = True
    if "macro_buffett_ratio_delta" in name_to_index:
        buffett_delta = np.nan_to_num(
            market_matrix[:, name_to_index["macro_buffett_ratio_delta"]].astype(np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        # Focus on sharp Buffett Indicator valuation-cycle turning points (|z| > 0.80)
        buffett_stress += 0.35 * np.maximum(np.abs(buffett_delta) - 0.80, 0.0)
        buffett_found = True

    if not vix_found and not buffett_found:
        print(
            "[macro-weight] Warning: VIX/Buffett channels not found in panel['market']; "
            "enable --with-us-macro to activate macro regime loss weighting.",
            flush=True,
        )
        return None

    vix_coef = max(0.0, float(weight_config.vix_loss_weight))
    buffett_coef = max(0.0, float(weight_config.buffett_loss_weight))
    max_weight = max(1.0, float(weight_config.macro_loss_max_weight))

    raw_weights = 1.0 + vix_coef * vix_stress + buffett_coef * buffett_stress
    clipped_weights = np.clip(raw_weights, 1.0, max_weight)
    mean_raw = float(np.mean(clipped_weights))
    normalized_weights = (clipped_weights / max(mean_raw, 1e-8)).astype(np.float32)

    boosted_pct = float((clipped_weights > 1.05).mean()) * 100.0
    p90_val = float(np.percentile(normalized_weights, 90))
    max_val = float(np.max(normalized_weights))
    print(
        f"[macro-weight] built VIX/Buffett date loss weights: boosted={boosted_pct:.1f}% "
        f"mean={float(np.mean(normalized_weights)):.3f} p90={p90_val:.2f} max={max_val:.2f} "
        f"(vix_loss={vix_coef:.2f}, buffett_loss={buffett_coef:.2f}, cap={max_weight:.2f})",
        flush=True,
    )
    return normalized_weights


def apply_vix_buffett_feature_emphasis(
    panel: Dict[str, np.ndarray],
    weight_config: MacroRegimeWeightConfig,
) -> Dict[str, np.ndarray]:
    """Scale VIX and Buffett Indicator market channels in memory (never mutates disk cache)."""
    if not weight_config.has_feature_emphasis():
        return panel

    market_matrix = panel.get("market")
    raw_market_names = panel.get("market_names")
    if market_matrix is None or raw_market_names is None:
        return panel

    market_names = [str(name) for name in raw_market_names]
    vix_indices = _locate_channel_indices(market_names, VIX_CHANNEL_NAMES)
    buffett_indices = _locate_channel_indices(market_names, BUFFETT_CHANNEL_NAMES)

    if not vix_indices and not buffett_indices:
        print(
            "[macro-weight] Warning: VIX/Buffett channels not found in panel['market']; "
            "enable --with-us-macro to apply feature emphasis.",
            flush=True,
        )
        return panel

    updated_market = np.array(market_matrix, dtype=np.float32, copy=True)
    clip_lim = max(1.0, float(weight_config.feature_clip_limit))

    vix_scale = max(0.0, float(weight_config.vix_feature_weight))
    buffett_scale = max(0.0, float(weight_config.buffett_feature_weight))

    if vix_indices and abs(vix_scale - 1.0) > 1e-6:
        updated_market[:, vix_indices] = np.clip(
            updated_market[:, vix_indices] * vix_scale,
            -clip_lim,
            clip_lim,
        )
    if buffett_indices and abs(buffett_scale - 1.0) > 1e-6:
        updated_market[:, buffett_indices] = np.clip(
            updated_market[:, buffett_indices] * buffett_scale,
            -clip_lim,
            clip_lim,
        )

    print(
        f"[macro-weight] applied market channel emphasis: "
        f"VIX({len(vix_indices)} ch) x{vix_scale:.2f} | "
        f"Buffett({len(buffett_indices)} ch) x{buffett_scale:.2f} (clip=±{clip_lim:.1f})",
        flush=True,
    )
    panel["market"] = updated_market
    return panel


__all__ = [
    "VIX_CHANNEL_NAMES",
    "BUFFETT_CHANNEL_NAMES",
    "MacroRegimeWeightConfig",
    "build_macro_regime_date_weights",
    "apply_vix_buffett_feature_emphasis",
]
