"""Long-short eligibility gate and SEC event short-boost portfolio selection for StockFormer.

Provides strictly causal, lookahead-free portfolio-construction guards powered by
SEC EDGAR 8-K/6-K event channels (shared seamlessly across walk-forward backtests,
saved-score rebacktests, and live latest-signal generation):

1. Long Eligibility Veto Gate (做多硬排雷门控):
   - Excludes stocks experiencing recent SEC severe-negative shocks (bankruptcy,
     delisting notice, financial restatement, major impairment, etc.) from entering
     or remaining in the long Top-K basket, bypassing the rank hold buffer so landmines
     are exited immediately on rebalance.
   - Optionally applies a mild governance-risk penalty to long ranking scores.

2. Short Resonance Boost & Anti-Squeeze Guard (3成空头共振催化与防逼空门控):
   - Hard-caps total short exposure at 30% (``MAX_SHORT_EXPOSURE_CAP = 0.30``).
   - Boosts short-selection priority when a stock exhibits BOTH weak model cross-sectional
     score (``zscore <= short_resonance_max_zscore``) AND causal SEC severe-negative or
     governance distress events.
   - Blocks shorting stocks with strong recent SEC positive catalysts (completed M&A,
     change of control, material agreements) to guard against short-squeeze spikes.

3. Exact Baseline Compatibility:
   - When ``gate_config.enabled`` is False (or ``gate_bundle`` is None), target weight
     selection reduces exactly to standard StockFormer Top-K / Bottom-K equal-weight
     portfolio construction with rank hold buffers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

MAX_SHORT_EXPOSURE_CAP: float = 0.30


@dataclass(frozen=True)
class LongShortGateConfig:
    """Configuration for SEC-driven long eligibility veto and short resonance boost."""

    enabled: bool = False
    long_veto_severe_threshold: float = 0.55
    long_governance_penalty: float = 0.0
    short_boost_severe_negative: float = 1.00
    short_boost_governance: float = 0.50
    short_resonance_max_zscore: float = 0.0
    short_block_catalyst_threshold: float = 1.50


@dataclass
class LongShortGateBundle:
    """Aligned ``[T, N]`` causal SEC event arrays used by the long-short gate."""

    severe_negative_decay: np.ndarray
    negative_governance_decay: np.ndarray
    positive_catalyst_decay: np.ndarray

    def slice_rows(self, row_indices: np.ndarray) -> "LongShortGateBundle":
        """Slice time axis to match an OOS backtest date subset."""
        return LongShortGateBundle(
            severe_negative_decay=self.severe_negative_decay[row_indices],
            negative_governance_decay=self.negative_governance_decay[row_indices],
            positive_catalyst_decay=self.positive_catalyst_decay[row_indices],
        )


@dataclass
class GateRebalanceDiagnostics:
    """Per-rebalance audit counts for long vetoes, short blocks, and short boosts."""

    long_vetoed_count: int = 0
    long_forced_exit_count: int = 0
    short_blocked_catalyst_count: int = 0
    short_resonance_selected_count: int = 0
    long_vetoed_indices: Tuple[int, ...] = ()
    short_resonance_indices: Tuple[int, ...] = ()


def _normalize_ticker_symbol(ticker_symbol: str) -> str:
    return str(ticker_symbol).upper().replace("-", ".").replace("/", ".")


def build_long_short_gate_bundle(
    panel: Dict[str, np.ndarray],
    sec_cache_path: Path,
    gate_config: LongShortGateConfig,
    auto_build_fn: Optional[Callable[[], Path]] = None,
) -> Optional[LongShortGateBundle]:
    """Load or build causal ``[T, N]`` SEC risk/catalyst arrays aligned to ``panel``."""
    if not gate_config.enabled:
        return None

    required_channels = (
        "sec_severe_negative_decay5",
        "sec_negative_governance_decay10",
        "sec_positive_catalyst_decay10",
    )

    existing_names = [str(name) for name in panel["feature_names"]]
    if all(channel in existing_names for channel in required_channels):
        severe_array = panel["feats"][:, :, existing_names.index("sec_severe_negative_decay5")].astype(np.float32)
        governance_array = panel["feats"][:, :, existing_names.index("sec_negative_governance_decay10")].astype(np.float32)
        catalyst_array = panel["feats"][:, :, existing_names.index("sec_positive_catalyst_decay10")].astype(np.float32)
    else:
        if not sec_cache_path.exists():
            if auto_build_fn is not None:
                auto_build_fn()
            else:
                print(
                    f"[ls-gate] warning: SEC cache {sec_cache_path} not found; long-short gate disabled",
                    flush=True,
                )
                return None

        cache_archive = np.load(sec_cache_path, allow_pickle=False)
        cached_feats = cache_archive["feats"]
        cached_dates = [str(item) for item in cache_archive["dates"]]
        cached_tickers = [_normalize_ticker_symbol(item) for item in cache_archive["tickers"]]
        cached_names = [str(item) for item in cache_archive["feature_names"]]

        if not all(channel in cached_names for channel in required_channels):
            print("[ls-gate] warning: SEC cache missing required gate channels; long-short gate disabled", flush=True)
            return None

        panel_dates = [str(item) for item in panel["dates"]]
        panel_tickers = [_normalize_ticker_symbol(item) for item in panel["tickers"]]

        if (
            len(cached_dates) == len(panel_dates)
            and cached_dates == panel_dates
            and cached_tickers == panel_tickers
        ):
            aligned_tensor = cached_feats.astype(np.float32)
        else:
            date_to_index = {date_str: idx for idx, date_str in enumerate(cached_dates)}
            ticker_to_index = {ticker_str: idx for idx, ticker_str in enumerate(cached_tickers)}
            panel_date_indices = [idx for idx, date_str in enumerate(panel_dates) if date_str in date_to_index]
            cache_date_indices = [date_to_index[panel_dates[idx]] for idx in panel_date_indices]
            panel_ticker_indices = [idx for idx, ticker_str in enumerate(panel_tickers) if ticker_str in ticker_to_index]
            cache_ticker_indices = [ticker_to_index[panel_tickers[idx]] for idx in panel_ticker_indices]

            aligned_tensor = np.zeros(
                (len(panel_dates), len(panel_tickers), len(cached_names)),
                dtype=np.float32,
            )
            if panel_date_indices and panel_ticker_indices:
                aligned_tensor[np.ix_(panel_date_indices, panel_ticker_indices)] = cached_feats[
                    np.ix_(cache_date_indices, cache_ticker_indices)
                ].astype(np.float32)

        severe_array = aligned_tensor[:, :, cached_names.index("sec_severe_negative_decay5")]
        governance_array = aligned_tensor[:, :, cached_names.index("sec_negative_governance_decay10")]
        catalyst_array = aligned_tensor[:, :, cached_names.index("sec_positive_catalyst_decay10")]

    severe_array = np.nan_to_num(severe_array, nan=0.0, posinf=5.0, neginf=0.0)
    governance_array = np.nan_to_num(governance_array, nan=0.0, posinf=3.0, neginf=0.0)
    catalyst_array = np.nan_to_num(catalyst_array, nan=0.0, posinf=3.0, neginf=0.0)

    eligible_mask = panel.get("eligible")
    if eligible_mask is not None and eligible_mask.any():
        veto_rate_pct = float((severe_array[eligible_mask] >= gate_config.long_veto_severe_threshold).mean()) * 100.0
        block_short_pct = float((catalyst_array[eligible_mask] >= gate_config.short_block_catalyst_threshold).mean()) * 100.0
        print(
            f"[ls-gate] loaded SEC long-short gate: long_veto_rate={veto_rate_pct:.2f}% "
            f"(thresh>={gate_config.long_veto_severe_threshold:.2f}) | "
            f"short_anti_squeeze_rate={block_short_pct:.2f}% | "
            f"short_boost(sev={gate_config.short_boost_severe_negative:.2f}, "
            f"gov={gate_config.short_boost_governance:.2f}, max_z<={gate_config.short_resonance_max_zscore:.2f})",
            flush=True,
        )

    return LongShortGateBundle(
        severe_negative_decay=severe_array,
        negative_governance_decay=governance_array,
        positive_catalyst_decay=catalyst_array,
    )


def _standardize_valid_cross_section(
    raw_scores: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Compute cross-sectional z-score over valid stocks for scale-invariant event adjustments."""
    standardized = np.full_like(raw_scores, np.nan, dtype=np.float64)
    if not valid_mask.any():
        return standardized
    valid_values = raw_scores[valid_mask].astype(np.float64)
    mean_value = float(np.mean(valid_values))
    std_value = float(np.std(valid_values))
    if std_value < 1e-8:
        standardized[valid_mask] = 0.0
    else:
        standardized[valid_mask] = (valid_values - mean_value) / std_value
    return standardized


def select_long_short_target_weights(
    raw_scores: np.ndarray,
    eligible_mask: np.ndarray,
    previous_weights: np.ndarray,
    top_k_long: int,
    hold_buffer: float,
    gross_exposure: float,
    short_ratio: float,
    short_k: int,
    gate_config: Optional[LongShortGateConfig] = None,
    severe_negative_row: Optional[np.ndarray] = None,
    negative_governance_row: Optional[np.ndarray] = None,
    positive_catalyst_row: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, GateRebalanceDiagnostics]:
    """Compute single-date target long/short portfolio weights with optional SEC gate & short boost.

    Guarantees:
    - Total short exposure is strictly capped at ``MAX_SHORT_EXPOSURE_CAP`` (0.30 = 30%).
    - Long and short baskets are strictly disjoint.
    - When ``gate_config`` is None or disabled, matches legacy Top-K / Bottom-K selection exactly.
    """
    num_stocks = len(raw_scores)
    target_weights = np.zeros(num_stocks, dtype=np.float64)
    diagnostics = GateRebalanceDiagnostics()

    base_valid_mask = eligible_mask & np.isfinite(raw_scores)
    if not base_valid_mask.any() or gross_exposure <= 0.0:
        return target_weights, diagnostics

    clamped_short_ratio = min(max(0.0, float(short_ratio)), MAX_SHORT_EXPOSURE_CAP)
    gate_active = bool(
        gate_config is not None
        and gate_config.enabled
        and severe_negative_row is not None
        and negative_governance_row is not None
        and positive_catalyst_row is not None
    )

    if not gate_active:
        long_scores = np.where(base_valid_mask, raw_scores.astype(np.float64), -np.inf)
        long_order = np.argsort(-long_scores)
        long_rank = np.empty(num_stocks, dtype=np.int64)
        long_rank[long_order] = np.arange(num_stocks)
        valid_long_count = int(np.isfinite(long_scores).sum())
        long_target_count = min(int(top_k_long), valid_long_count)

        held_long_indices = np.where(previous_weights > 0.0)[0]
        kept_long = [
            idx for idx in held_long_indices
            if np.isfinite(long_scores[idx]) and long_rank[idx] < top_k_long * hold_buffer
        ]
        kept_long = sorted(kept_long, key=lambda idx: long_rank[idx])[:long_target_count]
        chosen_long: List[int] = list(kept_long)
        for idx in long_order[:valid_long_count]:
            if len(chosen_long) >= long_target_count:
                break
            if int(idx) not in chosen_long:
                chosen_long.append(int(idx))

        if chosen_long:
            long_exposure = gross_exposure * (1.0 - clamped_short_ratio) if clamped_short_ratio > 0.0 else gross_exposure
            target_weights[chosen_long] = long_exposure / len(chosen_long)

            if clamped_short_ratio > 0.0 and valid_long_count > len(chosen_long):
                short_target_count = min(max(1, int(short_k)), valid_long_count - len(chosen_long))
                chosen_long_set = set(chosen_long)
                short_candidates = [int(idx) for idx in long_order[:valid_long_count][::-1] if int(idx) not in chosen_long_set]
                short_rank_map = {idx: rank_pos for rank_pos, idx in enumerate(short_candidates)}
                held_short_indices = np.where(previous_weights < 0.0)[0]
                kept_short = sorted(
                    [
                        int(idx) for idx in held_short_indices
                        if int(idx) in short_rank_map and short_rank_map[int(idx)] < short_target_count * hold_buffer
                    ],
                    key=lambda idx: short_rank_map[idx],
                )[:short_target_count]
                chosen_short: List[int] = list(kept_short)
                for idx in short_candidates:
                    if len(chosen_short) >= short_target_count:
                        break
                    if idx not in chosen_short:
                        chosen_short.append(idx)
                if chosen_short:
                    target_weights[chosen_short] = -(gross_exposure * clamped_short_ratio) / len(chosen_short)

        return target_weights, diagnostics

    # ------------------------------------------------------------------
    # Gate-Active Path: Long Eligibility Veto + Short Resonance Boost
    # ------------------------------------------------------------------
    assert gate_config is not None
    assert severe_negative_row is not None
    assert negative_governance_row is not None
    assert positive_catalyst_row is not None

    standardized_scores = _standardize_valid_cross_section(raw_scores, base_valid_mask)
    severe_values = np.clip(severe_negative_row.astype(np.float64), 0.0, 5.0)
    governance_values = np.clip(negative_governance_row.astype(np.float64), 0.0, 3.0)
    catalyst_values = np.clip(positive_catalyst_row.astype(np.float64), 0.0, 3.0)

    # (1) Long hard veto mask: exclude stocks with recent SEC severe-negative shock
    long_veto_mask = base_valid_mask & (severe_values >= gate_config.long_veto_severe_threshold)
    long_eligible_mask = base_valid_mask & (~long_veto_mask)
    vetoed_indices = tuple(int(idx) for idx in np.where(long_veto_mask)[0])
    forced_exits = int(((previous_weights > 0.0) & long_veto_mask).sum())
    diagnostics.long_vetoed_count = len(vetoed_indices)
    diagnostics.long_forced_exit_count = forced_exits
    diagnostics.long_vetoed_indices = vetoed_indices

    long_adjusted_scores = np.where(
        long_eligible_mask,
        standardized_scores - gate_config.long_governance_penalty * np.tanh(governance_values),
        -np.inf,
    )
    long_order = np.argsort(-long_adjusted_scores)
    long_rank = np.empty(num_stocks, dtype=np.int64)
    long_rank[long_order] = np.arange(num_stocks)
    valid_long_count = int(np.isfinite(long_adjusted_scores).sum())
    long_target_count = min(int(top_k_long), valid_long_count)

    held_long_indices = np.where(previous_weights > 0.0)[0]
    kept_long = [
        int(idx) for idx in held_long_indices
        if long_eligible_mask[idx] and long_rank[idx] < top_k_long * hold_buffer
    ]
    kept_long = sorted(kept_long, key=lambda idx: long_rank[idx])[:long_target_count]
    chosen_long = list(kept_long)
    for idx in long_order[:valid_long_count]:
        if len(chosen_long) >= long_target_count:
            break
        if int(idx) not in chosen_long:
            chosen_long.append(int(idx))

    if chosen_long:
        long_exposure = gross_exposure * (1.0 - clamped_short_ratio) if clamped_short_ratio > 0.0 else gross_exposure
        target_weights[chosen_long] = long_exposure / len(chosen_long)

    # (2) Short resonance boost + anti-squeeze guard (capped strictly at 30%)
    if clamped_short_ratio > 0.0:
        chosen_long_set = set(chosen_long)
        anti_squeeze_mask = base_valid_mask & (catalyst_values >= gate_config.short_block_catalyst_threshold)
        diagnostics.short_blocked_catalyst_count = int(anti_squeeze_mask.sum())

        short_eligible_mask = base_valid_mask & (~anti_squeeze_mask)
        if chosen_long:
            short_eligible_mask[chosen_long] = False

        # Only boost stocks that the model ALREADY considers weak (resonance condition)
        resonance_mask = short_eligible_mask & (standardized_scores <= gate_config.short_resonance_max_zscore)
        severe_short_boost = np.where(
            resonance_mask,
            gate_config.short_boost_severe_negative * np.tanh(severe_values),
            0.0,
        )
        governance_short_boost = np.where(
            resonance_mask,
            gate_config.short_boost_governance * np.tanh(governance_values),
            0.0,
        )
        total_short_boost = severe_short_boost + governance_short_boost

        # Lower short_ranking_score => higher short priority
        short_ranking_scores = np.where(
            short_eligible_mask,
            standardized_scores - total_short_boost,
            np.inf,
        )
        valid_short_count = int(np.isfinite(short_ranking_scores).sum())
        if valid_short_count > 0:
            short_target_count = min(max(1, int(short_k)), valid_short_count)
            short_order = np.argsort(short_ranking_scores)[:valid_short_count]
            short_candidates = [int(idx) for idx in short_order if int(idx) not in chosen_long_set]
            short_rank_map = {idx: rank_pos for rank_pos, idx in enumerate(short_candidates)}

            held_short_indices = np.where(previous_weights < 0.0)[0]
            kept_short = sorted(
                [
                    int(idx) for idx in held_short_indices
                    if int(idx) in short_rank_map and short_rank_map[int(idx)] < short_target_count * hold_buffer
                ],
                key=lambda idx: short_rank_map[idx],
            )[:short_target_count]
            chosen_short = list(kept_short)
            for idx in short_candidates:
                if len(chosen_short) >= short_target_count:
                    break
                if idx not in chosen_short:
                    chosen_short.append(idx)

            if chosen_short:
                target_weights[chosen_short] = -(gross_exposure * clamped_short_ratio) / len(chosen_short)
                boosted_selected = tuple(
                    idx for idx in chosen_short if total_short_boost[idx] > 0.05
                )
                diagnostics.short_resonance_selected_count = len(boosted_selected)
                diagnostics.short_resonance_indices = boosted_selected

    return target_weights, diagnostics


__all__ = [
    "MAX_SHORT_EXPOSURE_CAP",
    "LongShortGateConfig",
    "LongShortGateBundle",
    "GateRebalanceDiagnostics",
    "build_long_short_gate_bundle",
    "select_long_short_target_weights",
]
