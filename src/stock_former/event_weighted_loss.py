"""Event-weighted cross-sectional ranking loss for StockFormer.

Amplifies training gradients on stocks experiencing high-signal SEC EDGAR 8-K/6-K
corporate events (severe-negative shocks, earnings releases, M&A/material agreements,
governance distress) without altering the inference architecture or leaking future data.

Key design principles:
1. Strict causality: per-(timestamp, stock) weights ``W[t, i] >= 1.0`` are constructed
   solely from causal SEC event decay channels available at or before timestamp ``t``.
2. Exact baseline equivalence: when ``event_weights`` is ``None`` (or disabled), the loss
   reduces exactly to standard masked Pearson IC + top-tail ListNet + auxiliary IC.
3. Long-short tail awareness: when event-weighted loss is enabled, ListNet combines
   top-tail (long selection) and bottom-tail (avoiding landmines / 30% short basket)
   event-weighted cross-entropy while preserving loss scale.
4. Decoupled & reusable: shared by both single-GPU/DataParallel (``train.py``) and
   multi-GPU FSDP (``distributed.py``) trainers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .sec_event_features import SEC_EVENT_FEATURES


@dataclass(frozen=True)
class EventLossWeightConfig:
    """Hyperparameters governing SEC event sample weighting in the training loss."""

    enabled: bool = False
    strength: float = 1.0
    severe_negative_boost: float = 2.0
    earnings_boost: float = 0.8
    positive_catalyst_boost: float = 0.6
    negative_governance_boost: float = 0.5
    max_weight: float = 4.0
    bottom_tail_ratio: float = 0.30


def _normalize_ticker_symbol(ticker_symbol: str) -> str:
    return str(ticker_symbol).upper().replace("-", ".").replace("/", ".")


def _extract_aligned_sec_channels(
    panel: Dict[str, np.ndarray],
    sec_cache_path: Path,
    auto_build_fn: Optional[Callable[[], Path]] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """Load the 4 causal SEC shock/event decay channels aligned to ``panel['dates']`` & ``panel['tickers']``."""
    required_channels = (
        "sec_severe_negative_decay5",
        "sec_earnings_window_decay5",
        "sec_positive_catalyst_decay10",
        "sec_negative_governance_decay10",
    )

    # Fast path: channels already attached in panel["feats"]
    existing_names = [str(name) for name in panel["feature_names"]]
    if all(channel in existing_names for channel in required_channels):
        return {
            channel: panel["feats"][:, :, existing_names.index(channel)].astype(np.float32)
            for channel in required_channels
        }

    # Fallback path: read directly from sec_event_features*.npz (build if missing)
    if not sec_cache_path.exists():
        if auto_build_fn is not None:
            auto_build_fn()
        else:
            print(
                f"[event-loss] warning: SEC cache {sec_cache_path} not found; falling back to uniform weights",
                flush=True,
            )
            return None

    cache_archive = np.load(sec_cache_path, allow_pickle=False)
    cached_feats = cache_archive["feats"]
    cached_dates = [str(item) for item in cache_archive["dates"]]
    cached_tickers = [_normalize_ticker_symbol(item) for item in cache_archive["tickers"]]
    cached_names = [str(item) for item in cache_archive["feature_names"]]

    if not all(channel in cached_names for channel in required_channels):
        print("[event-loss] warning: SEC cache missing required event channels; falling back to uniform weights", flush=True)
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

    return {
        channel: aligned_tensor[:, :, cached_names.index(channel)]
        for channel in required_channels
    }


def build_event_loss_weight_matrix(
    panel: Dict[str, np.ndarray],
    sec_cache_path: Path,
    weight_config: EventLossWeightConfig,
    auto_build_fn: Optional[Callable[[], Path]] = None,
) -> Optional[np.ndarray]:
    """Build causal ``[T, N]`` float32 sample weights >= 1.0 for event-weighted loss training.

    Returns ``None`` when ``weight_config.enabled`` is False or ``strength <= 0``.
    """
    if not weight_config.enabled or weight_config.strength <= 0.0:
        return None

    sec_channels = _extract_aligned_sec_channels(
        panel=panel,
        sec_cache_path=sec_cache_path,
        auto_build_fn=auto_build_fn,
    )
    if sec_channels is None:
        return None

    severe_negative_shock = np.tanh(np.clip(sec_channels["sec_severe_negative_decay5"], 0.0, 5.0))
    earnings_window_signal = np.tanh(np.clip(sec_channels["sec_earnings_window_decay5"], 0.0, 3.0))
    positive_catalyst_signal = np.tanh(np.clip(sec_channels["sec_positive_catalyst_decay10"], 0.0, 3.0))
    negative_governance_signal = np.tanh(np.clip(sec_channels["sec_negative_governance_decay10"], 0.0, 3.0))

    raw_event_boost = (
        weight_config.severe_negative_boost * severe_negative_shock
        + weight_config.earnings_boost * earnings_window_signal
        + weight_config.positive_catalyst_boost * positive_catalyst_signal
        + weight_config.negative_governance_boost * negative_governance_signal
    )
    max_weight_cap = max(1.0, float(weight_config.max_weight))
    event_weight_matrix = np.clip(
        1.0 + float(weight_config.strength) * raw_event_boost,
        1.0,
        max_weight_cap,
    ).astype(np.float32)
    event_weight_matrix = np.nan_to_num(event_weight_matrix, nan=1.0, posinf=max_weight_cap, neginf=1.0)

    eligible_mask = panel.get("eligible")
    if eligible_mask is not None and eligible_mask.any():
        eligible_weights = event_weight_matrix[eligible_mask]
        boosted_ratio_pct = float((eligible_weights > 1.05).mean()) * 100.0
        mean_weight = float(eligible_weights.mean())
        p99_weight = float(np.percentile(eligible_weights, 99))
        max_weight_val = float(eligible_weights.max())
        print(
            f"[event-loss] built SEC event weights: boosted={boosted_ratio_pct:.1f}% "
            f"mean={mean_weight:.3f} p99={p99_weight:.2f} max={max_weight_val:.2f} "
            f"(strength={weight_config.strength:.2f}, bottom_tail={weight_config.bottom_tail_ratio:.2f})",
            flush=True,
        )
    return event_weight_matrix


def compute_weighted_masked_ic(
    predicted_scores: torch.Tensor,
    target_returns: torch.Tensor,
    valid_mask: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute per-timestamp (weighted) Pearson correlation across masked stocks -> ``[B]``."""
    mask_float = valid_mask.float()
    if sample_weights is None:
        effective_weights = mask_float
    else:
        effective_weights = mask_float * sample_weights.float().clamp(min=0.0)

    weight_sum = effective_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
    weighted_score_mean = (predicted_scores * effective_weights).sum(dim=1, keepdim=True) / weight_sum
    weighted_target_mean = (target_returns * effective_weights).sum(dim=1, keepdim=True) / weight_sum

    centered_scores = predicted_scores - weighted_score_mean
    centered_targets = target_returns - weighted_target_mean

    weighted_covariance = (effective_weights * centered_scores * centered_targets).sum(dim=1)
    weighted_score_var = (effective_weights * centered_scores.pow(2)).sum(dim=1)
    weighted_target_var = (effective_weights * centered_targets.pow(2)).sum(dim=1)
    return weighted_covariance / torch.sqrt(weighted_score_var * weighted_target_var + 1e-12)


def _single_direction_weighted_listnet(
    predicted_scores: torch.Tensor,
    target_returns: torch.Tensor,
    valid_mask: torch.Tensor,
    sample_weights: Optional[torch.Tensor],
    temperature: float,
) -> torch.Tensor:
    """Compute one-sided cross-entropy ListNet with optional event-weight re-weighting -> ``[B]``."""
    negative_fill = torch.finfo(predicted_scores.dtype).min / 4.0
    log_predicted_probs = F.log_softmax(predicted_scores.masked_fill(~valid_mask, negative_fill), dim=1)
    target_probs = F.softmax((target_returns * temperature).masked_fill(~valid_mask, negative_fill), dim=1)

    if sample_weights is not None:
        weighted_target_probs = target_probs * sample_weights.float().clamp(min=0.0)
        weighted_target_probs = weighted_target_probs.masked_fill(~valid_mask, 0.0)
        normalizer = weighted_target_probs.sum(dim=1, keepdim=True).clamp(min=1e-8)
        target_probs = weighted_target_probs / normalizer

    return -(target_probs * log_predicted_probs.masked_fill(~valid_mask, 0.0)).sum(dim=1)


def compute_event_weighted_listnet(
    predicted_scores: torch.Tensor,
    target_returns: torch.Tensor,
    valid_mask: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
    temperature: float = 2.0,
    bottom_tail_ratio: float = 0.0,
) -> torch.Tensor:
    """Compute event-weighted ListNet ranking loss with optional bottom-tail (short/landmine) symmetry."""
    top_tail_loss = _single_direction_weighted_listnet(
        predicted_scores=predicted_scores,
        target_returns=target_returns,
        valid_mask=valid_mask,
        sample_weights=sample_weights,
        temperature=temperature,
    )
    clamped_bottom_ratio = min(max(float(bottom_tail_ratio), 0.0), 0.50)
    if sample_weights is None or clamped_bottom_ratio <= 0.0:
        return top_tail_loss

    bottom_tail_loss = _single_direction_weighted_listnet(
        predicted_scores=-predicted_scores,
        target_returns=-target_returns,
        valid_mask=valid_mask,
        sample_weights=sample_weights,
        temperature=temperature,
    )
    return (1.0 - clamped_bottom_ratio) * top_tail_loss + clamped_bottom_ratio * bottom_tail_loss


def _weighted_batch_mean(
    per_date_values: torch.Tensor,
    date_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute batch mean over timestamps, optionally weighted by causal macro-regime date weights."""
    if date_weights is None:
        return per_date_values.mean()
    safe_weights = date_weights.float().clamp(min=0.0)
    return (per_date_values * safe_weights).sum() / safe_weights.sum().clamp(min=1e-6)


def compute_stockformer_training_loss(
    main_scores: torch.Tensor,
    aux_scores: torch.Tensor,
    main_targets: torch.Tensor,
    aux_targets: torch.Tensor,
    main_mask: torch.Tensor,
    aux_mask: torch.Tensor,
    listnet_weight: float,
    aux_weight: float,
    num_stocks: int,
    event_weights: Optional[torch.Tensor] = None,
    bottom_tail_ratio: float = 0.30,
    date_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified StockFormer multi-objective loss shared by single-GPU, DataParallel, and FSDP trainers."""
    main_ic_per_date = -compute_weighted_masked_ic(
        predicted_scores=main_scores,
        target_returns=main_targets,
        valid_mask=main_mask,
        sample_weights=event_weights,
    )
    main_ic_loss = _weighted_batch_mean(main_ic_per_date, date_weights)

    listnet_per_date = compute_event_weighted_listnet(
        predicted_scores=main_scores,
        target_returns=main_targets,
        valid_mask=main_mask,
        sample_weights=event_weights,
        temperature=2.0,
        bottom_tail_ratio=bottom_tail_ratio if event_weights is not None else 0.0,
    ) / math.log(max(int(num_stocks), 2))
    listnet_loss = _weighted_batch_mean(listnet_per_date, date_weights)

    aux_ic_per_date = -compute_weighted_masked_ic(
        predicted_scores=aux_scores,
        target_returns=aux_targets,
        valid_mask=aux_mask,
        sample_weights=event_weights,
    )
    aux_ic_loss = _weighted_batch_mean(aux_ic_per_date, date_weights)

    return main_ic_loss + float(listnet_weight) * listnet_loss + float(aux_weight) * aux_ic_loss


__all__ = [
    "EventLossWeightConfig",
    "SEC_EVENT_FEATURES",
    "build_event_loss_weight_matrix",
    "compute_weighted_masked_ic",
    "compute_event_weighted_listnet",
    "compute_stockformer_training_loss",
]
