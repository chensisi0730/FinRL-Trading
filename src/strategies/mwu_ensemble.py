"""Strictly causal Fixed-Share Multiplicative Weights Update (MWU) online expert ensembling.

Provides a zero-retraining, model-agnostic online weighting engine for combining multiple
out-of-sample model predictions (or multiple random seeds) across StockFormer and FuturesCTA:

1. Strictly Causal Delayed Feedback (Zero Look-Ahead Bias):
   - At decision step ``t``, expert weights ``w[t]`` depend ONLY on realized expert feedback
     at steps ``<= t - signal_lag_days``.
   - StockFormer uses ``signal_lag_days = 2`` (signal at close[t], entry close[t+1], realized
     return ``ret_next[t] = close[t+2]/close[t+1] - 1`` observed at close[t+2]).
   - FuturesCTA uses ``signal_lag_days = 1`` (signal at close[t], realized at close[t+1]).

2. Fixed-Share (Discounted) MWU Update:
   - Standard exponential update: ``w_tilde_k = w_k * exp(eta * clipped_feedback_k)``
   - Gentle shrinkage toward uniform distribution (``share_alpha``) so previously down-weighted
     experts can quickly recover when market regimes flip (e.g., bull -> high-VIX bear).
   - Hard floor ``min_expert_weight`` prevents complete expert collapse.

3. Supports Two Causal Expert Feedback Signals:
   - ``long_short_return`` (default): realized Top-K long minus Bottom-K short spread return
     of each expert on the lagged bar, normalized by rolling volatility.
   - ``rank_ic``: realized cross-sectional Pearson/Rank IC of each expert on the lagged bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass(frozen=True)
class MWUConfig:
    """Configuration for strictly causal Fixed-Share MWU online expert weighting."""

    learning_rate: float = 2.0              # Exponential update sensitivity (eta)
    share_alpha: float = 0.02               # Fixed-share shrinkage toward uniform (regime-switch adaptability)
    min_expert_weight: float = 0.05         # Hard floor per expert (auto-capped at 1/K)
    signal_lag_days: int = 1                # Strict settlement lag (2 for StockFormer, 1 for FuturesCTA)
    feedback_metric: str = "long_short_return"  # "long_short_return" or "rank_ic"
    long_short_tail_ratio: float = 0.15     # Top/bottom tail fraction for long_short_return feedback
    short_feedback_weight: float = 0.30     # Matches 30% short exposure policy
    feedback_clip: float = 2.5              # Clip standardized expert feedback per bar
    standardize_scores: bool = True         # Cross-sectionally z-score each expert before blending


@dataclass
class MWUEnsembleResult:
    """Outputs from causal MWU online expert ensembling."""

    expert_names: List[str]
    mwu_scores: np.ndarray                  # [T, N] float32 causally MWU-blended scores
    equal_weight_scores: np.ndarray         # [T, N] float32 static equal-weight baseline scores
    weight_history: np.ndarray              # [T, K] float32 per-step causal expert weights
    expert_feedback: np.ndarray             # [T, K] float32 realized per-step feedback
    average_weights: Dict[str, float]
    latest_weights: Dict[str, float]


def _cross_sectional_zscore_matrix(
    scores: np.ndarray,
    valid_mask: np.ndarray,
    clip_limit: float = 5.0,
) -> np.ndarray:
    """Standardize each timestamp's cross-section to zero mean & unit std (strictly same-bar causal)."""
    num_steps, num_assets = scores.shape
    out = np.full((num_steps, num_assets), np.nan, dtype=np.float32)
    for t in range(num_steps):
        row = scores[t]
        mask = valid_mask[t] & np.isfinite(row)
        if mask.sum() < 2:
            continue
        vals = row[mask].astype(np.float64)
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals))
        if std_val < 1e-8:
            out[t, mask] = 0.0
        else:
            out[t, mask] = np.clip((vals - mean_val) / std_val, -clip_limit, clip_limit).astype(np.float32)
    return out


def _compute_single_step_feedback(
    z_scores_row: np.ndarray,
    realized_returns_row: np.ndarray,
    valid_row: np.ndarray,
    config: MWUConfig,
) -> float:
    """Compute realized feedback for one expert on a single already-settled bar."""
    mask = valid_row & np.isfinite(z_scores_row) & np.isfinite(realized_returns_row)
    count = int(mask.sum())
    if count < 4:
        return 0.0

    s_vals = z_scores_row[mask].astype(np.float64)
    r_vals = realized_returns_row[mask].astype(np.float64)

    if config.feedback_metric == "rank_ic":
        s_std = float(np.std(s_vals))
        r_std = float(np.std(r_vals))
        if s_std < 1e-8 or r_std < 1e-8:
            return 0.0
        return float(np.corrcoef(s_vals, r_vals)[0, 1])

    # Default: realized risk-normalized long/short portfolio return (70% long / 30% short)
    tail_k = max(2, int(round(count * float(config.long_short_tail_ratio))))
    order = np.argsort(s_vals)
    short_idx = order[:tail_k]
    long_idx = order[-tail_k:]

    long_ret = float(np.mean(r_vals[long_idx]))
    short_ret = -float(np.mean(r_vals[short_idx]))
    w_short = min(max(0.0, float(config.short_feedback_weight)), 0.30)
    w_long = 1.0 - w_short
    port_ret = w_long * long_ret + w_short * short_ret

    # Normalize by cross-sectional return dispersion so high-vol crash days don't saturate exp()
    cs_vol = max(float(np.std(r_vals)), 5e-3)
    return port_ret / cs_vol


def compute_mwu_ensemble_scores(
    expert_scores_list: Sequence[np.ndarray],
    expert_names: Sequence[str],
    next_returns: np.ndarray,
    valid_mask: np.ndarray,
    config: MWUConfig = MWUConfig(),
) -> MWUEnsembleResult:
    """Run strictly causal Fixed-Share MWU online ensembling across K expert score matrices.

    Args:
        expert_scores_list: K arrays of shape [T, N] (NaN allowed for missing/ineligible entries).
        expert_names: K human-readable expert names.
        next_returns: [T, N] realized return aligned with step t (settled at t + signal_lag_days).
        valid_mask: [T, N] bool mask of eligible tradable assets at step t.
        config: MWUConfig controlling learning rate, fixed-share decay, and settlement lag.
    """
    num_experts = len(expert_scores_list)
    if num_experts < 2:
        raise ValueError(f"MWU ensembling requires at least 2 experts, got {num_experts}.")
    if len(expert_names) != num_experts:
        raise ValueError("expert_names length must match expert_scores_list length.")

    num_steps, num_assets = next_returns.shape
    for idx, mat in enumerate(expert_scores_list):
        if mat.shape != (num_steps, num_assets):
            raise ValueError(
                f"Expert '{expert_names[idx]}' shape {mat.shape} != expected {(num_steps, num_assets)}."
            )

    if config.standardize_scores:
        norm_experts = [
            _cross_sectional_zscore_matrix(mat, valid_mask) for mat in expert_scores_list
        ]
    else:
        norm_experts = [mat.astype(np.float32, copy=True) for mat in expert_scores_list]

    stacked = np.stack(norm_experts, axis=0)  # [K, T, N]
    expert_feedback = np.zeros((num_steps, num_experts), dtype=np.float64)
    for k in range(num_experts):
        for t in range(num_steps):
            expert_feedback[t, k] = _compute_single_step_feedback(
                z_scores_row=stacked[k, t],
                realized_returns_row=next_returns[t],
                valid_row=valid_mask[t],
                config=config,
            )

    lag = max(1, int(config.signal_lag_days))
    eta = max(0.0, float(config.learning_rate))
    alpha = min(max(0.0, float(config.share_alpha)), 0.50)
    floor_w = min(max(0.0, float(config.min_expert_weight)), 1.0 / num_experts)
    fb_clip = max(0.2, float(config.feedback_clip))

    uniform_w = np.full(num_experts, 1.0 / num_experts, dtype=np.float64)
    current_w = uniform_w.copy()

    weight_history = np.zeros((num_steps, num_experts), dtype=np.float64)
    mwu_scores = np.full((num_steps, num_assets), np.nan, dtype=np.float32)
    eq_scores = np.full((num_steps, num_assets), np.nan, dtype=np.float32)

    for t in range(num_steps):
        # Strictly causal update: at step t, only feedback from step (t - lag) has just settled
        settled_idx = t - lag
        if settled_idx >= 0:
            fb_vec = expert_feedback[settled_idx]
            # Center feedback across experts so only relative outperformance shifts weights
            rel_fb = np.clip(fb_vec - float(np.mean(fb_vec)), -fb_clip, fb_clip)
            if np.any(np.abs(rel_fb) > 1e-12):
                log_update = eta * rel_fb
                log_update -= float(np.max(log_update))  # numerical stability
                updated = current_w * np.exp(log_update)
                updated_sum = float(updated.sum())
                if updated_sum > 1e-12:
                    updated /= updated_sum
                    # Fixed-Share shrinkage toward uniform + hard weight floor
                    updated = (1.0 - alpha) * updated + alpha * uniform_w
                    updated = np.maximum(updated, floor_w)
                    updated /= float(updated.sum())
                    current_w = updated

        weight_history[t] = current_w

        # Blend available expert scores at step t using strictly causal weights current_w
        slice_kn = stacked[:, t, :]  # [K, N]
        finite_kn = np.isfinite(slice_kn)
        any_valid_n = valid_mask[t] & finite_kn.any(axis=0)
        if np.any(any_valid_n):
            safe_scores = np.where(finite_kn, slice_kn, 0.0)
            w_eff = np.where(finite_kn, current_w[:, None], 0.0)
            w_denom = np.maximum(w_eff.sum(axis=0), 1e-8)
            mwu_row = (safe_scores * w_eff).sum(axis=0) / w_denom
            mwu_scores[t, any_valid_n] = mwu_row[any_valid_n].astype(np.float32)

            eq_eff = np.where(finite_kn, 1.0, 0.0)
            eq_denom = np.maximum(eq_eff.sum(axis=0), 1e-8)
            eq_row = (safe_scores * eq_eff).sum(axis=0) / eq_denom
            eq_scores[t, any_valid_n] = eq_row[any_valid_n].astype(np.float32)

    names_list = [str(name) for name in expert_names]
    active_rows = np.isfinite(mwu_scores).any(axis=1)
    if np.any(active_rows):
        mean_w = weight_history[active_rows].mean(axis=0)
        last_w = weight_history[np.where(active_rows)[0][-1]]
    else:
        mean_w = uniform_w
        last_w = uniform_w

    return MWUEnsembleResult(
        expert_names=names_list,
        mwu_scores=mwu_scores,
        equal_weight_scores=eq_scores,
        weight_history=weight_history.astype(np.float32),
        expert_feedback=expert_feedback.astype(np.float32),
        average_weights={name: round(float(val), 4) for name, val in zip(names_list, mean_w)},
        latest_weights={name: round(float(val), 4) for name, val in zip(names_list, last_w)},
    )


__all__ = [
    "MWUConfig",
    "MWUEnsembleResult",
    "compute_mwu_ensemble_scores",
]
