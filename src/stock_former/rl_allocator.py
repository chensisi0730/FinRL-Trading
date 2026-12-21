"""Reinforcement Learning (PPO) dynamic long/short capital allocator on top of StockFormer scores.

Design principles:
- Strictly low-coupled from StockFormer training (`src/stock_former/train.py`) and the legacy
  ETF `src/rl_portfolio/` pipeline: consumes saved `oos_scores.npy` + market/macro panel data,
  and reuses `select_long_short_target_weights` for SEC-gated stock selection.
- Hard risk constraint: short exposure is strictly capped at `max_short_ratio` (default 0.30 = 30%),
  and `long_exposure + short_exposure <= 1.0` (no leverage; remainder stays in cash).
- Zero look-ahead bias: all state features are strictly causal, and evaluation is strictly
  walk-forward out-of-sample (expanding training window by calendar year) with exact stock-level
  weight drift and two-sided transaction costs.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.distributions import Normal

from .long_short_gate import (
    MAX_SHORT_EXPOSURE_CAP,
    LongShortGateBundle,
    LongShortGateConfig,
    select_long_short_target_weights,
)


@dataclass
class RLAllocatorConfig:
    """Configuration for PPO-based dynamic long/short exposure allocation."""

    timeframe: str = "1d"
    top_k_long: int = 25
    short_k: int = 10
    hold_buffer: float = 2.0
    rebalance_bars: int = 5
    cost_bps: float = 10.0
    max_short_ratio: float = 0.30
    use_long_short_gate: bool = True

    # Walk-forward split settings
    min_train_years: int = 3

    # PPO hyperparameters
    hidden_dim: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.20
    value_loss_coef: float = 0.50
    entropy_coef: float = 0.015
    max_grad_norm: float = 0.50
    ppo_updates: int = 80
    ppo_epochs_per_update: int = 6
    mini_batch_size: int = 64
    episodes_per_update: int = 4
    ensemble_seeds: int = 3
    base_seed: int = 42

    # Risk-adjusted reward shaping
    return_scale: float = 100.0
    drawdown_penalty: float = 1.50
    downside_volatility_penalty: float = 4.00
    turnover_penalty: float = 0.15
    cash_opportunity_penalty: float = 0.0

    # VIX & Buffett Indicator state feature emphasis (applied AFTER causal z-score)
    vix_feature_weight: float = 1.0
    buffett_feature_weight: float = 1.0

    # Runtime
    device: str = "cuda"


@dataclass
class RebalanceEpisodeData:
    """Precomputed rebalance-step features and unit long/short stock baskets."""

    bar_dates: pd.DatetimeIndex
    rebalance_bar_indices: np.ndarray          # [K] bar index of each rebalance step
    rebalance_dates: pd.DatetimeIndex          # [K] timestamp of each rebalance step
    static_states: np.ndarray                  # [K, D_static] strictly causal market + score + past-leg features
    long_period_returns: np.ndarray            # [K] realized period return of 100% unit long basket
    short_period_returns: np.ndarray           # [K] realized period return of 100% unit short basket
    long_internal_turnovers: np.ndarray        # [K] internal turnover of unit long basket at rebalance k
    short_internal_turnovers: np.ndarray       # [K] internal turnover of unit short basket at rebalance k
    unit_long_weights: np.ndarray              # [K, N] unit long weights (sum = +1.0 or 0.0)
    unit_short_weights: np.ndarray             # [K, N] unit short weights (sum = -1.0 or 0.0)
    return_next_matrix: np.ndarray             # [T, N] aligned next-bar stock returns
    spy_next_returns: np.ndarray               # [T] aligned next-bar SPY returns
    equal_weight_next_returns: np.ndarray      # [T] aligned next-bar eligible-universe EW returns
    spy_prices: np.ndarray                     # [T] aligned SPY prices for trend-gate baseline
    bars_per_year: float


def _causal_expanding_zscore(matrix: np.ndarray, min_periods: int = 20, clip_value: float = 5.0) -> np.ndarray:
    """Apply strictly causal expanding-window standardization along axis 0."""
    num_rows, num_cols = matrix.shape
    cleaned = np.nan_to_num(matrix.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    standardized = np.zeros((num_rows, num_cols), dtype=np.float32)

    cumulative_sum = np.zeros(num_cols, dtype=np.float64)
    cumulative_sq_sum = np.zeros(num_cols, dtype=np.float64)
    for row_idx in range(num_rows):
        row_values = cleaned[row_idx]
        cumulative_sum += row_values
        cumulative_sq_sum += row_values * row_values
        count = row_idx + 1
        if count >= min_periods:
            mean_val = cumulative_sum / count
            variance = np.maximum(cumulative_sq_sum / count - mean_val * mean_val, 1e-8)
            z_row = (row_values - mean_val) / np.sqrt(variance)
            standardized[row_idx] = np.clip(z_row, -clip_value, clip_value).astype(np.float32)
        else:
            standardized[row_idx] = np.clip(row_values, -clip_value, clip_value).astype(np.float32)
    return standardized


def _compute_cross_sectional_score_features(
    score_row: np.ndarray,
    eligible_row: np.ndarray,
    top_k_long: int,
    short_k: int,
) -> np.ndarray:
    """Extract strictly causal cross-sectional score distribution stats for a single bar."""
    valid_mask = eligible_row & np.isfinite(score_row)
    valid_count = int(valid_mask.sum())
    if valid_count < 10:
        return np.zeros(6, dtype=np.float32)

    valid_scores = score_row[valid_mask].astype(np.float64)
    mean_score = float(np.mean(valid_scores))
    std_score = float(np.std(valid_scores))
    safe_std = std_score if std_score > 1e-8 else 1.0
    z_scores = (valid_scores - mean_score) / safe_std

    sorted_z = np.sort(z_scores)
    k_long = min(top_k_long, valid_count)
    k_short = min(short_k, valid_count)
    top_mean = float(np.mean(sorted_z[-k_long:]))
    bottom_mean = float(np.mean(sorted_z[:k_short]))
    spread = top_mean - bottom_mean
    skewness = float(np.mean(z_scores ** 3))
    valid_ratio = float(valid_count) / max(float(len(score_row)), 1.0)

    return np.array(
        [
            np.clip(top_mean, -5.0, 5.0),
            np.clip(bottom_mean, -5.0, 5.0),
            np.clip(spread, -5.0, 10.0),
            np.clip(std_score, 0.0, 5.0),
            np.clip(skewness, -5.0, 5.0),
            valid_ratio,
        ],
        dtype=np.float32,
    )


def _compute_spy_causal_features(spy_prices_full: np.ndarray, bars_per_day: int) -> np.ndarray:
    """Compute strictly causal SPY trend & volatility features for every bar in panel."""
    spy_series = pd.Series(spy_prices_full.astype(np.float64)).ffill().bfill()
    ret_1 = spy_series.pct_change().fillna(0.0)

    w_5d = max(5, 5 * bars_per_day)
    w_20d = max(20, 20 * bars_per_day)
    w_60d = max(60, 60 * bars_per_day)
    w_200d = max(200, 200 * bars_per_day)

    ret_5d = spy_series.pct_change(w_5d).fillna(0.0).clip(-0.5, 0.5)
    ret_20d = spy_series.pct_change(w_20d).fillna(0.0).clip(-0.5, 0.5)
    ret_60d = spy_series.pct_change(w_60d).fillna(0.0).clip(-0.8, 0.8)
    ma_200 = spy_series.rolling(w_200d, min_periods=max(50, w_200d // 2)).mean()
    above_ma200 = ((spy_series / ma_200.replace(0.0, np.nan)) - 1.0).fillna(0.0).clip(-0.5, 0.5)
    vol_20d = (ret_1.rolling(w_20d, min_periods=max(10, w_20d // 2)).std().fillna(0.0) * math.sqrt(252.0 * bars_per_day)).clip(0.0, 1.5)
    rolling_peak = spy_series.rolling(w_200d, min_periods=1).max()
    spy_drawdown = ((spy_series / rolling_peak.replace(0.0, np.nan)) - 1.0).fillna(0.0).clip(-0.8, 0.0)

    return np.stack(
        [
            ret_5d.to_numpy(dtype=np.float32),
            ret_20d.to_numpy(dtype=np.float32),
            ret_60d.to_numpy(dtype=np.float32),
            above_ma200.to_numpy(dtype=np.float32),
            vol_20d.to_numpy(dtype=np.float32),
            spy_drawdown.to_numpy(dtype=np.float32),
        ],
        axis=1,
    )


def _simulate_unit_basket_period(
    initial_weights: np.ndarray,
    period_stock_returns: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Simulate a unit long (+1) or unit short (-1) basket with exact bar-by-bar weight drift.

    Returns (period_compounded_return, end_of_period_drifted_weights).
    """
    weights = initial_weights.astype(np.float64).copy()
    equity = 1.0
    for bar_ret in period_stock_returns:
        safe_ret = np.nan_to_num(bar_ret.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        bar_portfolio_ret = float((weights * safe_ret).sum())
        equity *= max(1.0 + bar_portfolio_ret, 1e-6)
        cash = 1.0 - float(weights.sum())
        new_values = weights * (1.0 + safe_ret)
        total_value = float(new_values.sum()) + cash
        if total_value > 1e-8:
            weights = new_values / total_value
    return equity - 1.0, weights


def build_rebalance_episode_data(
    panel: Dict[str, np.ndarray],
    oos_scores: np.ndarray,
    config: RLAllocatorConfig,
    ls_gate_bundle: Optional[LongShortGateBundle] = None,
) -> RebalanceEpisodeData:
    """Build strictly causal rebalance-step features and unit long/short baskets from OOS scores."""
    all_dates = pd.to_datetime(panel["dates"])
    total_bars = len(all_dates)
    bars_per_year = float(panel.get("bars_per_year", 252.0))
    bars_per_day = max(1, int(round(bars_per_year / 252.0)))

    valid_score_indices = np.where(np.isfinite(oos_scores).any(axis=1))[0]
    valid_score_indices = valid_score_indices[valid_score_indices < total_bars - 2]
    if len(valid_score_indices) < config.rebalance_bars * 10:
        raise RuntimeError(
            f"Not enough OOS score bars ({len(valid_score_indices)}) to build RL allocator dataset."
        )

    aligned_dates = all_dates[valid_score_indices + 2]
    aligned_scores = oos_scores[valid_score_indices]
    aligned_eligible = panel["eligible"][valid_score_indices]
    aligned_ret_next = np.nan_to_num(panel["ret_next"][valid_score_indices].astype(np.float64), nan=0.0)

    # Market & SPY causal features computed on the full panel BEFORE slicing so moving averages are warm
    full_spy = panel["spy"].astype(np.float64)
    full_spy_causal = _compute_spy_causal_features(full_spy, bars_per_day=bars_per_day)
    aligned_spy_causal = full_spy_causal[valid_score_indices]

    full_market_raw = panel["market"].astype(np.float64)
    full_market_z = _causal_expanding_zscore(full_market_raw, min_periods=max(20, 20 * bars_per_day))
    if abs(config.vix_feature_weight - 1.0) > 1e-6 or abs(config.buffett_feature_weight - 1.0) > 1e-6:
        from .macro_regime_weighting import BUFFETT_CHANNEL_NAMES, VIX_CHANNEL_NAMES

        market_names = [str(name) for name in panel.get("market_names", [])]
        for idx, ch_name in enumerate(market_names):
            if ch_name in VIX_CHANNEL_NAMES:
                full_market_z[:, idx] = np.clip(full_market_z[:, idx] * float(config.vix_feature_weight), -8.0, 8.0)
            elif ch_name in BUFFETT_CHANNEL_NAMES:
                full_market_z[:, idx] = np.clip(full_market_z[:, idx] * float(config.buffett_feature_weight), -8.0, 8.0)
    aligned_market_z = full_market_z[valid_score_indices]

    # Benchmark next-bar returns aligned with ret_next
    spy_series = pd.Series(full_spy).ffill()
    spy_next_full = (spy_series.shift(-2) / spy_series.shift(-1) - 1.0).to_numpy()
    aligned_spy_next = np.nan_to_num(spy_next_full[valid_score_indices], nan=0.0)
    aligned_spy_prices = spy_series.to_numpy()[valid_score_indices]
    aligned_ew_next = (aligned_ret_next * aligned_eligible).sum(axis=1) / np.maximum(aligned_eligible.sum(axis=1), 1.0)

    ls_gate_sliced = ls_gate_bundle.slice_rows(valid_score_indices) if ls_gate_bundle is not None else None
    gate_cfg = LongShortGateConfig(enabled=config.use_long_short_gate) if ls_gate_sliced is not None else None

    num_bars, num_stocks = aligned_scores.shape
    rebalance_indices = np.arange(0, num_bars, config.rebalance_bars, dtype=np.int64)
    num_steps = len(rebalance_indices)

    unit_long_weights = np.zeros((num_steps, num_stocks), dtype=np.float32)
    unit_short_weights = np.zeros((num_steps, num_stocks), dtype=np.float32)
    long_period_returns = np.zeros(num_steps, dtype=np.float64)
    short_period_returns = np.zeros(num_steps, dtype=np.float64)
    long_internal_turnovers = np.zeros(num_steps, dtype=np.float64)
    short_internal_turnovers = np.zeros(num_steps, dtype=np.float64)

    previous_combined = np.zeros(num_stocks, dtype=np.float64)
    drifted_unit_long = np.zeros(num_stocks, dtype=np.float64)
    drifted_unit_short = np.zeros(num_stocks, dtype=np.float64)

    score_feature_rows: List[np.ndarray] = []

    for step_idx, bar_idx in enumerate(rebalance_indices):
        next_bar_idx = int(rebalance_indices[step_idx + 1]) if step_idx + 1 < num_steps else num_bars

        target_combined, _ = select_long_short_target_weights(
            raw_scores=aligned_scores[bar_idx],
            eligible_mask=aligned_eligible[bar_idx],
            previous_weights=previous_combined,
            top_k_long=config.top_k_long,
            hold_buffer=config.hold_buffer,
            gross_exposure=1.0,
            short_ratio=MAX_SHORT_EXPOSURE_CAP,
            short_k=config.short_k,
            gate_config=gate_cfg,
            severe_negative_row=ls_gate_sliced.severe_negative_decay[bar_idx] if ls_gate_sliced is not None else None,
            negative_governance_row=ls_gate_sliced.negative_governance_decay[bar_idx] if ls_gate_sliced is not None else None,
            positive_catalyst_row=ls_gate_sliced.positive_catalyst_decay[bar_idx] if ls_gate_sliced is not None else None,
        )

        long_mask = target_combined > 0.0
        short_mask = target_combined < 0.0

        current_unit_long = np.zeros(num_stocks, dtype=np.float64)
        if long_mask.any():
            current_unit_long[long_mask] = target_combined[long_mask] / float(target_combined[long_mask].sum())

        current_unit_short = np.zeros(num_stocks, dtype=np.float64)
        if short_mask.any():
            current_unit_short[short_mask] = target_combined[short_mask] / float(np.abs(target_combined[short_mask]).sum())

        long_internal_turnovers[step_idx] = float(np.abs(current_unit_long - drifted_unit_long).sum())
        short_internal_turnovers[step_idx] = float(np.abs(current_unit_short - drifted_unit_short).sum())

        unit_long_weights[step_idx] = current_unit_long.astype(np.float32)
        unit_short_weights[step_idx] = current_unit_short.astype(np.float32)

        period_ret_slice = aligned_ret_next[bar_idx:next_bar_idx]
        long_ret, drifted_unit_long = _simulate_unit_basket_period(current_unit_long, period_ret_slice)
        short_ret, drifted_unit_short = _simulate_unit_basket_period(current_unit_short, period_ret_slice)

        long_period_returns[step_idx] = long_ret
        short_period_returns[step_idx] = short_ret
        previous_combined = 0.70 * drifted_unit_long + 0.30 * drifted_unit_short

        score_feature_rows.append(
            _compute_cross_sectional_score_features(
                score_row=aligned_scores[bar_idx],
                eligible_row=aligned_eligible[bar_idx],
                top_k_long=config.top_k_long,
                short_k=config.short_k,
            )
        )

    # Strictly causal lagged basket return features (shifted by 1 period so step k only sees <= k-1)
    long_ret_series = pd.Series(long_period_returns)
    short_ret_series = pd.Series(short_period_returns)
    past_long_1 = long_ret_series.shift(1).fillna(0.0).clip(-0.3, 0.3)
    past_long_4 = long_ret_series.shift(1).rolling(4, min_periods=1).sum().fillna(0.0).clip(-0.6, 0.6)
    past_long_12 = long_ret_series.shift(1).rolling(12, min_periods=1).sum().fillna(0.0).clip(-1.0, 1.0)
    past_short_1 = short_ret_series.shift(1).fillna(0.0).clip(-0.3, 0.3)
    past_short_4 = short_ret_series.shift(1).rolling(4, min_periods=1).sum().fillna(0.0).clip(-0.6, 0.6)
    past_short_12 = short_ret_series.shift(1).rolling(12, min_periods=1).sum().fillna(0.0).clip(-1.0, 1.0)
    past_spread_4 = (past_long_4 - past_short_4).clip(-1.0, 1.0)

    lagged_leg_features = np.stack(
        [
            past_long_1.to_numpy(dtype=np.float32),
            past_long_4.to_numpy(dtype=np.float32),
            past_long_12.to_numpy(dtype=np.float32),
            past_short_1.to_numpy(dtype=np.float32),
            past_short_4.to_numpy(dtype=np.float32),
            past_short_12.to_numpy(dtype=np.float32),
            past_spread_4.to_numpy(dtype=np.float32),
        ],
        axis=1,
    )

    static_states = np.concatenate(
        [
            aligned_market_z[rebalance_indices],
            aligned_spy_causal[rebalance_indices],
            np.stack(score_feature_rows, axis=0),
            lagged_leg_features,
        ],
        axis=1,
    ).astype(np.float32)
    static_states = np.nan_to_num(static_states, nan=0.0, posinf=0.0, neginf=0.0)

    return RebalanceEpisodeData(
        bar_dates=aligned_dates,
        rebalance_bar_indices=rebalance_indices,
        rebalance_dates=aligned_dates[rebalance_indices],
        static_states=static_states,
        long_period_returns=long_period_returns,
        short_period_returns=short_period_returns,
        long_internal_turnovers=long_internal_turnovers,
        short_internal_turnovers=short_internal_turnovers,
        unit_long_weights=unit_long_weights,
        unit_short_weights=unit_short_weights,
        return_next_matrix=aligned_ret_next,
        spy_next_returns=aligned_spy_next,
        equal_weight_next_returns=aligned_ew_next,
        spy_prices=aligned_spy_prices,
        bars_per_year=bars_per_year,
    )


class PortfolioAllocationEnv:
    """Fast rebalance-step RL environment for PPO training with hard <=30% short cap."""

    DYNAMIC_STATE_DIM = 4  # [prev_long_exposure, prev_short_exposure, current_drawdown, rolling_volatility]

    def __init__(
        self,
        episode_data: RebalanceEpisodeData,
        step_indices: np.ndarray,
        config: RLAllocatorConfig,
    ) -> None:
        self.episode_data = episode_data
        self.step_indices = np.asarray(step_indices, dtype=np.int64)
        self.config = config
        self.max_short_ratio = min(max(0.0, float(config.max_short_ratio)), MAX_SHORT_EXPOSURE_CAP)
        self.cost_rate = float(config.cost_bps) / 1e4
        self.state_dim = episode_data.static_states.shape[1] + self.DYNAMIC_STATE_DIM

        self._cursor = 0
        self._equity = 1.0
        self._peak_equity = 1.0
        self._previous_long_exposure = 0.70
        self._previous_short_exposure = 0.0
        self._recent_returns: List[float] = []

    def reset(self) -> np.ndarray:
        self._cursor = 0
        self._equity = 1.0
        self._peak_equity = 1.0
        self._previous_long_exposure = 0.0
        self._previous_short_exposure = 0.0
        self._recent_returns = []
        return self._build_observation()

    def _build_observation(self) -> np.ndarray:
        step_idx = int(self.step_indices[self._cursor])
        static_vec = self.episode_data.static_states[step_idx]
        drawdown = (self._equity / max(self._peak_equity, 1e-8)) - 1.0
        rolling_vol = float(np.std(self._recent_returns[-12:])) if len(self._recent_returns) >= 3 else 0.0
        dynamic_vec = np.array(
            [
                self._previous_long_exposure,
                self._previous_short_exposure,
                float(np.clip(drawdown, -0.8, 0.0)),
                float(np.clip(rolling_vol * 10.0, 0.0, 3.0)),
            ],
            dtype=np.float32,
        )
        return np.concatenate([static_vec, dynamic_vec], axis=0)

    def decode_action(self, raw_action: np.ndarray) -> Tuple[float, float]:
        """Map unconstrained continuous action [a0, a1] in [0, 1]^2 to (long_exposure, short_exposure).

        Guarantees:
        - `0.0 <= gross_exposure <= 1.0`
        - `0.0 <= short_exposure <= max_short_ratio` (<= 0.30)
        - `long_exposure + short_exposure == gross_exposure <= 1.0`
        """
        gross_exposure = float(np.clip(raw_action[0], 0.0, 1.0))
        short_fraction = float(np.clip(raw_action[1], 0.0, 1.0))
        short_exposure = gross_exposure * short_fraction * self.max_short_ratio
        long_exposure = gross_exposure - short_exposure
        return long_exposure, short_exposure

    def step(self, raw_action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        step_idx = int(self.step_indices[self._cursor])
        long_exposure, short_exposure = self.decode_action(raw_action)

        long_ret = float(self.episode_data.long_period_returns[step_idx])
        short_ret = float(self.episode_data.short_period_returns[step_idx])
        gross_ret = long_exposure * long_ret + short_exposure * short_ret

        approx_turnover = (
            long_exposure * float(self.episode_data.long_internal_turnovers[step_idx])
            + short_exposure * float(self.episode_data.short_internal_turnovers[step_idx])
            + abs(long_exposure - self._previous_long_exposure)
            + abs(short_exposure - self._previous_short_exposure)
        )
        net_ret = gross_ret - approx_turnover * self.cost_rate
        log_ret = math.log(max(1.0 + net_ret, 1e-4))

        previous_drawdown = max(0.0, 1.0 - self._equity / max(self._peak_equity, 1e-8))
        self._equity *= max(1.0 + net_ret, 1e-4)
        self._peak_equity = max(self._peak_equity, self._equity)
        current_drawdown = max(0.0, 1.0 - self._equity / max(self._peak_equity, 1e-8))
        drawdown_increase = max(0.0, current_drawdown - previous_drawdown)

        downside_sq = min(net_ret, 0.0) ** 2
        cash_exposure = max(0.0, 1.0 - long_exposure - short_exposure)
        allocation_change = abs(long_exposure - self._previous_long_exposure) + abs(
            short_exposure - self._previous_short_exposure
        )

        reward = (
            self.config.return_scale * log_ret
            - self.config.drawdown_penalty * self.config.return_scale * drawdown_increase
            - self.config.downside_volatility_penalty * self.config.return_scale * downside_sq
            - self.config.turnover_penalty * allocation_change
            - self.config.cash_opportunity_penalty * cash_exposure
        )

        self._previous_long_exposure = long_exposure
        self._previous_short_exposure = short_exposure
        self._recent_returns.append(net_ret)

        self._cursor += 1
        done = self._cursor >= len(self.step_indices)
        next_obs = (
            np.zeros(self.state_dim, dtype=np.float32) if done else self._build_observation()
        )
        info = {
            "long_exposure": long_exposure,
            "short_exposure": short_exposure,
            "net_return": net_ret,
            "drawdown": current_drawdown,
        }
        return next_obs, float(reward), done, info


class ActorCriticPolicy(nn.Module):
    """Continuous-action Squashed-Gaussian Actor-Critic network for PPO."""

    def __init__(self, state_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.actor_mean_head = nn.Linear(hidden_dim, 2)
        self.actor_log_std = nn.Parameter(torch.tensor([-0.7, -0.7], dtype=torch.float32))
        self.critic_head = nn.Linear(hidden_dim, 1)

        # Initialize near moderate bullish exposure (~0.75 gross, ~0.10 short share) for stable early rollouts
        nn.init.zeros_(self.actor_mean_head.weight)
        with torch.no_grad():
            self.actor_mean_head.bias.copy_(torch.tensor([1.0, -1.0], dtype=torch.float32))
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)

    def _distribution(self, states: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        hidden = self.feature_extractor(states)
        mean = self.actor_mean_head(hidden)
        log_std = torch.clamp(self.actor_log_std, min=-3.0, max=0.5)
        std = torch.exp(log_std).expand_as(mean)
        value = self.critic_head(hidden).squeeze(-1)
        return Normal(mean, std), value

    def sample_action(
        self,
        states: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (action_01, raw_z, log_prob, value)."""
        dist, value = self._distribution(states)
        if deterministic:
            raw_z = dist.mean
        else:
            raw_z = dist.rsample()
        action_01 = torch.sigmoid(raw_z)
        # Change-of-variables log-Jacobian for sigmoid squashing
        log_prob = dist.log_prob(raw_z) - torch.log(action_01 * (1.0 - action_01) + 1e-6)
        return action_01, raw_z, log_prob.sum(dim=-1), value

    def evaluate_actions(
        self,
        states: torch.Tensor,
        raw_z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (log_prob, entropy, value) for stored pre-sigmoid actions `raw_z`."""
        dist, value = self._distribution(states)
        action_01 = torch.sigmoid(raw_z)
        log_prob = (dist.log_prob(raw_z) - torch.log(action_01 * (1.0 - action_01) + 1e-6)).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value


def _compute_gae_returns(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE) advantages and discounted value targets."""
    num_steps = len(rewards)
    advantages = np.zeros(num_steps, dtype=np.float32)
    last_gae = 0.0
    for idx in reversed(range(num_steps)):
        next_non_terminal = 0.0 if dones[idx] else 1.0
        next_value = 0.0 if (idx == num_steps - 1 or dones[idx]) else float(values[idx + 1])
        delta = float(rewards[idx]) + gamma * next_value * next_non_terminal - float(values[idx])
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[idx] = last_gae
    returns = advantages + values
    return advantages, returns


def train_ppo_single_seed(
    episode_data: RebalanceEpisodeData,
    train_step_indices: np.ndarray,
    config: RLAllocatorConfig,
    seed: int,
    device: torch.device,
) -> ActorCriticPolicy:
    """Train one ActorCriticPolicy via vectorized-rollout PPO on `train_step_indices`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    step_indices = np.asarray(train_step_indices, dtype=np.int64)
    num_steps = len(step_indices)
    num_envs = max(1, int(config.episodes_per_update))
    static_dim = episode_data.static_states.shape[1]
    state_dim = static_dim + PortfolioAllocationEnv.DYNAMIC_STATE_DIM
    max_short_ratio = min(max(0.0, float(config.max_short_ratio)), MAX_SHORT_EXPOSURE_CAP)
    cost_rate = float(config.cost_bps) / 1e4

    # Pre-stage slice tensors on device to eliminate per-step host-device transfers
    static_seq = torch.from_numpy(episode_data.static_states[step_indices]).to(device)        # [T, D_static]
    long_ret_seq = torch.from_numpy(episode_data.long_period_returns[step_indices].astype(np.float32)).to(device)
    short_ret_seq = torch.from_numpy(episode_data.short_period_returns[step_indices].astype(np.float32)).to(device)
    long_turn_seq = torch.from_numpy(episode_data.long_internal_turnovers[step_indices].astype(np.float32)).to(device)
    short_turn_seq = torch.from_numpy(episode_data.short_internal_turnovers[step_indices].astype(np.float32)).to(device)

    policy = ActorCriticPolicy(state_dim=state_dim, hidden_dim=config.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    for _update_idx in range(config.ppo_updates):
        states_buf = torch.empty((num_steps, num_envs, state_dim), dtype=torch.float32, device=device)
        raw_z_buf = torch.empty((num_steps, num_envs, 2), dtype=torch.float32, device=device)
        log_probs_buf = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        rewards_buf = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        values_buf = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)

        equity = torch.ones(num_envs, dtype=torch.float32, device=device)
        peak_equity = torch.ones(num_envs, dtype=torch.float32, device=device)
        prev_long = torch.zeros(num_envs, dtype=torch.float32, device=device)
        prev_short = torch.zeros(num_envs, dtype=torch.float32, device=device)
        # Ring buffer of last 12 period returns for rolling volatility feature
        ret_window = torch.zeros((num_envs, 12), dtype=torch.float32, device=device)

        policy.eval()
        with torch.no_grad():
            for t in range(num_steps):
                drawdown = torch.clamp((equity / torch.clamp(peak_equity, min=1e-8)) - 1.0, min=-0.8, max=0.0)
                if t >= 3:
                    valid_w = min(t, 12)
                    rolling_vol = torch.clamp(ret_window[:, :valid_w].std(dim=1, unbiased=False) * 10.0, 0.0, 3.0)
                else:
                    rolling_vol = torch.zeros(num_envs, dtype=torch.float32, device=device)

                static_t = static_seq[t].unsqueeze(0).expand(num_envs, -1)
                dyn_t = torch.stack([prev_long, prev_short, drawdown, rolling_vol], dim=1)
                obs_t = torch.cat([static_t, dyn_t], dim=1)

                action_01, raw_z, log_prob, value = policy.sample_action(obs_t, deterministic=False)
                gross_exp = torch.clamp(action_01[:, 0], 0.0, 1.0)
                short_frac = torch.clamp(action_01[:, 1], 0.0, 1.0)
                short_exp = gross_exp * short_frac * max_short_ratio
                long_exp = gross_exp - short_exp

                gross_ret = long_exp * long_ret_seq[t] + short_exp * short_ret_seq[t]
                approx_turn = (
                    long_exp * long_turn_seq[t]
                    + short_exp * short_turn_seq[t]
                    + torch.abs(long_exp - prev_long)
                    + torch.abs(short_exp - prev_short)
                )
                net_ret = gross_ret - approx_turn * cost_rate
                log_ret = torch.log(torch.clamp(1.0 + net_ret, min=1e-4))

                prev_dd = torch.clamp(1.0 - equity / torch.clamp(peak_equity, min=1e-8), min=0.0)
                equity = equity * torch.clamp(1.0 + net_ret, min=1e-4)
                peak_equity = torch.maximum(peak_equity, equity)
                curr_dd = torch.clamp(1.0 - equity / torch.clamp(peak_equity, min=1e-8), min=0.0)
                dd_inc = torch.clamp(curr_dd - prev_dd, min=0.0)

                downside_sq = torch.clamp(net_ret, max=0.0) ** 2
                cash_exp = torch.clamp(1.0 - long_exp - short_exp, min=0.0)
                alloc_change = torch.abs(long_exp - prev_long) + torch.abs(short_exp - prev_short)

                reward_t = (
                    config.return_scale * log_ret
                    - config.drawdown_penalty * config.return_scale * dd_inc
                    - config.downside_volatility_penalty * config.return_scale * downside_sq
                    - config.turnover_penalty * alloc_change
                    - config.cash_opportunity_penalty * cash_exp
                )

                states_buf[t] = obs_t
                raw_z_buf[t] = raw_z
                log_probs_buf[t] = log_prob
                rewards_buf[t] = reward_t
                values_buf[t] = value

                prev_long = long_exp
                prev_short = short_exp
                ret_window = torch.roll(ret_window, shifts=1, dims=1)
                ret_window[:, 0] = net_ret

            # Vectorized GAE computation along time axis
            advantages_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
            last_gae = torch.zeros(num_envs, dtype=torch.float32, device=device)
            for t in reversed(range(num_steps)):
                next_val = torch.zeros(num_envs, dtype=torch.float32, device=device) if t == num_steps - 1 else values_buf[t + 1]
                non_terminal = 0.0 if t == num_steps - 1 else 1.0
                delta = rewards_buf[t] + config.gamma * next_val * non_terminal - values_buf[t]
                last_gae = delta + config.gamma * config.gae_lambda * non_terminal * last_gae
                advantages_buf[t] = last_gae
            returns_buf = advantages_buf + values_buf

        states_t = states_buf.reshape(-1, state_dim)
        raw_z_t = raw_z_buf.reshape(-1, 2)
        old_log_probs_t = log_probs_buf.reshape(-1)
        advantages_t = advantages_buf.reshape(-1)
        returns_t = returns_buf.reshape(-1)

        adv_std = advantages_t.std(unbiased=False)
        if adv_std > 1e-8:
            advantages_t = (advantages_t - advantages_t.mean()) / adv_std

        num_samples = states_t.shape[0]
        batch_size = min(config.mini_batch_size, num_samples)

        policy.train()
        for _epoch in range(config.ppo_epochs_per_update):
            perm = torch.randperm(num_samples, device=device)
            for start_idx in range(0, num_samples, batch_size):
                mb_idx = perm[start_idx : start_idx + batch_size]
                new_log_probs, entropy, new_values = policy.evaluate_actions(states_t[mb_idx], raw_z_t[mb_idx])
                ratio = torch.exp(torch.clamp(new_log_probs - old_log_probs_t[mb_idx], -10.0, 10.0))

                surrogate_1 = ratio * advantages_t[mb_idx]
                surrogate_2 = torch.clamp(ratio, 1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon) * advantages_t[mb_idx]
                actor_loss = -torch.min(surrogate_1, surrogate_2).mean()
                critic_loss = 0.5 * ((new_values - returns_t[mb_idx]) ** 2).mean()
                entropy_bonus = entropy.mean()

                total_loss = actor_loss + config.value_loss_coef * critic_loss - config.entropy_coef * entropy_bonus
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
                optimizer.step()

    policy.eval()
    return policy


def infer_ensemble_allocations(
    policies: Sequence[ActorCriticPolicy],
    episode_data: RebalanceEpisodeData,
    eval_step_indices: np.ndarray,
    config: RLAllocatorConfig,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic ensemble inference over `eval_step_indices` to produce (long_exposures, short_exposures)."""
    env = PortfolioAllocationEnv(episode_data=episode_data, step_indices=eval_step_indices, config=config)
    obs = env.reset()
    done = False

    long_exposures: List[float] = []
    short_exposures: List[float] = []

    with torch.no_grad():
        while not done:
            obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)
            action_sum = np.zeros(2, dtype=np.float64)
            for policy in policies:
                action_01, _raw_z, _lp, _val = policy.sample_action(obs_tensor, deterministic=True)
                action_sum += action_01.squeeze(0).cpu().numpy()
            mean_action = action_sum / max(len(policies), 1)
            obs, _reward, done, info = env.step(mean_action)
            long_exposures.append(info["long_exposure"])
            short_exposures.append(info["short_exposure"])

    return np.asarray(long_exposures, dtype=np.float64), np.asarray(short_exposures, dtype=np.float64)


def evaluate_exact_stock_level(
    episode_data: RebalanceEpisodeData,
    eval_step_indices: np.ndarray,
    long_exposures: np.ndarray,
    short_exposures: np.ndarray,
    cost_bps: float,
) -> Tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Exact stock-level bar-by-bar backtest with weight drift and two-sided transaction costs."""
    start_bar = int(episode_data.rebalance_bar_indices[eval_step_indices[0]])
    last_step = int(eval_step_indices[-1])
    end_bar = (
        int(episode_data.rebalance_bar_indices[last_step + 1])
        if last_step + 1 < len(episode_data.rebalance_bar_indices)
        else len(episode_data.bar_dates)
    )

    num_eval_bars = end_bar - start_bar
    num_stocks = episode_data.unit_long_weights.shape[1]
    cost_rate = float(cost_bps) / 1e4

    # Map bar offset -> (step_idx, long_exp, short_exp)
    rebalance_schedule: Dict[int, Tuple[int, float, float]] = {}
    for local_idx, step_idx in enumerate(eval_step_indices):
        bar_offset = int(episode_data.rebalance_bar_indices[step_idx]) - start_bar
        rebalance_schedule[bar_offset] = (
            int(step_idx),
            float(long_exposures[local_idx]),
            float(short_exposures[local_idx]),
        )

    weights = np.zeros(num_stocks, dtype=np.float64)
    net_returns = np.zeros(num_eval_bars, dtype=np.float64)
    turnovers = np.zeros(num_eval_bars, dtype=np.float64)
    allocation_rows: List[Dict[str, float]] = []

    current_long_target = 0.0
    current_short_target = 0.0

    for offset in range(num_eval_bars):
        abs_bar = start_bar + offset
        if offset in rebalance_schedule:
            step_idx, long_exp, short_exp = rebalance_schedule[offset]
            target_weights = (
                long_exp * episode_data.unit_long_weights[step_idx].astype(np.float64)
                + short_exp * episode_data.unit_short_weights[step_idx].astype(np.float64)
            )
            turnovers[offset] = float(np.abs(target_weights - weights).sum())
            weights = target_weights
            current_long_target = long_exp
            current_short_target = short_exp

        bar_stock_ret = episode_data.return_next_matrix[abs_bar]
        gross_ret = float((weights * bar_stock_ret).sum())
        net_returns[offset] = gross_ret - turnovers[offset] * cost_rate

        cash = 1.0 - float(weights.sum())
        new_values = weights * (1.0 + bar_stock_ret)
        total_value = float(new_values.sum()) + cash
        if total_value > 1e-8:
            weights = new_values / total_value

        allocation_rows.append(
            {
                "long_exposure": current_long_target,
                "short_exposure": current_short_target,
                "cash_exposure": max(0.0, 1.0 - current_long_target - current_short_target),
                "net_exposure": current_long_target - current_short_target,
            }
        )

    eval_index = episode_data.bar_dates[start_bar:end_bar]
    net_series = pd.Series(net_returns, index=eval_index)
    turn_series = pd.Series(turnovers, index=eval_index)
    alloc_df = pd.DataFrame(allocation_rows, index=eval_index)
    return net_series, turn_series, alloc_df


def run_walkforward_rl_allocation(
    episode_data: RebalanceEpisodeData,
    config: RLAllocatorConfig,
    out_dir: str,
) -> Dict[str, object]:
    """Run expanding-window yearly walk-forward PPO allocation and exact stock-level comparison."""
    from src.rl_portfolio.backtest import report

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device(config.device if (config.device == "cuda" and torch.cuda.is_available()) else "cpu")

    step_years = episode_data.rebalance_dates.year.to_numpy()
    unique_years = sorted(set(int(y) for y in step_years))
    if len(unique_years) <= config.min_train_years:
        raise RuntimeError(
            f"Need more than {config.min_train_years} years of OOS scores, found {unique_years}"
        )

    test_years = unique_years[config.min_train_years :]
    print(
        f"[rl-allocator] timeframe={config.timeframe} | total_rebalance_steps={len(step_years)} | "
        f"state_dim={episode_data.static_states.shape[1] + PortfolioAllocationEnv.DYNAMIC_STATE_DIM} | "
        f"max_short={config.max_short_ratio:.0%} | walk-forward test years={test_years[0]}..{test_years[-1]} "
        f"({len(test_years)} folds) | device={device}",
        flush=True,
    )

    all_eval_steps: List[np.ndarray] = []
    all_rl_long: List[np.ndarray] = []
    all_rl_short: List[np.ndarray] = []
    fold_summaries: List[Dict[str, float]] = []

    for test_year in test_years:
        train_steps = np.where(step_years < test_year)[0]
        eval_steps = np.where(step_years == test_year)[0]
        if len(train_steps) < 20 or len(eval_steps) == 0:
            continue

        fold_policies: List[ActorCriticPolicy] = []
        for seed_offset in range(config.ensemble_seeds):
            seed = config.base_seed + test_year * 17 + seed_offset * 101
            policy = train_ppo_single_seed(
                episode_data=episode_data,
                train_step_indices=train_steps,
                config=config,
                seed=seed,
                device=device,
            )
            fold_policies.append(policy)

        fold_long, fold_short = infer_ensemble_allocations(
            policies=fold_policies,
            episode_data=episode_data,
            eval_step_indices=eval_steps,
            config=config,
            device=device,
        )
        all_eval_steps.append(eval_steps)
        all_rl_long.append(fold_long)
        all_rl_short.append(fold_short)

        fold_net, _fold_turn, _fold_alloc = evaluate_exact_stock_level(
            episode_data=episode_data,
            eval_step_indices=eval_steps,
            long_exposures=fold_long,
            short_exposures=fold_short,
            cost_bps=config.cost_bps,
        )
        fold_ret = float((1.0 + fold_net).prod() - 1.0)
        fold_summaries.append(
            {
                "year": test_year,
                "train_steps": int(len(train_steps)),
                "test_steps": int(len(eval_steps)),
                "avg_long_exposure": float(np.mean(fold_long)),
                "avg_short_exposure": float(np.mean(fold_short)),
                "avg_cash_exposure": float(np.mean(np.maximum(0.0, 1.0 - fold_long - fold_short))),
                "rl_year_return": fold_ret,
            }
        )
        print(
            f"  [RL fold {test_year}] train={len(train_steps):4d} test={len(eval_steps):3d} | "
            f"avg_long={np.mean(fold_long):.1%} avg_short={np.mean(fold_short):.1%} "
            f"avg_cash={np.mean(np.maximum(0.0, 1.0 - fold_long - fold_short)):.1%} | "
            f"OOS_ret={fold_ret:+.2%}",
            flush=True,
        )

    concat_eval_steps = np.concatenate(all_eval_steps)
    concat_rl_long = np.concatenate(all_rl_long)
    concat_rl_short = np.concatenate(all_rl_short)

    # 1. Exact stock-level evaluation for PPO dynamic allocator
    rl_net, rl_turn, rl_alloc_df = evaluate_exact_stock_level(
        episode_data=episode_data,
        eval_step_indices=concat_eval_steps,
        long_exposures=concat_rl_long,
        short_exposures=concat_rl_short,
        cost_bps=config.cost_bps,
    )

    # 2. Fair same-period baselines (exact same stock baskets & cost)
    ones = np.ones(len(concat_eval_steps), dtype=np.float64)
    zeros = np.zeros(len(concat_eval_steps), dtype=np.float64)

    long_only_net, long_only_turn, _ = evaluate_exact_stock_level(
        episode_data=episode_data,
        eval_step_indices=concat_eval_steps,
        long_exposures=ones,
        short_exposures=zeros,
        cost_bps=config.cost_bps,
    )
    fixed_ls_net, fixed_ls_turn, _ = evaluate_exact_stock_level(
        episode_data=episode_data,
        eval_step_indices=concat_eval_steps,
        long_exposures=ones * (1.0 - config.max_short_ratio),
        short_exposures=ones * config.max_short_ratio,
        cost_bps=config.cost_bps,
    )

    # Trend-gated baseline (SPY > MA200 -> 100% long, else 30% short + 0% long defensive hedge or cash)
    bars_per_day = max(1, int(round(episode_data.bars_per_year / 252.0)))
    spy_series = pd.Series(episode_data.spy_prices)
    spy_ma200 = spy_series.rolling(200 * bars_per_day, min_periods=100 * bars_per_day).mean()
    spy_bull = ((spy_series > spy_ma200) | spy_ma200.isna()).to_numpy()
    eval_bar_idx = episode_data.rebalance_bar_indices[concat_eval_steps]
    tg_long = np.where(spy_bull[eval_bar_idx], 1.0, 0.0)
    tg_short = np.zeros(len(concat_eval_steps), dtype=np.float64)
    trend_gate_net, trend_gate_turn, _ = evaluate_exact_stock_level(
        episode_data=episode_data,
        eval_step_indices=concat_eval_steps,
        long_exposures=tg_long,
        short_exposures=tg_short,
        cost_bps=config.cost_bps,
    )

    start_bar = int(episode_data.rebalance_bar_indices[concat_eval_steps[0]])
    end_bar = start_bar + len(rl_net)
    spy_bench = pd.Series(episode_data.spy_next_returns[start_bar:end_bar], index=rl_net.index)
    ew_bench = pd.Series(episode_data.equal_weight_next_returns[start_bar:end_bar], index=rl_net.index)

    benchmarks = {
        "StockFormer Long-Only (100%/0%)": long_only_net,
        f"StockFormer Fixed L/S ({1 - config.max_short_ratio:.0%}/{config.max_short_ratio:.0%})": fixed_ls_net,
        "StockFormer TrendGate (SPY>MA200)": trend_gate_net,
        "EW eligible universe": ew_bench,
        "SPY": spy_bench,
    }
    title = (
        f"StockFormer + PPO RL Allocator ({config.timeframe}, max short {config.max_short_ratio:.0%}, "
        f"OOS {test_years[0]}-{test_years[-1]}, net {config.cost_bps:.0f}bps)"
    )
    metrics_table = report(
        rl_net,
        benchmarks,
        str(out_path),
        0.0,
        None,
        title=title,
        bars_per_year=episode_data.bars_per_year,
    )
    metrics_table.loc[0, "AvgTurnover"] = float(rl_turn.mean())
    metrics_table.loc[1, "AvgTurnover"] = float(long_only_turn.mean())
    metrics_table.loc[2, "AvgTurnover"] = float(fixed_ls_turn.mean())
    metrics_table.loc[3, "AvgTurnover"] = float(trend_gate_turn.mean())
    metrics_table.to_csv(out_path / "rl_oos_metrics.csv", index=False)

    # Save yearly breakdown & allocation history
    yearly_df = pd.DataFrame(
        {
            "PPO_RL_Allocator": rl_net,
            "SF_LongOnly": long_only_net,
            "SF_Fixed_LS": fixed_ls_net,
            "SF_TrendGate": trend_gate_net,
            "SPY": spy_bench,
        }
    ).groupby(lambda dt: dt.year).apply(lambda grp: (1.0 + grp).prod() - 1.0)
    yearly_df.to_csv(out_path / "rl_oos_yearly.csv")
    pd.DataFrame(fold_summaries).to_csv(out_path / "rl_fold_summary.csv", index=False)
    rl_alloc_df.to_csv(out_path / "rl_allocation_history.csv")

    print("\nYearly OOS net return comparison:")
    print(yearly_df.apply(lambda col: col.map(lambda v: f"{v:+.1%}")).to_string(), flush=True)

    # 3. Train final production PPO ensemble on all available OOS history & output latest allocation
    all_steps = np.arange(len(step_years), dtype=np.int64)
    final_policies: List[ActorCriticPolicy] = []
    for seed_offset in range(config.ensemble_seeds):
        seed = config.base_seed + 9999 + seed_offset * 101
        final_policies.append(
            train_ppo_single_seed(
                episode_data=episode_data,
                train_step_indices=all_steps,
                config=config,
                seed=seed,
                device=device,
            )
        )

    final_long_all, final_short_all = infer_ensemble_allocations(
        policies=final_policies,
        episode_data=episode_data,
        eval_step_indices=all_steps,
        config=config,
        device=device,
    )
    latest_long = float(final_long_all[-1])
    latest_short = float(final_short_all[-1])
    latest_cash = max(0.0, 1.0 - latest_long - latest_short)
    latest_date = str(episode_data.rebalance_dates[-1])

    checkpoint_path = out_path / "rl_allocator_final.pt"
    torch.save(
        {
            "config": asdict(config),
            "state_dim": episode_data.static_states.shape[1] + PortfolioAllocationEnv.DYNAMIC_STATE_DIM,
            "policies": [p.state_dict() for p in final_policies],
            "latest_date": latest_date,
        },
        checkpoint_path,
    )

    latest_payload = {
        "as_of": latest_date,
        "timeframe": config.timeframe,
        "long_exposure": round(latest_long, 4),
        "short_exposure": round(latest_short, 4),
        "cash_exposure": round(latest_cash, 4),
        "net_exposure": round(latest_long - latest_short, 4),
        "max_short_ratio_cap": config.max_short_ratio,
        "oos_avg_long_exposure": round(float(np.mean(concat_rl_long)), 4),
        "oos_avg_short_exposure": round(float(np.mean(concat_rl_short)), 4),
        "oos_avg_cash_exposure": round(float(np.mean(np.maximum(0.0, 1.0 - concat_rl_long - concat_rl_short))), 4),
    }
    (out_path / "rl_allocation_latest.json").write_text(
        json.dumps(latest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"\n[rl-allocator] Saved final ensemble ({len(final_policies)} seeds) -> {checkpoint_path}\n"
        f"[rl-allocator] Latest dynamic allocation ({latest_date}): "
        f"long={latest_long:.1%}, short={latest_short:.1%}, cash={latest_cash:.1%} "
        f"(net={latest_long - latest_short:+.1%})",
        flush=True,
    )

    return {
        "metrics": metrics_table,
        "yearly": yearly_df,
        "latest": latest_payload,
        "out_dir": str(out_path),
    }
