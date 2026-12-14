"""Vectorized stock-selection strategy factors ported from ZhuLinsen/daily_stock_analysis.

Implements two complementary, lookahead-free quantitative pillars from
``https://github.com/ZhuLinsen/daily_stock_analysis`` for cross-sectional StockFormer
training (both daily ``1d`` and hourly ``1h`` panels):

1. Multi-Strategy Screening Scorer (``src/services/screening/scorer.py``, ``daily.py``,
   and ``strategies/*.yaml``):
   - ``dsa_screen_signal_score``         : MA alignment + MA20 trend + MACD + 60-bar trend + RSI
   - ``dsa_screen_momentum_score``       : Anti-chase intraday + 60-bar momentum + MACD bonus
   - ``dsa_screen_reversal_score``       : Controlled pullback reversal + RSI oversold bonus
   - ``dsa_screen_activity_score``       : Ideal volume-ratio activity score with spike penalty
   - ``dsa_screen_stability_score``      : Low-volatility, shallow-drawdown, low-ATR stability
   - ``dsa_screen_breakout_20_gap``      : Distance to prior 20-bar Donchian high (volume_breakout)
   - ``dsa_screen_pullback_ma20_gap``    : Pullback distance relative to MA20 (shrink_pullback)
   - ``dsa_screen_us_momentum_quality``  : Composite US Momentum Quality strategy score
   - ``dsa_screen_shrink_pullback``      : Continuous Shrink-Pullback strategy match score
   - ``dsa_screen_volume_breakout``      : Continuous Volume-Breakout strategy match score

2. Institutional Quantitative Factor Engine (``src/quant_factors.py``):
   - ``dsa_quant_bollinger_percent_b``   : Bollinger Bands (20, 2) %B position
   - ``dsa_quant_bollinger_bandwidth``   : Bollinger Bands (20, 2) bandwidth (squeeze detector)
   - ``dsa_quant_vcp_contraction_ratio`` : Lookahead-free VCP 10-bar vs prior 20-bar range ratio
   - ``dsa_quant_adx_signed_strength``   : Signed Wilder ADX(14) trend strength (+bull / -bear)
   - ``dsa_quant_kdj_j_value``           : KDJ(9, 3, 3) J oscillator value
   - ``dsa_quant_vwap_bias``             : 20-bar VWAP price bias
   - ``dsa_quant_money_flow_index``      : 14-bar Money Flow Index (MFI)
   - ``dsa_quant_composite_score``       : Multi-factor composite quantitative score (0..100)

All arrays are strictly causal along time axis 0 and normalized cross-sectionally
via robust median/MAD z-score before entering StockFormer.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DSA_SCREENING_FEATURES: List[str] = [
    "dsa_screen_signal_score",
    "dsa_screen_momentum_score",
    "dsa_screen_reversal_score",
    "dsa_screen_activity_score",
    "dsa_screen_stability_score",
    "dsa_screen_breakout_20_gap",
    "dsa_screen_pullback_ma20_gap",
    "dsa_screen_us_momentum_quality",
    "dsa_screen_shrink_pullback",
    "dsa_screen_volume_breakout",
    "dsa_quant_bollinger_percent_b",
    "dsa_quant_bollinger_bandwidth",
    "dsa_quant_vcp_contraction_ratio",
    "dsa_quant_adx_signed_strength",
    "dsa_quant_kdj_j_value",
    "dsa_quant_vwap_bias",
    "dsa_quant_money_flow_index",
    "dsa_quant_composite_score",
]


def _normalize_ticker_symbol(ticker_symbol: str) -> str:
    return str(ticker_symbol).upper().replace("-", ".").replace("/", ".")


def _cross_sectional_robust_zscore(
    raw_matrix: np.ndarray,
    clip_limit: float = 5.0,
) -> np.ndarray:
    """Compute per-timestamp cross-sectional robust z-score (median / MAD)."""
    valid_row_mask = np.isfinite(raw_matrix).any(axis=1)
    normalized_matrix = np.zeros_like(raw_matrix, dtype=np.float64)
    if not valid_row_mask.any():
        return normalized_matrix
    valid_subset = raw_matrix[valid_row_mask]
    row_median = np.nanmedian(valid_subset, axis=1, keepdims=True)
    row_mad = np.nanmedian(np.abs(valid_subset - row_median), axis=1, keepdims=True) * 1.4826 + 1e-8
    normalized_matrix[valid_row_mask] = np.clip(
        (valid_subset - row_median) / row_mad,
        -clip_limit,
        clip_limit,
    )
    return normalized_matrix


def _cross_sectional_percentile_score(
    raw_frame: pd.DataFrame,
    lower_is_better: bool = False,
    missing_fill_score: float = 50.0,
) -> pd.DataFrame:
    """Map cross-sectional ranks per timestamp onto [0, 100] matching DSA scorer._rank_score."""
    percentile_ranks = raw_frame.rank(
        axis=1,
        ascending=not lower_is_better,
        na_option="keep",
        pct=True,
    ) * 100.0
    return percentile_ranks.fillna(missing_fill_score).clip(0.0, 100.0)


def _compute_wilder_rsi_frame(close_price_frame: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Compute Wilder RSI(14) across all stocks simultaneously."""
    price_change = close_price_frame.diff()
    average_gain = price_change.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    average_loss = (-price_change.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    relative_strength = average_gain / (average_loss + 1e-12)
    return 100.0 - 100.0 / (1.0 + relative_strength)


def _compute_wilder_ema_matrix(value_matrix: np.ndarray, period: int = 14) -> np.ndarray:
    """Causal Wilder smoothing along time axis 0 for a 2D [T, N] float64 matrix."""
    num_timestamps, num_stocks = value_matrix.shape
    smoothed_matrix = np.zeros((num_timestamps, num_stocks), dtype=np.float64)
    if num_timestamps == 0:
        return smoothed_matrix
    decay_factor = (period - 1.0) / float(period)
    alpha_factor = 1.0 / float(period)
    clean_values = np.nan_to_num(value_matrix, nan=0.0)
    smoothed_matrix[0] = clean_values[0]
    for time_index in range(1, num_timestamps):
        smoothed_matrix[time_index] = (
            decay_factor * smoothed_matrix[time_index - 1]
            + alpha_factor * clean_values[time_index]
        )
    return smoothed_matrix


def _compute_kdj_j_matrix(
    high_price_frame: pd.DataFrame,
    low_price_frame: pd.DataFrame,
    close_price_frame: pd.DataFrame,
    lookback_period: int = 9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute KDJ(9, 3, 3) K, D, J matrices causally across all stocks."""
    rolling_low = low_price_frame.rolling(lookback_period, min_periods=1).min().to_numpy(dtype=np.float64)
    rolling_high = high_price_frame.rolling(lookback_period, min_periods=1).max().to_numpy(dtype=np.float64)
    close_matrix = close_price_frame.to_numpy(dtype=np.float64)

    price_span = rolling_high - rolling_low
    raw_stochastic_value = np.where(
        price_span > 1e-12,
        (close_matrix - rolling_low) / np.where(price_span > 1e-12, price_span, 1.0) * 100.0,
        50.0,
    )
    raw_stochastic_value = np.nan_to_num(raw_stochastic_value, nan=50.0)

    num_timestamps, num_stocks = close_matrix.shape
    kdj_k_matrix = np.empty((num_timestamps, num_stocks), dtype=np.float64)
    kdj_d_matrix = np.empty((num_timestamps, num_stocks), dtype=np.float64)
    current_k = np.full(num_stocks, 50.0, dtype=np.float64)
    current_d = np.full(num_stocks, 50.0, dtype=np.float64)

    two_thirds = 2.0 / 3.0
    one_third = 1.0 / 3.0
    for time_index in range(num_timestamps):
        current_k = two_thirds * current_k + one_third * raw_stochastic_value[time_index]
        current_d = two_thirds * current_d + one_third * current_k
        kdj_k_matrix[time_index] = current_k
        kdj_d_matrix[time_index] = current_d

    kdj_j_matrix = 3.0 * kdj_k_matrix - 2.0 * kdj_d_matrix
    return kdj_k_matrix, kdj_d_matrix, kdj_j_matrix


def compute_dsa_screening_factor_dict(
    high_price_frame: pd.DataFrame,
    low_price_frame: pd.DataFrame,
    close_price_frame: pd.DataFrame,
    trading_volume_frame: pd.DataFrame,
    bars_per_year: int = 252,
) -> Dict[str, np.ndarray]:
    """Compute all 18 DSA screening & quantitative strategy factors on [T, N] OHLCV frames.

    Args:
        high_price_frame: ``[T, N]`` high prices aligned on index & columns.
        low_price_frame: ``[T, N]`` low prices aligned on index & columns.
        close_price_frame: ``[T, N]`` adjusted close prices aligned on index & columns.
        trading_volume_frame: ``[T, N]`` traded share volume aligned on index & columns.
        bars_per_year: Annualization factor (252 for daily ``1d``, 1764 for hourly ``1h``).

    Returns:
        Dictionary mapping each name in ``DSA_SCREENING_FEATURES`` to a ``[T, N]`` float64 array.
    """
    clean_close = close_price_frame.where(close_price_frame > 0)
    clean_high = high_price_frame.where(high_price_frame > 0).fillna(clean_close)
    clean_low = low_price_frame.where(low_price_frame > 0).fillna(clean_close)
    clean_high = np.maximum(clean_high, clean_close)
    clean_low = np.minimum(clean_low, clean_close)
    clean_volume = trading_volume_frame.fillna(0.0).clip(lower=0.0)

    # ------------------------------------------------------------------
    # 1. Core Moving Averages, Returns, MACD, RSI & Shape Features
    # ------------------------------------------------------------------
    moving_average_5 = clean_close.rolling(5, min_periods=5).mean()
    moving_average_20 = clean_close.rolling(20, min_periods=15).mean()
    moving_average_60 = clean_close.rolling(60, min_periods=40).mean()

    single_bar_return_pct = (clean_close / clean_close.shift(1) - 1.0) * 100.0
    sixty_bar_return_pct = (clean_close / clean_close.shift(60) - 1.0) * 100.0
    twenty_bar_return_pct = (clean_close / clean_close.shift(20) - 1.0) * 100.0

    ema_fast_12 = clean_close.ewm(span=12, adjust=False).mean()
    ema_slow_26 = clean_close.ewm(span=26, adjust=False).mean()
    macd_dif = ema_fast_12 - ema_slow_26
    macd_dea = macd_dif.ewm(span=9, adjust=False).mean()
    macd_histogram = macd_dif - macd_dea
    macd_bullish_mask = (macd_dif > macd_dea) & (macd_histogram >= 0.0)
    macd_bearish_mask = (macd_dif < macd_dea) & (macd_histogram < 0.0)

    rsi_14 = _compute_wilder_rsi_frame(clean_close, period=14)
    rsi_oversold_mask = rsi_14 < 30.0
    rsi_overbought_mask = rsi_14 > 70.0

    ma_bullish_alignment = (moving_average_5 >= moving_average_20) & (moving_average_20 >= moving_average_60)
    price_above_ma20 = clean_close >= moving_average_20

    # Prior 20-bar Donchian high/low (strictly shifted by 1 bar to prevent lookahead)
    prior_high_20 = clean_high.shift(1).rolling(20, min_periods=15).max()
    prior_low_20 = clean_low.shift(1).rolling(20, min_periods=15).min()
    prior_low_10 = clean_low.shift(1).rolling(10, min_periods=5).min()
    breakout_20_gap = (clean_close / (prior_high_20 + 1e-8) - 1.0)
    pullback_ma20_gap = (clean_close / (moving_average_20 + 1e-8) - 1.0)

    # Prior 20-bar volume ratio (strictly shifted by 1 bar matching DSA daily._volume_ratio_20d)
    prior_volume_mean_20 = clean_volume.shift(1).rolling(20, min_periods=5).mean()
    volume_ratio_20 = (clean_volume / (prior_volume_mean_20 + 1e-6)).clip(0.0, 20.0)

    # 20-bar volatility, max drawdown, and ATR(14) / ATR(20)
    simple_return = clean_close.pct_change(fill_method=None)
    annualized_volatility_20_pct = (
        simple_return.rolling(20, min_periods=10).std() * np.sqrt(float(bars_per_year)) * 100.0
    )
    rolling_peak_20 = clean_close.rolling(20, min_periods=10).max()
    drawdown_from_peak_20_pct = (clean_close / (rolling_peak_20 + 1e-8) - 1.0) * 100.0
    max_drawdown_20_pct = drawdown_from_peak_20_pct.rolling(20, min_periods=10).min()

    rolling_peak_60 = clean_close.rolling(60, min_periods=20).max()
    drawdown_from_peak_60_pct = (clean_close / (rolling_peak_60 + 1e-8) - 1.0) * 100.0
    max_drawdown_60_pct = drawdown_from_peak_60_pct.rolling(60, min_periods=20).min()

    previous_close = clean_close.shift(1).fillna(clean_close)
    true_range = np.maximum(
        clean_high - clean_low,
        np.maximum((clean_high - previous_close).abs(), (clean_low - previous_close).abs()),
    )
    atr_14 = true_range.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    atr_20_pct = (true_range.rolling(20, min_periods=10).mean() / (clean_close + 1e-8)) * 100.0

    # 20-bar trading range compression (for volume_breakout)
    range_20_pct = (
        (clean_high.rolling(20, min_periods=10).max() / (clean_low.rolling(20, min_periods=10).min() + 1e-8) - 1.0)
        * 100.0
    )

    # ------------------------------------------------------------------
    # 2. DSA Screening Scorer Factors (0..100)
    # ------------------------------------------------------------------
    signal_score = pd.DataFrame(50.0, index=clean_close.index, columns=clean_close.columns)
    signal_score = signal_score + ma_bullish_alignment.astype(np.float64) * 14.0
    signal_score = signal_score + price_above_ma20.astype(np.float64) * 10.0
    signal_score = signal_score + macd_bullish_mask.astype(np.float64) * 12.0
    signal_score = signal_score - macd_bearish_mask.astype(np.float64) * 12.0

    healthy_60d_bonus = (
        sixty_bar_return_pct.clip(lower=0.0, upper=35.0).fillna(0.0) * 0.35
    ).clip(upper=12.0) * ((sixty_bar_return_pct >= 0.0) & (sixty_bar_return_pct <= 35.0)).astype(np.float64)
    overheat_60d_penalty = ((sixty_bar_return_pct - 60.0).clip(lower=0.0).fillna(0.0) * 0.20).clip(upper=12.0)
    breakdown_60d_penalty = ((-sixty_bar_return_pct - 25.0).clip(lower=0.0).fillna(0.0) * 0.25).clip(upper=10.0)
    signal_score = signal_score + healthy_60d_bonus - overheat_60d_penalty - breakdown_60d_penalty
    signal_score = signal_score + rsi_oversold_mask.astype(np.float64) * 4.0
    signal_score = signal_score - rsi_overbought_mask.astype(np.float64) * 6.0
    signal_score = signal_score.clip(0.0, 100.0)

    # Momentum score (from scorer._compute_momentum_score)
    filled_change_1d = single_bar_return_pct.fillna(0.0)
    filled_change_60d = sixty_bar_return_pct.fillna(0.0)
    intraday_momentum_component = (
        60.0
        + filled_change_1d * 5.0
        - (filled_change_1d - 5.0).clip(lower=0.0) * 10.0
        - (-filled_change_1d - 2.0).clip(lower=0.0) * 3.0
    ).clip(5.0, 100.0)
    trend_60d_component = (
        55.0
        + filled_change_60d * 0.9
        - (filled_change_60d - 45.0).clip(lower=0.0) * 0.8
        - (-filled_change_60d - 20.0).clip(lower=0.0) * 0.7
    ).clip(5.0, 100.0)
    momentum_score = 50.0 * 0.35 + intraday_momentum_component * 0.65
    momentum_score = momentum_score * 0.60 + trend_60d_component * 0.40
    momentum_score = momentum_score * 0.70 + signal_score * 0.30
    momentum_score = (
        momentum_score
        + macd_bullish_mask.astype(np.float64) * 6.0
        - macd_bearish_mask.astype(np.float64) * 8.0
    ).clip(5.0, 100.0)

    # Reversal score (from scorer._compute_reversal_score)
    reversal_score = (
        100.0
        - (filled_change_1d - (-3.0)).abs() * 13.0
        - (-filled_change_1d - 8.0).clip(lower=0.0) * 10.0
        - (filled_change_1d - 1.0).clip(lower=0.0) * 8.0
        + rsi_oversold_mask.astype(np.float64) * 10.0
        - rsi_overbought_mask.astype(np.float64) * 14.0
        - (filled_change_60d - 35.0).clip(lower=0.0) * 0.5
        - (-filled_change_60d - 35.0).clip(lower=0.0) * 0.8
    ).clip(5.0, 100.0)

    # Activity score (from scorer._compute_activity_score using volume_ratio_20)
    filled_volume_ratio = volume_ratio_20.fillna(1.0)
    volume_ratio_component = (
        100.0
        - (filled_volume_ratio - 2.0).abs() * 15.0
        - (filled_volume_ratio - 5.0).clip(lower=0.0) * 8.0
    ).clip(5.0, 100.0)
    activity_score = (50.0 * 0.45 + volume_ratio_component * 0.55).clip(0.0, 100.0)

    # Stability score (from scorer._compute_stability_score)
    stability_score = (
        78.0
        - filled_change_1d.abs().clip(upper=10.0) * 3.0
        - (filled_change_1d - 7.0).clip(lower=0.0) * 5.0
        - (filled_volume_ratio - 5.0).clip(lower=0.0) * 4.0
        + (signal_score - 50.0) * 0.12
        - (annualized_volatility_20_pct - 45.0).clip(lower=0.0).fillna(0.0) * 0.45
        - (-12.0 - max_drawdown_20_pct).clip(lower=0.0).fillna(0.0) * 1.2
        - (atr_20_pct - 6.0).clip(lower=0.0).fillna(0.0) * 2.0
    ).clip(0.0, 100.0)

    # Liquidity score (cross-sectional log10 dollar volume percentile)
    dollar_volume = (clean_close * clean_volume).clip(lower=1.0)
    log_dollar_volume = np.log10(dollar_volume).where(clean_volume > 0.0)
    liquidity_score = _cross_sectional_percentile_score(log_dollar_volume, lower_is_better=False, missing_fill_score=20.0)

    # ------------------------------------------------------------------
    # 3. Composite Strategy Scores from YAML Strategy Definitions
    # ------------------------------------------------------------------
    # (a) us_momentum_quality.yaml (rank-blended weighted composite)
    ranked_momentum = _cross_sectional_percentile_score(momentum_score)
    ranked_activity = _cross_sectional_percentile_score(activity_score)
    ranked_stability = _cross_sectional_percentile_score(stability_score)
    ranked_reversal = _cross_sectional_percentile_score(reversal_score)
    us_momentum_quality_score = (
        0.37 * ranked_momentum
        + 0.22 * liquidity_score
        + 0.20 * ranked_activity
        + 0.17 * ranked_stability
        + 0.04 * ranked_reversal
    ).clip(0.0, 100.0)

    # (b) shrink_pullback.yaml (uptrend + gentle pullback to MA20 + shrinking volume + controlled risk)
    pullback_pct = pullback_ma20_gap * 100.0
    ideal_pullback_affinity = (1.0 - ((pullback_pct - 2.0).abs() / 8.0)).clip(0.0, 1.0)
    shrink_volume_affinity = (1.5 - filled_volume_ratio).clip(0.0, 1.0)
    shrink_pullback_score = (
        0.30 * ma_bullish_alignment.astype(np.float64) * 100.0
        + 0.20 * price_above_ma20.astype(np.float64) * 100.0
        + 0.20 * ideal_pullback_affinity * 100.0
        + 0.15 * shrink_volume_affinity * 100.0
        + 0.15 * stability_score
    ).clip(0.0, 100.0)

    # (c) volume_breakout.yaml (tight consolidation + 20-bar breakout + expanded volume + bullish/neutral MACD)
    breakout_pct = breakout_20_gap * 100.0
    breakout_strength = ((breakout_pct + 1.0) / 5.0).clip(0.0, 1.0)
    tight_base_affinity = (1.0 - ((range_20_pct.fillna(35.0) - 10.0).clip(lower=0.0) / 30.0)).clip(0.0, 1.0)
    volume_expansion_affinity = ((filled_volume_ratio - 1.0) / 2.0).clip(0.0, 1.0)
    macd_non_bearish = (~macd_bearish_mask).astype(np.float64)
    volume_breakout_score = (
        0.30 * breakout_strength * 100.0
        + 0.25 * volume_expansion_affinity * 100.0
        + 0.20 * tight_base_affinity * 100.0
        + 0.15 * macd_non_bearish * 100.0
        + 0.10 * price_above_ma20.astype(np.float64) * 100.0
    ).clip(0.0, 100.0)

    # ------------------------------------------------------------------
    # 4. Institutional Quant Factors (from src/quant_factors.py)
    # ------------------------------------------------------------------
    # Bollinger Bands (20, 2)
    bollinger_mid = moving_average_20
    bollinger_std = clean_close.rolling(20, min_periods=15).std(ddof=0).fillna(0.0)
    bollinger_upper = bollinger_mid + 2.0 * bollinger_std
    bollinger_lower = bollinger_mid - 2.0 * bollinger_std
    bollinger_span = (bollinger_upper - bollinger_lower).replace(0.0, np.nan)
    bollinger_percent_b = ((clean_close - bollinger_lower) / bollinger_span).fillna(0.5).clip(-0.5, 1.5)
    bollinger_bandwidth_pct = (bollinger_span / (bollinger_mid + 1e-8) * 100.0).fillna(0.0).clip(0.0, 100.0)

    # Lookahead-free VCP contraction ratio: prior 10-bar range / preceding 20-bar range
    recent_10_high = clean_high.shift(1).rolling(10, min_periods=5).max()
    recent_10_low = clean_low.shift(1).rolling(10, min_periods=5).min()
    recent_10_mean = clean_close.shift(1).rolling(10, min_periods=5).mean()
    recent_10_range = (recent_10_high - recent_10_low) / (recent_10_mean + 1e-8)

    prior_20_high = clean_high.shift(11).rolling(20, min_periods=10).max()
    prior_20_low = clean_low.shift(11).rolling(20, min_periods=10).min()
    prior_20_mean = clean_close.shift(11).rolling(20, min_periods=10).mean()
    prior_20_range = (prior_20_high - prior_20_low) / (prior_20_mean + 1e-8)
    vcp_contraction_ratio = (recent_10_range / (prior_20_range + 1e-6)).clip(0.0, 4.0)

    # Wilder ADX(14) signed by directional dominance (+DI vs -DI)
    high_matrix = clean_high.to_numpy(dtype=np.float64)
    low_matrix = clean_low.to_numpy(dtype=np.float64)
    true_range_matrix = true_range.to_numpy(dtype=np.float64)

    upward_move = np.zeros_like(high_matrix)
    downward_move = np.zeros_like(low_matrix)
    upward_move[1:] = high_matrix[1:] - high_matrix[:-1]
    downward_move[1:] = low_matrix[:-1] - low_matrix[1:]
    positive_dm = np.where((upward_move > downward_move) & (upward_move > 0.0), upward_move, 0.0)
    negative_dm = np.where((downward_move > upward_move) & (downward_move > 0.0), downward_move, 0.0)

    smoothed_tr = _compute_wilder_ema_matrix(true_range_matrix, period=14)
    smoothed_plus_dm = _compute_wilder_ema_matrix(positive_dm, period=14)
    smoothed_minus_dm = _compute_wilder_ema_matrix(negative_dm, period=14)

    safe_tr = np.where(smoothed_tr > 1e-12, smoothed_tr, 1.0)
    plus_di = np.where(smoothed_tr > 1e-12, (smoothed_plus_dm / safe_tr) * 100.0, 0.0)
    minus_di = np.where(smoothed_tr > 1e-12, (smoothed_minus_dm / safe_tr) * 100.0, 0.0)
    di_sum = plus_di + minus_di
    directional_index = np.where(di_sum > 1e-12, (np.abs(plus_di - minus_di) / np.where(di_sum > 1e-12, di_sum, 1.0)) * 100.0, 0.0)
    adx_14_matrix = _compute_wilder_ema_matrix(directional_index, period=14)
    adx_direction_sign = np.where(plus_di > minus_di + 1.0, 1.0, np.where(minus_di > plus_di + 1.0, -1.0, 0.0))
    adx_signed_strength = adx_14_matrix * adx_direction_sign

    # KDJ(9, 3, 3)
    kdj_k_matrix, kdj_d_matrix, kdj_j_matrix = _compute_kdj_j_matrix(
        clean_high,
        clean_low,
        clean_close,
        lookback_period=9,
    )
    kdj_j_clipped = np.clip(kdj_j_matrix, -20.0, 120.0)

    # 20-bar VWAP bias
    typical_price = (clean_high + clean_low + clean_close) / 3.0
    rolling_tp_volume_20 = (typical_price * clean_volume).rolling(20, min_periods=5).sum()
    rolling_volume_20 = clean_volume.rolling(20, min_periods=5).sum()
    vwap_20 = rolling_tp_volume_20 / (rolling_volume_20 + 1e-6)
    vwap_bias = ((clean_close / (vwap_20 + 1e-8)) - 1.0).clip(-0.5, 0.5)

    # 14-bar Money Flow Index (MFI)
    typical_price_change = typical_price.diff()
    raw_money_flow = typical_price * clean_volume
    positive_money_flow = raw_money_flow.where(typical_price_change > 0.0, 0.0).rolling(14, min_periods=5).sum()
    negative_money_flow = raw_money_flow.where(typical_price_change < 0.0, 0.0).rolling(14, min_periods=5).sum()
    money_flow_index = (
        100.0 - 100.0 / (1.0 + positive_money_flow / (negative_money_flow + 1e-6))
    ).fillna(50.0).clip(0.0, 100.0)

    # Vectorized Quant Composite Score (mirroring quant_factors.py section 8)
    close_np = clean_close.to_numpy(dtype=np.float64)
    prior_high_20_np = prior_high_20.to_numpy(dtype=np.float64)
    prior_low_20_np = prior_low_20.to_numpy(dtype=np.float64)
    prior_low_10_np = prior_low_10.to_numpy(dtype=np.float64)
    vwap_bias_pct_np = vwap_bias.to_numpy(dtype=np.float64) * 100.0
    mfi_np = money_flow_index.to_numpy(dtype=np.float64)
    roc_20_np = twenty_bar_return_pct.fillna(0.0).to_numpy(dtype=np.float64)
    mdd_60_np = max_drawdown_60_pct.fillna(0.0).to_numpy(dtype=np.float64)
    bw_np = bollinger_bandwidth_pct.to_numpy(dtype=np.float64)

    quant_composite = np.full_like(close_np, 50.0, dtype=np.float64)
    quant_composite += np.where(adx_14_matrix >= 18.0, 10.0 * adx_direction_sign, 0.0)
    quant_composite += np.where(close_np > prior_high_20_np, 12.0, 0.0)
    quant_composite -= np.where(close_np < prior_low_20_np, 12.0, 0.0)
    quant_composite -= np.where((close_np >= prior_low_20_np) & (close_np < prior_low_10_np), 6.0, 0.0)

    prev_k = np.vstack([kdj_k_matrix[:1], kdj_k_matrix[:-1]])
    prev_d = np.vstack([kdj_d_matrix[:1], kdj_d_matrix[:-1]])
    kdj_golden = (prev_k <= prev_d) & (kdj_k_matrix > kdj_d_matrix)
    kdj_death = (prev_k >= prev_d) & (kdj_k_matrix < kdj_d_matrix)
    quant_composite += np.where(kdj_golden & (kdj_d_matrix < 35.0), 10.0, np.where(kdj_golden, 5.0, 0.0))
    quant_composite -= np.where(kdj_death & (kdj_d_matrix > 70.0), 10.0, np.where(kdj_death, 5.0, 0.0))

    quant_composite += np.where((vwap_bias_pct_np >= 0.0) & (vwap_bias_pct_np <= 5.0), 4.0, 0.0)
    quant_composite -= np.where(vwap_bias_pct_np < -2.0, 4.0, 0.0)
    quant_composite += np.where(mfi_np > 55.0, 4.0, np.where(mfi_np < 45.0, -4.0, 0.0))
    quant_composite += np.where(roc_20_np > 5.0, 6.0, np.where(roc_20_np < -8.0, -6.0, 0.0))
    quant_composite -= np.where(mdd_60_np < -20.0, 5.0, 0.0)
    quant_composite += np.where(bw_np < 12.0, 3.0, 0.0)
    quant_composite = np.clip(quant_composite, 0.0, 100.0)

    return {
        "dsa_screen_signal_score": signal_score.to_numpy(dtype=np.float64),
        "dsa_screen_momentum_score": momentum_score.to_numpy(dtype=np.float64),
        "dsa_screen_reversal_score": reversal_score.to_numpy(dtype=np.float64),
        "dsa_screen_activity_score": activity_score.to_numpy(dtype=np.float64),
        "dsa_screen_stability_score": stability_score.to_numpy(dtype=np.float64),
        "dsa_screen_breakout_20_gap": breakout_20_gap.to_numpy(dtype=np.float64),
        "dsa_screen_pullback_ma20_gap": pullback_ma20_gap.to_numpy(dtype=np.float64),
        "dsa_screen_us_momentum_quality": us_momentum_quality_score.to_numpy(dtype=np.float64),
        "dsa_screen_shrink_pullback": shrink_pullback_score.to_numpy(dtype=np.float64),
        "dsa_screen_volume_breakout": volume_breakout_score.to_numpy(dtype=np.float64),
        "dsa_quant_bollinger_percent_b": bollinger_percent_b.to_numpy(dtype=np.float64),
        "dsa_quant_bollinger_bandwidth": bollinger_bandwidth_pct.to_numpy(dtype=np.float64),
        "dsa_quant_vcp_contraction_ratio": vcp_contraction_ratio.to_numpy(dtype=np.float64),
        "dsa_quant_adx_signed_strength": adx_signed_strength,
        "dsa_quant_kdj_j_value": kdj_j_clipped,
        "dsa_quant_vwap_bias": vwap_bias.to_numpy(dtype=np.float64),
        "dsa_quant_money_flow_index": money_flow_index.to_numpy(dtype=np.float64),
        "dsa_quant_composite_score": quant_composite,
    }


def normalize_dsa_screening_tensor(
    raw_factor_dict: Dict[str, np.ndarray],
) -> np.ndarray:
    """Cross-sectionally z-score all 18 DSA screening factors into a [T, N, 18] float16 tensor."""
    first_array = next(iter(raw_factor_dict.values()))
    num_timestamps, num_stocks = first_array.shape
    feature_tensor = np.zeros((num_timestamps, num_stocks, len(DSA_SCREENING_FEATURES)), dtype=np.float16)
    for feature_index, feature_name in enumerate(DSA_SCREENING_FEATURES):
        zscored = _cross_sectional_robust_zscore(raw_factor_dict[feature_name])
        feature_tensor[:, :, feature_index] = np.nan_to_num(zscored, nan=0.0).astype(np.float16)
    return feature_tensor


def save_dsa_screening_cache(
    cache_path: Path,
    feature_tensor: np.ndarray,
    timestamps: Sequence[str],
    tickers: Sequence[str],
) -> Path:
    """Persist aligned DSA screening feature tensor to an .npz cache file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        feats=feature_tensor.astype(np.float16),
        dates=np.asarray(list(timestamps)),
        tickers=np.asarray(list(tickers)),
        feature_names=np.asarray(DSA_SCREENING_FEATURES),
    )
    return cache_path


def build_daily_dsa_screening_cache(
    raw_csv_path: str | Path,
    start_date: str,
    cache_path: Path,
) -> Path:
    """Build and cache daily [D, N, 18] DSA screening features from raw daily OHLCV CSV."""
    start_time = time.time()
    raw_frame = pd.read_csv(
        raw_csv_path,
        usecols=["date", "ticker", "high", "low", "close", "adj_close", "volume"],
        parse_dates=["date"],
    )
    raw_frame = raw_frame[raw_frame["date"] >= pd.Timestamp(start_date) - pd.Timedelta(days=400)]
    raw_frame["ticker"] = raw_frame["ticker"].map(_normalize_ticker_symbol)
    raw_frame = raw_frame.drop_duplicates(["date", "ticker"])

    pivoted_frames = {
        column_name: raw_frame.pivot(index="date", columns="ticker", values=column_name).sort_index()
        for column_name in ["high", "low", "close", "adj_close", "volume"]
    }
    adjusted_close = pivoted_frames["adj_close"]
    valid_day_mask = adjusted_close.notna().sum(axis=1) >= max(50, int(0.3 * adjusted_close.notna().sum(axis=1).max()))
    adjusted_close = adjusted_close[valid_day_mask]
    for column_name in pivoted_frames:
        pivoted_frames[column_name] = pivoted_frames[column_name].reindex(adjusted_close.index)

    # Scale raw high/low by split/dividend adjustment ratio so OHLC stays consistent with adj_close
    adjustment_ratio = (adjusted_close / pivoted_frames["close"].replace(0.0, np.nan)).fillna(1.0).clip(0.01, 100.0)
    adjusted_high = pivoted_frames["high"] * adjustment_ratio
    adjusted_low = pivoted_frames["low"] * adjustment_ratio

    raw_factor_dict = compute_dsa_screening_factor_dict(
        high_price_frame=adjusted_high,
        low_price_frame=adjusted_low,
        close_price_frame=adjusted_close,
        trading_volume_frame=pivoted_frames["volume"],
        bars_per_year=252,
    )
    feature_tensor = normalize_dsa_screening_tensor(raw_factor_dict)

    dates_index = adjusted_close.index
    start_slice_index = int(np.argmax(dates_index >= pd.Timestamp(start_date)))
    sliced_dates = [str(timestamp.date()) for timestamp in dates_index[start_slice_index:]]
    tickers_list = list(adjusted_close.columns)

    save_dsa_screening_cache(
        cache_path=cache_path,
        feature_tensor=feature_tensor[start_slice_index:],
        timestamps=sliced_dates,
        tickers=tickers_list,
    )
    print(
        f"[dsa-screening] saved {cache_path}  D={len(sliced_dates)} N={len(tickers_list)} "
        f"F={len(DSA_SCREENING_FEATURES)} ({time.time() - start_time:.1f}s)",
        flush=True,
    )
    return cache_path


def attach_dsa_screening_features(
    panel: Dict[str, np.ndarray],
    cache_path: Path,
    enabled: bool,
    auto_build_fn: Optional[callable] = None,
) -> Dict[str, np.ndarray]:
    """Attach or strip the 18 DSA screening features in-memory for instant ablation."""
    existing_feature_names = [str(name) for name in panel["feature_names"]]
    screening_name_set = set(DSA_SCREENING_FEATURES)
    base_indices = [idx for idx, name in enumerate(existing_feature_names) if name not in screening_name_set]

    if not enabled:
        if len(base_indices) != len(existing_feature_names):
            panel["feats"] = panel["feats"][:, :, base_indices]
            panel["feature_names"] = np.asarray([existing_feature_names[idx] for idx in base_indices])
        return panel

    # Already attached with all requested channels
    if all(name in existing_feature_names for name in DSA_SCREENING_FEATURES):
        return panel

    if not cache_path.exists():
        if auto_build_fn is not None:
            auto_build_fn()
        else:
            print(f"[dsa-screening] warning: cache {cache_path} not found; skipping screening features", flush=True)
            return panel

    cache_archive = np.load(cache_path, allow_pickle=False)
    cached_feats = cache_archive["feats"]
    cached_dates = [str(item) for item in cache_archive["dates"]]
    cached_tickers = [_normalize_ticker_symbol(item) for item in cache_archive["tickers"]]
    cached_names = [str(item) for item in cache_archive["feature_names"]]

    panel_dates = [str(item) for item in panel["dates"]]
    panel_tickers = [_normalize_ticker_symbol(item) for item in panel["tickers"]]

    # Fast exact-match path
    if (
        len(cached_dates) == len(panel_dates)
        and cached_dates == panel_dates
        and cached_tickers == panel_tickers
        and cached_names == DSA_SCREENING_FEATURES
    ):
        aligned_extra = cached_feats.astype(np.float16, copy=False)
    else:
        date_to_index = {date_str: idx for idx, date_str in enumerate(cached_dates)}
        ticker_to_index = {ticker_str: idx for idx, ticker_str in enumerate(cached_tickers)}
        panel_date_indices = [idx for idx, date_str in enumerate(panel_dates) if date_str in date_to_index]
        cache_date_indices = [date_to_index[panel_dates[idx]] for idx in panel_date_indices]
        panel_ticker_indices = [idx for idx, ticker_str in enumerate(panel_tickers) if ticker_str in ticker_to_index]
        cache_ticker_indices = [ticker_to_index[panel_tickers[idx]] for idx in panel_ticker_indices]

        aligned_extra = np.zeros(
            (len(panel_dates), len(panel_tickers), len(DSA_SCREENING_FEATURES)),
            dtype=np.float16,
        )
        if panel_date_indices and panel_ticker_indices:
            aligned_extra[np.ix_(panel_date_indices, panel_ticker_indices)] = cached_feats[
                np.ix_(cache_date_indices, cache_ticker_indices)
            ]

    base_feats = panel["feats"][:, :, base_indices]
    base_names = [existing_feature_names[idx] for idx in base_indices]
    panel["feats"] = np.concatenate([base_feats, aligned_extra], axis=2)
    panel["feature_names"] = np.asarray(base_names + list(DSA_SCREENING_FEATURES))
    return panel
