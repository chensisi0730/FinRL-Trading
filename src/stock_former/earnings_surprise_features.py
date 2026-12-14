"""Structured Earnings Surprise (PEAD) feature channels for StockFormer.

Transforms quarterly Earnings Surprise records (``data/earnings_surprise/earnings_surprise_history.csv``)
into 8 strictly causal, lookahead-free ``[T, N, 8]`` feature channels aligned to daily (``1d``)
or hourly (``1h``) StockFormer panels:

    0. ``earnings_sue_latest``           : Most recent causal Standardized Unexpected Earnings (SUE)
    1. ``earnings_surprise_pct_latest``  : Most recent EPS Surprise (%) compressed via asinh
    2. ``earnings_surprise_decay10``     : Short-horizon (half-life 5d) post-earnings impulse shock
    3. ``earnings_surprise_decay45``     : Medium-horizon (half-life 25d) PEAD drift signal
    4. ``earnings_beat_streak``          : Consecutive beat (>0) or miss (<0) streak (scaled [-1, 1])
    5. ``earnings_eps_yoy_growth``       : Most recent causal YoY EPS growth (compressed via asinh)
    6. ``earnings_eps_yoy_accel``        : Causal YoY EPS growth acceleration (inflection detector)
    7. ``earnings_days_since_decay``     : Exponential recency ``exp(-days_since_release / 20)``

All channels are forward-filled causally from each release's lookahead-free ``effective_date``
and cross-sectionally standardized (median/MAD z-score) or kept on bounded impulse scales.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

EARNINGS_SURPRISE_FEATURES: List[str] = [
    "earnings_sue_latest",
    "earnings_surprise_pct_latest",
    "earnings_surprise_decay10",
    "earnings_surprise_decay45",
    "earnings_beat_streak",
    "earnings_eps_yoy_growth",
    "earnings_eps_yoy_accel",
    "earnings_days_since_decay",
]

DEFAULT_EARNINGS_CSV = Path("data/earnings_surprise/earnings_surprise_history.csv")


def _normalize_ticker_symbol(ticker_symbol: str) -> str:
    return str(ticker_symbol).upper().strip().replace("-", ".").replace("/", ".")


def _causal_forward_fill_matrix(
    event_value_matrix: np.ndarray,
    has_event_matrix: np.ndarray,
    max_stale_days: int = 120,
) -> np.ndarray:
    """Carry forward the latest reported quarterly metric causally, resetting if stale > ``max_stale_days``."""
    num_days, num_stocks = event_value_matrix.shape
    filled_matrix = np.zeros((num_days, num_stocks), dtype=np.float32)
    if num_days == 0:
        return filled_matrix

    current_value = np.zeros(num_stocks, dtype=np.float32)
    days_since_update = np.full(num_stocks, max_stale_days + 1, dtype=np.int32)

    for day_index in range(num_days):
        updated_mask = has_event_matrix[day_index] & np.isfinite(event_value_matrix[day_index])
        current_value = np.where(updated_mask, event_value_matrix[day_index], current_value)
        days_since_update = np.where(updated_mask, 0, days_since_update + 1)
        fresh_mask = days_since_update <= max_stale_days
        filled_matrix[day_index] = np.where(fresh_mask, current_value, 0.0)

    return filled_matrix


def _causal_event_decay_matrix(impulse_matrix: np.ndarray, half_life_days: float) -> np.ndarray:
    """Compute causal exponentially decaying signed earnings shock along time axis 0."""
    num_days, num_stocks = impulse_matrix.shape
    decayed_matrix = np.zeros((num_days, num_stocks), dtype=np.float32)
    if num_days == 0:
        return decayed_matrix

    decay_factor = float(np.exp(-np.log(2.0) / max(half_life_days, 1e-3)))
    running_state = np.zeros(num_stocks, dtype=np.float32)
    for day_index in range(num_days):
        running_state = running_state * decay_factor + impulse_matrix[day_index]
        decayed_matrix[day_index] = running_state
    return decayed_matrix


def _causal_recency_decay_matrix(has_event_matrix: np.ndarray, scale_days: float = 20.0) -> np.ndarray:
    """Compute ``exp(-days_since_last_earnings / scale_days)`` causally (0 before first release)."""
    num_days, num_stocks = has_event_matrix.shape
    recency_matrix = np.zeros((num_days, num_stocks), dtype=np.float32)
    if num_days == 0:
        return recency_matrix

    decay_step = float(np.exp(-1.0 / max(scale_days, 1e-3)))
    running_recency = np.zeros(num_stocks, dtype=np.float32)
    for day_index in range(num_days):
        running_recency = np.where(has_event_matrix[day_index], 1.0, running_recency * decay_step)
        recency_matrix[day_index] = running_recency
    return recency_matrix


def _cross_sectional_robust_zscore(
    raw_matrix: np.ndarray,
    clip_limit: float = 5.0,
) -> np.ndarray:
    """Per-date median/MAD cross-sectional standardization, leaving quiet dates at 0."""
    num_days, _ = raw_matrix.shape
    normalized = np.zeros_like(raw_matrix, dtype=np.float32)
    for day_index in range(num_days):
        row_values = raw_matrix[day_index]
        finite_mask = np.isfinite(row_values)
        if not finite_mask.any():
            continue
        valid_values = row_values[finite_mask]
        if float(np.std(valid_values)) < 1e-8:
            continue
        row_median = float(np.median(valid_values))
        row_mad = float(np.median(np.abs(valid_values - row_median))) * 1.4826
        scale = row_mad if row_mad > 1e-6 else float(np.std(valid_values)) + 1e-8
        normalized[day_index, finite_mask] = np.clip((valid_values - row_median) / scale, -clip_limit, clip_limit)
    return normalized


def build_earnings_surprise_tensor_for_dates(
    earnings_frame: pd.DataFrame,
    trading_dates: Sequence[str],
    tickers: Sequence[str],
) -> np.ndarray:
    """Build ``[D, N, 8]`` float16 causal earnings surprise tensor aligned to daily dates."""
    date_strings = [str(item)[:10] for item in trading_dates]
    normalized_tickers = [_normalize_ticker_symbol(item) for item in tickers]
    num_days = len(date_strings)
    num_stocks = len(normalized_tickers)

    if earnings_frame.empty or num_days == 0 or num_stocks == 0:
        return np.zeros((num_days, num_stocks, len(EARNINGS_SURPRISE_FEATURES)), dtype=np.float16)

    dates_array = np.asarray(date_strings)
    ticker_to_index = {ticker_str: idx for idx, ticker_str in enumerate(normalized_tickers)}

    work_frame = earnings_frame.copy()
    work_frame["ticker"] = work_frame["ticker"].map(_normalize_ticker_symbol)
    work_frame["effective_date"] = work_frame["effective_date"].astype(str).str.slice(0, 10)
    work_frame["stock_index"] = work_frame["ticker"].map(ticker_to_index)
    work_frame = work_frame.dropna(subset=["stock_index"]).copy()
    if work_frame.empty:
        return np.zeros((num_days, num_stocks, len(EARNINGS_SURPRISE_FEATURES)), dtype=np.float16)

    # Sort chronologically so pre-start releases warm up state cleanly before day 0
    work_frame = work_frame.sort_values(["effective_date", "ticker"])
    first_panel_date = date_strings[0]
    last_panel_date = date_strings[-1]

    # Map each release effective_date to the first panel day >= effective_date (causal, no lookahead)
    # Releases slightly before first_panel_date (within 120 calendar days) seed day 0 state
    warmup_cutoff = (pd.Timestamp(first_panel_date) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    work_frame = work_frame[
        (work_frame["effective_date"] >= warmup_cutoff) & (work_frame["effective_date"] <= last_panel_date)
    ].copy()

    event_sue = np.full((num_days, num_stocks), np.nan, dtype=np.float32)
    event_surprise_pct = np.full((num_days, num_stocks), np.nan, dtype=np.float32)
    event_beat_streak = np.full((num_days, num_stocks), np.nan, dtype=np.float32)
    event_yoy_growth = np.full((num_days, num_stocks), np.nan, dtype=np.float32)
    event_yoy_accel = np.full((num_days, num_stocks), np.nan, dtype=np.float32)
    has_release_matrix = np.zeros((num_days, num_stocks), dtype=bool)
    signed_impulse_matrix = np.zeros((num_days, num_stocks), dtype=np.float32)

    if not work_frame.empty:
        eff_dates = work_frame["effective_date"].to_numpy()
        day_indices = np.searchsorted(dates_array, eff_dates, side="left")
        valid_pos = day_indices < num_days
        work_frame = work_frame.loc[valid_pos].copy()
        day_indices = day_indices[valid_pos]
        stock_indices = work_frame["stock_index"].astype(np.int64).to_numpy()

        sue_vals = pd.to_numeric(work_frame.get("sue_score"), errors="coerce").to_numpy(dtype=np.float32)
        surp_pct_vals = pd.to_numeric(work_frame.get("eps_surprise_pct"), errors="coerce").to_numpy(dtype=np.float32)
        streak_vals = pd.to_numeric(work_frame.get("beat_streak"), errors="coerce").to_numpy(dtype=np.float32)
        yoy_vals = pd.to_numeric(work_frame.get("eps_yoy_growth"), errors="coerce").to_numpy(dtype=np.float32)
        accel_vals = pd.to_numeric(work_frame.get("eps_yoy_accel"), errors="coerce").to_numpy(dtype=np.float32)

        # Compress heavy tails of percentage surprises & YoY growth via asinh
        surp_compressed = np.where(np.isfinite(surp_pct_vals), np.arcsinh(surp_pct_vals / 10.0), np.nan).astype(np.float32)
        yoy_compressed = np.where(np.isfinite(yoy_vals), np.arcsinh(yoy_vals * 2.0), np.nan).astype(np.float32)
        accel_compressed = np.where(np.isfinite(accel_vals), np.arcsinh(accel_vals * 2.0), np.nan).astype(np.float32)

        # Composite signed release impulse combining SUE and compressed surprise %
        combined_impulse = np.where(
            np.isfinite(sue_vals) & np.isfinite(surp_compressed),
            0.6 * sue_vals + 0.4 * surp_compressed,
            np.where(np.isfinite(sue_vals), sue_vals, np.nan_to_num(surp_compressed, nan=0.0)),
        ).astype(np.float32)
        combined_impulse = np.clip(combined_impulse, -5.0, 5.0)

        for idx in range(len(day_indices)):
            di = int(day_indices[idx])
            sj = int(stock_indices[idx])
            has_release_matrix[di, sj] = True
            if np.isfinite(sue_vals[idx]):
                event_sue[di, sj] = sue_vals[idx]
            if np.isfinite(surp_compressed[idx]):
                event_surprise_pct[di, sj] = surp_compressed[idx]
            if np.isfinite(streak_vals[idx]):
                event_beat_streak[di, sj] = streak_vals[idx] / 4.0  # roughly [-2, +2]
            if np.isfinite(yoy_compressed[idx]):
                event_yoy_growth[di, sj] = yoy_compressed[idx]
            if np.isfinite(accel_compressed[idx]):
                event_yoy_accel[di, sj] = accel_compressed[idx]
            signed_impulse_matrix[di, sj] = combined_impulse[idx]

    sue_latest = _causal_forward_fill_matrix(event_sue, has_release_matrix, max_stale_days=120)
    surprise_pct_latest = _causal_forward_fill_matrix(event_surprise_pct, has_release_matrix, max_stale_days=120)
    beat_streak_latest = _causal_forward_fill_matrix(event_beat_streak, has_release_matrix, max_stale_days=120)
    yoy_growth_latest = _causal_forward_fill_matrix(event_yoy_growth, has_release_matrix, max_stale_days=120)
    yoy_accel_latest = _causal_forward_fill_matrix(event_yoy_accel, has_release_matrix, max_stale_days=120)

    surprise_decay10 = np.clip(_causal_event_decay_matrix(signed_impulse_matrix, half_life_days=5.0), -5.0, 5.0)
    surprise_decay45 = np.clip(_causal_event_decay_matrix(signed_impulse_matrix, half_life_days=25.0), -5.0, 5.0)
    days_since_decay = _causal_recency_decay_matrix(has_release_matrix, scale_days=20.0)

    channel_arrays = [
        _cross_sectional_robust_zscore(sue_latest),
        _cross_sectional_robust_zscore(surprise_pct_latest),
        surprise_decay10,
        surprise_decay45,
        np.clip(beat_streak_latest, -2.5, 2.5),
        _cross_sectional_robust_zscore(yoy_growth_latest),
        _cross_sectional_robust_zscore(yoy_accel_latest),
        _cross_sectional_robust_zscore(days_since_decay),
    ]
    feature_tensor = np.stack(channel_arrays, axis=-1)
    feature_tensor = np.nan_to_num(feature_tensor, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float16)
    return feature_tensor


def save_earnings_surprise_cache(
    cache_path: Path,
    feature_tensor: np.ndarray,
    timestamps: Sequence[str],
    tickers: Sequence[str],
) -> Path:
    """Persist aligned earnings surprise feature tensor to ``.npz`` cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        feats=feature_tensor.astype(np.float16),
        dates=np.asarray(list(timestamps)),
        tickers=np.asarray(list(tickers)),
        feature_names=np.asarray(EARNINGS_SURPRISE_FEATURES),
    )
    return cache_path


def build_earnings_surprise_cache_for_panel(
    panel_dates: Sequence[str],
    panel_tickers: Sequence[str],
    cache_path: Path,
    earnings_csv_path: Path = DEFAULT_EARNINGS_CSV,
) -> Path:
    """Build and cache aligned ``[T, N, 8]`` earnings surprise features for daily or hourly panels."""
    start_time = time.time()
    if not earnings_csv_path.exists():
        print(
            f"[earnings-features] warning: {earnings_csv_path} not found; "
            "run scripts/fetch_earnings_surprise.py first",
            flush=True,
        )
        empty_tensor = np.zeros(
            (len(panel_dates), len(panel_tickers), len(EARNINGS_SURPRISE_FEATURES)),
            dtype=np.float16,
        )
        return save_earnings_surprise_cache(
            cache_path=cache_path,
            feature_tensor=empty_tensor,
            timestamps=[str(item) for item in panel_dates],
            tickers=[_normalize_ticker_symbol(t) for t in panel_tickers],
        )

    earnings_frame = pd.read_csv(earnings_csv_path)
    raw_timestamps = [str(item) for item in panel_dates]
    day_keys = [timestamp[:10] for timestamp in raw_timestamps]
    unique_days = list(dict.fromkeys(day_keys))

    daily_tensor = build_earnings_surprise_tensor_for_dates(
        earnings_frame=earnings_frame,
        trading_dates=unique_days,
        tickers=panel_tickers,
    )

    if len(unique_days) == len(raw_timestamps):
        aligned_tensor = daily_tensor
    else:
        day_to_index = {day_str: idx for idx, day_str in enumerate(unique_days)}
        row_indices = np.array([day_to_index[day_str] for day_str in day_keys], dtype=np.int64)
        aligned_tensor = daily_tensor[row_indices]

    save_earnings_surprise_cache(
        cache_path=cache_path,
        feature_tensor=aligned_tensor,
        timestamps=raw_timestamps,
        tickers=[_normalize_ticker_symbol(t) for t in panel_tickers],
    )
    print(
        f"[earnings-features] saved {cache_path}  T={aligned_tensor.shape[0]} N={aligned_tensor.shape[1]} "
        f"F={aligned_tensor.shape[2]} (source rows={len(earnings_frame)}) ({time.time() - start_time:.1f}s)",
        flush=True,
    )
    return cache_path


def attach_earnings_surprise_features(
    panel: Dict[str, np.ndarray],
    cache_path: Path,
    enabled: bool,
    auto_build_fn: Optional[Callable[[], Path]] = None,
) -> Dict[str, np.ndarray]:
    """Attach or strip the 8 structured Earnings Surprise channels in-memory."""
    existing_feature_names = [str(name) for name in panel["feature_names"]]
    earnings_name_set = set(EARNINGS_SURPRISE_FEATURES)
    base_indices = [idx for idx, name in enumerate(existing_feature_names) if name not in earnings_name_set]

    if not enabled:
        if len(base_indices) != len(existing_feature_names):
            panel["feats"] = panel["feats"][:, :, base_indices]
            panel["feature_names"] = np.asarray([existing_feature_names[idx] for idx in base_indices])
        return panel

    if all(name in existing_feature_names for name in EARNINGS_SURPRISE_FEATURES):
        return panel

    if not cache_path.exists():
        if auto_build_fn is not None:
            auto_build_fn()
        else:
            print(f"[earnings-features] warning: cache {cache_path} not found; skipping", flush=True)
            return panel

    cache_archive = np.load(cache_path, allow_pickle=False)
    cached_feats = cache_archive["feats"]
    cached_dates = [str(item) for item in cache_archive["dates"]]
    cached_tickers = [_normalize_ticker_symbol(item) for item in cache_archive["tickers"]]
    cached_names = [str(item) for item in cache_archive["feature_names"]]

    panel_dates = [str(item) for item in panel["dates"]]
    panel_tickers = [_normalize_ticker_symbol(item) for item in panel["tickers"]]

    if (
        len(cached_dates) == len(panel_dates)
        and cached_dates == panel_dates
        and cached_tickers == panel_tickers
        and cached_names == EARNINGS_SURPRISE_FEATURES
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
            (len(panel_dates), len(panel_tickers), len(EARNINGS_SURPRISE_FEATURES)),
            dtype=np.float16,
        )
        if panel_date_indices and panel_ticker_indices:
            aligned_extra[np.ix_(panel_date_indices, panel_ticker_indices)] = cached_feats[
                np.ix_(cache_date_indices, cache_ticker_indices)
            ]

    base_feats = panel["feats"][:, :, base_indices]
    base_names = [existing_feature_names[idx] for idx in base_indices]
    panel["feats"] = np.concatenate([base_feats, aligned_extra], axis=2)
    panel["feature_names"] = np.asarray(base_names + list(EARNINGS_SURPRISE_FEATURES))
    return panel


__all__ = [
    "EARNINGS_SURPRISE_FEATURES",
    "DEFAULT_EARNINGS_CSV",
    "build_earnings_surprise_tensor_for_dates",
    "save_earnings_surprise_cache",
    "build_earnings_surprise_cache_for_panel",
    "attach_earnings_surprise_features",
]
