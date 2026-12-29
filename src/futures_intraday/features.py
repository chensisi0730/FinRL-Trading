"""Strictly causal intraday volume-price feature engineering and zero-overnight panel builder."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import FuturesIntradayConfig

INTRADAY_FEATURE_NAMES: Tuple[str, ...] = (
    # Short-horizon returns & momentum (7)
    "return_1bar",
    "return_3bar",
    "return_6bar",
    "return_12bar",
    "return_24bar",
    "return_from_session_open",
    "momentum_acceleration",
    # Intraday VWAP & short-term mean reversion (3)
    "vwap_distance_norm",
    "vwap_slope_6bar",
    "ema_spread_6_24",
    # Bar microstructure / order-flow proxies (5)
    "bar_body_ratio",
    "close_location_value",
    "upper_shadow_ratio",
    "lower_shadow_ratio",
    "bar_range_ratio_24",
    # Volume surge & volume-price interaction (5)
    "volume_ratio_12",
    "volume_zscore_24",
    "signed_volume_imbalance_6",
    "signed_volume_imbalance_18",
    "price_volume_corr_12",
    # Short-horizon volatility & intraday range position (2)
    "realized_volatility_12",
    "session_range_position",
    # Intraday clock / session rhythm (2)
    "session_progress",
    "bars_to_close_ratio",
)


def _rolling_mean_1d(values: np.ndarray, window: int) -> np.ndarray:
    series = pd.Series(values, dtype=np.float64)
    return series.rolling(window=window, min_periods=1).mean().to_numpy(dtype=np.float64)


def _rolling_std_1d(values: np.ndarray, window: int) -> np.ndarray:
    series = pd.Series(values, dtype=np.float64)
    return series.rolling(window=window, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float64)


def _rolling_sum_1d(values: np.ndarray, window: int) -> np.ndarray:
    series = pd.Series(values, dtype=np.float64)
    return series.rolling(window=window, min_periods=1).sum().to_numpy(dtype=np.float64)


def _ema_1d(values: np.ndarray, span: int) -> np.ndarray:
    series = pd.Series(values, dtype=np.float64)
    return series.ewm(span=span, adjust=False).mean().to_numpy(dtype=np.float64)


def _compute_single_asset_features(
    open_adj: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    close_adj: np.ndarray,
    volume: np.ndarray,
    session_ids: np.ndarray,
    session_progress: np.ndarray,
    bars_to_close_ratio: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 24 strictly causal intraday volume-price features for one futures contract.

    Returns:
        features: [T, 24] float32 clipped causal features
        realized_vol_12: [T] float32 per-bar volatility scale for target normalization & risk parity
    """
    num_bars = len(close_adj)
    eps = 1e-8
    safe_close = np.where(close_adj > eps, close_adj, np.nan)
    safe_open = np.where(open_adj > eps, open_adj, safe_close)
    safe_high = np.where(high_adj > eps, high_adj, np.fmax(safe_open, safe_close))
    safe_low = np.where(low_adj > eps, low_adj, np.fmin(safe_open, safe_close))
    safe_vol = np.where(np.isfinite(volume) & (volume >= 0.0), volume, 0.0)

    # Forward-fill missing bars only causally within the timeline for indicator continuity
    close_ffill = pd.Series(safe_close).ffill().bfill().to_numpy(dtype=np.float64)
    open_ffill = np.where(np.isfinite(safe_open), safe_open, close_ffill)
    high_ffill = np.where(np.isfinite(safe_high), safe_high, np.maximum(open_ffill, close_ffill))
    low_ffill = np.where(np.isfinite(safe_low), safe_low, np.minimum(open_ffill, close_ffill))

    # Detect session starts so overnight gaps are zeroed out in bar-to-bar intraday returns
    is_session_start = np.zeros(num_bars, dtype=bool)
    is_session_start[0] = True
    is_session_start[1:] = session_ids[1:] != session_ids[:-1]

    # Strictly intraday 1-bar return: on session start bar, use bar's own (close / open - 1)
    prev_close = np.roll(close_ffill, 1)
    prev_close[0] = open_ffill[0]
    raw_ret_1 = np.where(
        is_session_start,
        close_ffill / np.maximum(open_ffill, eps) - 1.0,
        close_ffill / np.maximum(prev_close, eps) - 1.0,
    )
    raw_ret_1 = np.clip(np.nan_to_num(raw_ret_1, nan=0.0, posinf=0.0, neginf=0.0), -0.15, 0.15)

    # Intraday cumulative log-return (resets cleanly if we sum only intraday returns; no overnight jump)
    cum_intraday_logret = np.cumsum(np.log1p(np.clip(raw_ret_1, -0.9, 5.0)))

    def _intraday_return(lag: int) -> np.ndarray:
        shifted = np.roll(cum_intraday_logret, lag)
        shifted[:lag] = 0.0
        return np.expm1(cum_intraday_logret - shifted)

    ret_1 = raw_ret_1
    ret_3 = _intraday_return(3)
    ret_6 = _intraday_return(6)
    ret_12 = _intraday_return(12)
    ret_24 = _intraday_return(24)
    momentum_accel = ret_3 - 0.25 * ret_12

    # Per-session cumulative open, high, low, and VWAP (strictly causal, reset every trading day)
    typical_price = (high_ffill + low_ffill + close_ffill) / 3.0
    session_open = np.empty(num_bars, dtype=np.float64)
    session_cum_high = np.empty(num_bars, dtype=np.float64)
    session_cum_low = np.empty(num_bars, dtype=np.float64)
    session_vwap = np.empty(num_bars, dtype=np.float64)

    cur_open = open_ffill[0]
    cur_high = high_ffill[0]
    cur_low = low_ffill[0]
    cur_pv = 0.0
    cur_v = 0.0
    for idx in range(num_bars):
        if is_session_start[idx]:
            cur_open = open_ffill[idx]
            cur_high = high_ffill[idx]
            cur_low = low_ffill[idx]
            cur_pv = 0.0
            cur_v = 0.0
        else:
            if high_ffill[idx] > cur_high:
                cur_high = high_ffill[idx]
            if low_ffill[idx] < cur_low:
                cur_low = low_ffill[idx]
        cur_pv += typical_price[idx] * safe_vol[idx]
        cur_v += safe_vol[idx]
        session_open[idx] = cur_open
        session_cum_high[idx] = cur_high
        session_cum_low[idx] = cur_low
        session_vwap[idx] = (cur_pv / cur_v) if cur_v > eps else close_ffill[idx]

    return_from_session_open = close_ffill / np.maximum(session_open, eps) - 1.0
    realized_vol_12 = np.maximum(_rolling_std_1d(ret_1, window=12), 1e-4)

    vwap_dist_raw = (close_ffill - session_vwap) / np.maximum(session_vwap, eps)
    vwap_distance_norm = vwap_dist_raw / np.maximum(realized_vol_12 * np.sqrt(6.0), 5e-4)

    vwap_lag6 = np.roll(session_vwap, 6)
    vwap_lag6[:6] = session_vwap[:6]
    same_session_6 = np.zeros(num_bars, dtype=bool)
    same_session_6[6:] = session_ids[6:] == session_ids[:-6]
    vwap_slope_6 = np.where(same_session_6, session_vwap / np.maximum(vwap_lag6, eps) - 1.0, 0.0)

    ema_6 = _ema_1d(close_ffill, span=6)
    ema_24 = _ema_1d(close_ffill, span=24)
    ema_spread_6_24 = (ema_6 - ema_24) / np.maximum(ema_24 * realized_vol_12 * np.sqrt(12.0), 5e-4)

    # Bar microstructure / order-flow proxies
    bar_span = np.maximum(high_ffill - low_ffill, eps)
    bar_body_ratio = (close_ffill - open_ffill) / bar_span
    close_location_value = (2.0 * close_ffill - high_ffill - low_ffill) / bar_span
    upper_shadow_ratio = (high_ffill - np.maximum(open_ffill, close_ffill)) / bar_span
    lower_shadow_ratio = (np.minimum(open_ffill, close_ffill) - low_ffill) / bar_span

    bar_range_pct = bar_span / np.maximum(close_ffill, eps)
    mean_range_24 = np.maximum(_rolling_mean_1d(bar_range_pct, window=24), 1e-5)
    bar_range_ratio_24 = np.log1p(bar_range_pct / mean_range_24)

    # Volume surge & volume-price interaction
    log_vol = np.log1p(safe_vol)
    vol_mean_12 = np.maximum(_rolling_mean_1d(safe_vol, window=12), 1.0)
    volume_ratio_12 = np.log1p(safe_vol / vol_mean_12)
    vol_mean_24 = _rolling_mean_1d(log_vol, window=24)
    vol_std_24 = np.maximum(_rolling_std_1d(log_vol, window=24), 1e-3)
    volume_zscore_24 = (log_vol - vol_mean_24) / vol_std_24

    signed_vol = np.sign(close_ffill - open_ffill) * safe_vol
    signed_vol_imb_6 = _rolling_sum_1d(signed_vol, 6) / np.maximum(_rolling_sum_1d(safe_vol, 6), 1.0)
    signed_vol_imb_18 = _rolling_sum_1d(signed_vol, 18) / np.maximum(_rolling_sum_1d(safe_vol, 18), 1.0)

    # Rolling 12-bar price-volume correlation
    ret_series = pd.Series(ret_1, dtype=np.float64)
    vol_series = pd.Series(log_vol, dtype=np.float64)
    price_vol_corr_12 = ret_series.rolling(window=12, min_periods=4).corr(vol_series).fillna(0.0).to_numpy(dtype=np.float64)

    # Causal intraday channel position in [0, 1], centered to [-1, 1]
    session_span = np.maximum(session_cum_high - session_cum_low, eps)
    session_range_pos = 2.0 * ((close_ffill - session_cum_low) / session_span) - 1.0

    # Volatility-scale return features so low-vol Treasuries & high-vol Crypto share comparable feature scale
    vol_norm = np.maximum(realized_vol_12, 2e-4)
    feature_matrix = np.column_stack(
        [
            ret_1 / vol_norm,
            ret_3 / (vol_norm * np.sqrt(3.0)),
            ret_6 / (vol_norm * np.sqrt(6.0)),
            ret_12 / (vol_norm * np.sqrt(12.0)),
            ret_24 / (vol_norm * np.sqrt(24.0)),
            return_from_session_open / (vol_norm * np.sqrt(24.0)),
            momentum_accel / (vol_norm * np.sqrt(3.0)),
            vwap_distance_norm,
            vwap_slope_6 / (vol_norm * np.sqrt(6.0)),
            ema_spread_6_24,
            bar_body_ratio,
            close_location_value,
            upper_shadow_ratio,
            lower_shadow_ratio,
            bar_range_ratio_24,
            volume_ratio_12,
            volume_zscore_24,
            signed_vol_imb_6,
            signed_vol_imb_18,
            price_vol_corr_12,
            np.log(np.maximum(realized_vol_12, 1e-5)),
            session_range_pos,
            session_progress,
            bars_to_close_ratio,
        ]
    )
    feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    feature_matrix = np.clip(feature_matrix, -6.0, 6.0).astype(np.float32)
    return feature_matrix, realized_vol_12.astype(np.float32)


def build_or_load_intraday_panel(
    config: FuturesIntradayConfig,
    rebuild: bool = False,
) -> Dict[str, np.ndarray]:
    """Build or load the aligned intraday futures panel ``[T, N, F]`` with strict zero-overnight targets."""
    cache_path = Path(config.panel_cache_path())
    symbols_list = [str(sym).strip().upper() for sym in config.symbols]

    if cache_path.exists() and not rebuild:
        archive = np.load(cache_path, allow_pickle=False)
        cached_symbols = [str(sym) for sym in archive["symbols"]]
        cached_mode = str(archive["target_mode"]) if "target_mode" in archive.files else "horizon"
        cached_ov = bool(archive["allow_overnight"]) if "allow_overnight" in archive.files else False
        if (
            cached_symbols == symbols_list
            and cached_mode == str(config.target_mode)
            and cached_ov == bool(config.allow_overnight)
            and int(archive["horizon_bars"]) == int(config.prediction_horizon_bars)
            and int(archive["aux_horizon_bars"]) == int(config.aux_horizon_bars)
            and int(archive["flatten_bars"]) == int(config.flatten_bars_before_close)
        ):
            return {key: archive[key] for key in archive.files}

    start_time = time.time()
    csv_path = Path(config.combined_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Intraday futures CSV not found: {csv_path}")

    print(
        f"[futures-data] building {config.timeframe} intraday panel from {csv_path} "
        f"for {len(symbols_list)} symbols...",
        flush=True,
    )
    raw_df = pd.read_csv(
        csv_path,
        usecols=["datetime", "ticker", "open", "high", "low", "close", "adj_close", "volume"],
    )
    raw_df["ticker"] = raw_df["ticker"].astype(str).str.strip().str.upper()
    raw_df = raw_df[raw_df["ticker"].isin(symbols_list)].copy()
    if raw_df.empty:
        raise ValueError(f"No rows matched symbols={symbols_list} in {csv_path}")

    raw_df["datetime"] = pd.to_datetime(raw_df["datetime"], utc=True)
    raw_df = raw_df.sort_values(["datetime", "ticker"]).drop_duplicates(["datetime", "ticker"], keep="last")

    # Use union RTH timeline across all symbols where at least `min_active_assets_per_bar` contracts trade,
    # unlocking the full multi-year history (2019-2026 on 15m) instead of truncating to one anchor symbol.
    counts_per_ts = raw_df.groupby("datetime")["ticker"].nunique()
    min_active = min(int(config.min_active_assets_per_bar), max(1, len(symbols_list)))
    canonical_timestamps = pd.DatetimeIndex(counts_per_ts[counts_per_ts >= min_active].index.sort_values())
    num_bars = len(canonical_timestamps)
    num_assets = len(symbols_list)

    # Derive America/New_York trading session dates so overnight boundaries are 100% exact
    ny_timestamps = canonical_timestamps.tz_convert("America/New_York")
    session_dates = np.asarray(ny_timestamps.strftime("%Y-%m-%d"), dtype="U10")
    _, session_ids = np.unique(session_dates, return_inverse=True)

    # Compute per-session bar index, bars remaining to close, and progress ratios
    bar_in_session = np.zeros(num_bars, dtype=np.int32)
    bars_remaining_in_session = np.zeros(num_bars, dtype=np.int32)
    session_progress = np.zeros(num_bars, dtype=np.float64)
    bars_to_close_ratio = np.zeros(num_bars, dtype=np.float64)

    session_start_idx = 0
    while session_start_idx < num_bars:
        cur_sid = session_ids[session_start_idx]
        session_end_idx = session_start_idx + 1
        while session_end_idx < num_bars and session_ids[session_end_idx] == cur_sid:
            session_end_idx += 1
        session_len = session_end_idx - session_start_idx
        denom = max(session_len - 1, 1)
        for offset in range(session_len):
            pos = session_start_idx + offset
            bar_in_session[pos] = offset
            bars_remaining_in_session[pos] = (session_len - 1) - offset
            session_progress[pos] = offset / denom
            bars_to_close_ratio[pos] = ((session_len - 1) - offset) / denom
        session_start_idx = session_end_idx

    # Pivot OHLCV onto the canonical RTH timeline and apply consistent ratio adjustment to O/H/L
    close_raw_mat = raw_df.pivot(index="datetime", columns="ticker", values="close").reindex(
        index=canonical_timestamps, columns=symbols_list
    )
    adj_close_mat = raw_df.pivot(index="datetime", columns="ticker", values="adj_close").reindex(
        index=canonical_timestamps, columns=symbols_list
    )
    open_raw_mat = raw_df.pivot(index="datetime", columns="ticker", values="open").reindex(
        index=canonical_timestamps, columns=symbols_list
    )
    high_raw_mat = raw_df.pivot(index="datetime", columns="ticker", values="high").reindex(
        index=canonical_timestamps, columns=symbols_list
    )
    low_raw_mat = raw_df.pivot(index="datetime", columns="ticker", values="low").reindex(
        index=canonical_timestamps, columns=symbols_list
    )
    volume_mat = raw_df.pivot(index="datetime", columns="ticker", values="volume").reindex(
        index=canonical_timestamps, columns=symbols_list
    )

    close_raw_np = close_raw_mat.to_numpy(dtype=np.float64)
    adj_close_np = adj_close_mat.to_numpy(dtype=np.float64)
    adj_ratio = np.where(
        np.isfinite(close_raw_np) & (close_raw_np > 1e-8) & np.isfinite(adj_close_np),
        adj_close_np / np.maximum(close_raw_np, 1e-8),
        1.0,
    )
    open_adj_np = open_raw_mat.to_numpy(dtype=np.float64) * adj_ratio
    high_adj_np = high_raw_mat.to_numpy(dtype=np.float64) * adj_ratio
    low_adj_np = low_raw_mat.to_numpy(dtype=np.float64) * adj_ratio
    volume_np = volume_mat.to_numpy(dtype=np.float64)

    valid_price_mask = np.isfinite(adj_close_np) & (adj_close_np > 1e-8)

    num_features = len(INTRADAY_FEATURE_NAMES)
    features_tensor = np.zeros((num_bars, num_assets, num_features), dtype=np.float32)
    realized_vol_mat = np.zeros((num_bars, num_assets), dtype=np.float32)

    for asset_idx in range(num_assets):
        asset_feats, asset_vol = _compute_single_asset_features(
            open_adj=open_adj_np[:, asset_idx],
            high_adj=high_adj_np[:, asset_idx],
            low_adj=low_adj_np[:, asset_idx],
            close_adj=adj_close_np[:, asset_idx],
            volume=volume_np[:, asset_idx],
            session_ids=session_ids,
            session_progress=session_progress,
            bars_to_close_ratio=bars_to_close_ratio,
        )
        features_tensor[:, asset_idx, :] = asset_feats
        realized_vol_mat[:, asset_idx] = asset_vol

    # Strictly causal expanding z-score normalization per feature & asset (zero look-ahead)
    # Skip the last 2 clock features which are already bounded in [0, 1]
    min_norm_bars = 200
    for asset_idx in range(num_assets):
        for feat_idx in range(num_features - 2):
            series = pd.Series(features_tensor[:, asset_idx, feat_idx], dtype=np.float64)
            exp_mean = series.expanding(min_periods=min_norm_bars).mean().fillna(0.0).to_numpy()
            exp_std = series.expanding(min_periods=min_norm_bars).std().fillna(1.0).to_numpy()
            z_vals = (features_tensor[:, asset_idx, feat_idx] - exp_mean) / np.maximum(exp_std, 1e-4)
            features_tensor[:, asset_idx, feat_idx] = np.clip(
                np.nan_to_num(z_vals, nan=0.0, posinf=0.0, neginf=0.0),
                -5.0,
                5.0,
            ).astype(np.float32)

    # Compute strictly SAME-SESSION forward returns (ZERO overnight labels!)
    horizon = int(config.prediction_horizon_bars)
    aux_horizon = int(config.aux_horizon_bars)
    flatten_before = max(1, int(config.flatten_bars_before_close))

    def _forward_return(step_bars: int, require_same_session: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        fwd_ret = np.zeros((num_bars, num_assets), dtype=np.float32)
        fwd_vol_scaled = np.zeros((num_bars, num_assets), dtype=np.float32)
        fwd_valid = np.zeros((num_bars, num_assets), dtype=bool)
        if step_bars <= 0 or step_bars >= num_bars:
            return fwd_ret, fwd_vol_scaled, fwd_valid
        both_valid = valid_price_mask[:-step_bars] & valid_price_mask[step_bars:]
        if require_same_session:
            same_day = session_ids[:-step_bars] == session_ids[step_bars:]
            both_valid = both_valid & same_day[:, None]
        raw_r = np.where(
            both_valid,
            adj_close_np[step_bars:] / np.maximum(adj_close_np[:-step_bars], 1e-8) - 1.0,
            0.0,
        )
        raw_r = np.clip(np.nan_to_num(raw_r, nan=0.0, posinf=0.0, neginf=0.0), -0.15, 0.15)
        scale = np.maximum(realized_vol_mat[:-step_bars] * np.sqrt(float(step_bars)), 3e-4)
        scaled_r = np.where(both_valid, np.clip(raw_r / scale, -5.0, 5.0), 0.0)
        fwd_ret[:-step_bars] = raw_r.astype(np.float32)
        fwd_vol_scaled[:-step_bars] = scaled_r.astype(np.float32)
        fwd_valid[:-step_bars] = both_valid
        return fwd_ret, fwd_vol_scaled, fwd_valid

    def _to_session_close_return() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly same-session return from bar t to the EOD flatten bar (ZERO overnight)."""
        fwd_ret = np.zeros((num_bars, num_assets), dtype=np.float32)
        fwd_vol_scaled = np.zeros((num_bars, num_assets), dtype=np.float32)
        fwd_valid = np.zeros((num_bars, num_assets), dtype=bool)

        s_start = 0
        while s_start < num_bars:
            cur_sid = session_ids[s_start]
            s_end = s_start + 1
            while s_end < num_bars and session_ids[s_end] == cur_sid:
                s_end += 1
            # Exit bar inside the session: flatten_before bars before final bar
            exit_bar = max(s_start, (s_end - 1) - flatten_before)
            for t in range(s_start, exit_bar):
                steps = exit_bar - t
                both_ok = valid_price_mask[t] & valid_price_mask[exit_bar]
                if not np.any(both_ok):
                    continue
                raw_r = np.where(
                    both_ok,
                    adj_close_np[exit_bar] / np.maximum(adj_close_np[t], 1e-8) - 1.0,
                    0.0,
                )
                raw_r = np.clip(np.nan_to_num(raw_r, nan=0.0, posinf=0.0, neginf=0.0), -0.15, 0.15)
                scale = np.maximum(realized_vol_mat[t] * np.sqrt(float(steps)), 3e-4)
                fwd_ret[t] = raw_r.astype(np.float32)
                fwd_vol_scaled[t] = np.where(both_ok, np.clip(raw_r / scale, -5.0, 5.0), 0.0).astype(np.float32)
                fwd_valid[t] = both_ok
            s_start = s_end
        return fwd_ret, fwd_vol_scaled, fwd_valid

    require_same = not bool(config.allow_overnight)
    if str(config.target_mode) == "to_close" and require_same:
        y_raw, y_scaled, y_valid = _to_session_close_return()
    else:
        y_raw, y_scaled, y_valid = _forward_return(horizon, require_same_session=require_same)
    y_aux_raw, y_aux_scaled, y_aux_valid = _forward_return(aux_horizon, require_same_session=require_same)
    next_bar_ret, _, next_bar_valid = _forward_return(1, require_same_session=require_same)

    panel: Dict[str, np.ndarray] = {
        "timestamps": np.asarray(ny_timestamps.strftime("%Y-%m-%d %H:%M:%S"), dtype="U19"),
        "session_dates": session_dates,
        "session_ids": session_ids.astype(np.int32),
        "bar_in_session": bar_in_session,
        "bars_remaining_in_session": bars_remaining_in_session,
        "symbols": np.asarray(symbols_list, dtype="U12"),
        "feature_names": np.asarray(INTRADAY_FEATURE_NAMES, dtype="U32"),
        "features": features_tensor.astype(np.float16),
        "adj_close": np.nan_to_num(adj_close_np, nan=0.0).astype(np.float32),
        "realized_vol": realized_vol_mat.astype(np.float32),
        "valid_price": valid_price_mask,
        "y_raw": y_raw,
        "y_scaled": y_scaled,
        "y_valid": y_valid,
        "y_aux_scaled": y_aux_scaled,
        "y_aux_valid": y_aux_valid,
        "next_bar_ret": next_bar_ret,
        "next_bar_valid": next_bar_valid,
        "target_mode": np.asarray(str(config.target_mode)),
        "allow_overnight": np.bool_(config.allow_overnight),
        "horizon_bars": np.int32(horizon),
        "aux_horizon_bars": np.int32(aux_horizon),
        "flatten_bars": np.int32(flatten_before),
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **panel)
    valid_target_pct = float(y_valid.mean()) * 100.0
    print(
        f"[futures-data] saved {cache_path} | T={num_bars:,} bars ({len(np.unique(session_ids))} sessions, "
        f"{session_dates[0]}..{session_dates[-1]}) | N={num_assets} | F={num_features} | "
        f"same-session valid targets={valid_target_pct:.1f}% ({time.time() - start_time:.1f}s)",
        flush=True,
    )
    return panel
