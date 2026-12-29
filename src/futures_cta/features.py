"""26-year 28-contract futures CTA feature engineering (34 channels: multi-horizon price/vol + US macro)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import FuturesCTAConfig
from .intraday_rollup_features import (
    ENHANCED_MACRO_FEATURE_NAMES,
    INTRADAY_5M_FEATURE_NAMES,
    INTRADAY_15M_FEATURE_NAMES,
    build_5m_daily_rollup_tensor,
    build_15m_daily_rollup_tensor,
    build_market_implied_macro_channels,
)

CTA_FEATURE_NAMES: Tuple[str, ...] = (
    # Multi-horizon volatility-scaled momentum (8)
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_21d",
    "ret_63d",
    "ret_126d",
    "ret_252d",
    # Trend & breakout structure (6)
    "ema_spread_5_20",
    "ema_spread_20_60",
    "ema_spread_60_120",
    "donchian_pos_20",
    "donchian_pos_63",
    "tsmom_composite",
    # Bar microstructure & volume confirmation (6)
    "bar_body_ratio",
    "close_location_value",
    "atr_ratio_14",
    "volume_ratio_20",
    "volume_zscore_60",
    "signed_volume_imb_10",
    # Volatility regime & mean-reversion oscillator (5)
    "realized_vol_10",
    "realized_vol_60",
    "vol_expansion_10_60",
    "rsi_14_centered",
    "skew_proxy_20",
    # Cross-sectional relative momentum across all live futures (2)
    "xs_mom_5d_z",
    "xs_mom_21d_z",
    # Strictly causal 26-year US macro & cross-asset Risk-On/Off context (7)
    "macro_vix_log",
    "macro_vix_ma20_ratio",
    "macro_vix_chg_5d",
    "macro_buffett_log",
    "macro_risk_on_breadth",
    "macro_equity_vs_bond_21d",
    "macro_commodity_mom_21d",
)


def get_cta_feature_names(config: FuturesCTAConfig) -> Tuple[str, ...]:
    """Return ordered CTA feature names based on enabled optional multi-scale / macro switches."""
    feature_names = list(CTA_FEATURE_NAMES)
    if config.enable_enhanced_macro_features:
        feature_names.extend(ENHANCED_MACRO_FEATURE_NAMES)
    if config.enable_intraday_15m_features:
        feature_names.extend(INTRADAY_15M_FEATURE_NAMES)
    if config.enable_intraday_5m_features:
        feature_names.extend(INTRADAY_5M_FEATURE_NAMES)
    return tuple(feature_names)


def _ema_1d(values: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(values, dtype=np.float64).ewm(span=span, adjust=False).mean().to_numpy(dtype=np.float64)


def _roll_mean(values: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(values, dtype=np.float64).rolling(window=window, min_periods=1).mean().to_numpy(dtype=np.float64)


def _roll_std(values: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(values, dtype=np.float64).rolling(window=window, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float64)


def _roll_sum(values: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(values, dtype=np.float64).rolling(window=window, min_periods=1).sum().to_numpy(dtype=np.float64)


def _expanding_zscore(values: np.ndarray, min_periods: int = 120, clip: float = 5.0) -> np.ndarray:
    s = pd.Series(values, dtype=np.float64)
    mu = s.expanding(min_periods=min_periods).mean().fillna(0.0).to_numpy()
    sd = s.expanding(min_periods=min_periods).std().fillna(1.0).to_numpy()
    z = (values - mu) / np.maximum(sd, 1e-4)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip)


def _compute_daily_asset_features(
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 25 per-asset causal CTA features + clean daily returns + vol_20 + tsmom_prior + above_ma20."""
    eps = 1e-8
    valid_px = np.isfinite(close_p) & (close_p > eps)
    clean_close = np.where(valid_px, close_p, np.nan)
    close_ff = pd.Series(clean_close).ffill().bfill().to_numpy(dtype=np.float64)
    open_ff = np.where(np.isfinite(open_p) & (open_p > eps), open_p, close_ff)
    high_ff = np.where(np.isfinite(high_p) & (high_p > eps), high_p, np.maximum(open_ff, close_ff))
    low_ff = np.where(np.isfinite(low_p) & (low_p > eps), low_p, np.minimum(open_ff, close_ff))
    safe_vol = np.where(np.isfinite(volume) & (volume >= 0.0), volume, 0.0)

    prev_c = np.roll(close_ff, 1)
    prev_c[0] = close_ff[0]
    raw_ret_1d = close_ff / np.maximum(prev_c, eps) - 1.0
    clean_ret_1d = np.where(valid_px, np.clip(np.nan_to_num(raw_ret_1d, nan=0.0), -0.20, 0.20), 0.0)
    cum_logret = np.cumsum(np.log1p(clean_ret_1d))

    def _lag_ret(lag: int) -> np.ndarray:
        shifted = np.roll(cum_logret, lag)
        shifted[:lag] = 0.0
        return np.expm1(cum_logret - shifted)

    ret_1 = clean_ret_1d
    ret_3 = _lag_ret(3)
    ret_5 = _lag_ret(5)
    ret_10 = _lag_ret(10)
    ret_21 = _lag_ret(21)
    ret_63 = _lag_ret(63)
    ret_126 = _lag_ret(126)
    ret_252 = _lag_ret(252)

    vol_10 = np.maximum(_roll_std(ret_1, 10), 1e-3)
    vol_20 = np.maximum(_roll_std(ret_1, 20), 1e-3)
    vol_60 = np.maximum(_roll_std(ret_1, 60), 1e-3)
    vol_exp = np.log(vol_10 / vol_60)

    clean_index = np.exp(cum_logret)
    ema_5 = _ema_1d(clean_index, 5)
    ema_20 = _ema_1d(clean_index, 20)
    ema_60 = _ema_1d(clean_index, 60)
    ema_120 = _ema_1d(clean_index, 120)
    ema_5_20 = (ema_5 / np.maximum(ema_20, eps) - 1.0) / (vol_20 * np.sqrt(10.0))
    ema_20_60 = (ema_20 / np.maximum(ema_60, eps) - 1.0) / (vol_20 * np.sqrt(20.0))
    ema_60_120 = (ema_60 / np.maximum(ema_120, eps) - 1.0) / (vol_60 * np.sqrt(40.0))
    above_ma20 = (clean_index > ema_20).astype(np.float64)

    idx_s = pd.Series(clean_index)
    hi_20 = idx_s.rolling(20, min_periods=1).max().to_numpy()
    lo_20 = idx_s.rolling(20, min_periods=1).min().to_numpy()
    donchian_20 = 2.0 * ((clean_index - lo_20) / np.maximum(hi_20 - lo_20, eps)) - 1.0

    hi_63 = idx_s.rolling(63, min_periods=1).max().to_numpy()
    lo_63 = idx_s.rolling(63, min_periods=1).min().to_numpy()
    donchian_63 = 2.0 * ((clean_index - lo_63) / np.maximum(hi_63 - lo_63, eps)) - 1.0

    # Classic multi-horizon risk-adjusted TSMOM composite (1m / 3m / 6m / 12m + EMA trend)
    tsmom_raw = (
        0.20 * np.tanh(ret_21 / (vol_20 * np.sqrt(21.0)))
        + 0.30 * np.tanh(ret_63 / (vol_60 * np.sqrt(63.0)))
        + 0.25 * np.tanh(ret_126 / (vol_60 * np.sqrt(126.0)))
        + 0.15 * np.tanh(ret_252 / (vol_60 * np.sqrt(252.0)))
        + 0.10 * np.tanh(ema_20_60)
    )

    span = np.maximum(high_ff - low_ff, eps)
    body_ratio = np.clip((close_ff - open_ff) / span, -1.0, 1.0)
    clv = np.clip((2.0 * close_ff - high_ff - low_ff) / span, -1.0, 1.0)
    tr_pct = np.clip(span / np.maximum(close_ff, eps), 0.0, 0.25)
    atr_14 = np.maximum(_roll_mean(tr_pct, 14), 1e-4)
    atr_ratio_14 = np.log1p(tr_pct / atr_14)

    log_vol = np.log1p(safe_vol)
    vol_ratio_20 = np.log1p(safe_vol / np.maximum(_roll_mean(safe_vol, 20), 1.0))
    vol_z_60 = (log_vol - _roll_mean(log_vol, 60)) / np.maximum(_roll_std(log_vol, 60), 1e-3)
    signed_vol = np.sign(ret_1) * safe_vol
    signed_vol_imb_10 = _roll_sum(signed_vol, 10) / np.maximum(_roll_sum(safe_vol, 10), 1.0)

    gains = np.maximum(ret_1, 0.0)
    losses = np.maximum(-ret_1, 0.0)
    avg_g = _ema_1d(gains, 14)
    avg_l = _ema_1d(losses, 14)
    rsi_centered = 2.0 * (avg_g / np.maximum(avg_g + avg_l, eps)) - 1.0

    # Realized skewness proxy over 20 days (tail-risk asymmetry)
    r_z = ret_1 / vol_20
    skew_proxy_20 = np.clip(_roll_mean(r_z ** 3, 20), -4.0, 4.0)

    feats_25 = np.column_stack(
        [
            ret_1 / vol_20,
            ret_3 / (vol_20 * np.sqrt(3.0)),
            ret_5 / (vol_20 * np.sqrt(5.0)),
            ret_10 / (vol_20 * np.sqrt(10.0)),
            ret_21 / (vol_20 * np.sqrt(21.0)),
            ret_63 / (vol_60 * np.sqrt(63.0)),
            ret_126 / (vol_60 * np.sqrt(126.0)),
            ret_252 / (vol_60 * np.sqrt(252.0)),
            ema_5_20,
            ema_20_60,
            ema_60_120,
            donchian_20,
            donchian_63,
            tsmom_raw,
            body_ratio,
            clv,
            atr_ratio_14,
            vol_ratio_20,
            vol_z_60,
            signed_vol_imb_10,
            np.log(vol_10),
            np.log(vol_60),
            vol_exp,
            rsi_centered,
            skew_proxy_20,
        ]
    )
    feats_25 = np.clip(np.nan_to_num(feats_25, nan=0.0, posinf=0.0, neginf=0.0), -6.0, 6.0).astype(np.float32)
    return (
        feats_25,
        clean_ret_1d.astype(np.float32),
        vol_20.astype(np.float32),
        tsmom_raw.astype(np.float32),
        above_ma20.astype(np.float32),
    )


def _build_causal_macro_channels(
    all_dates: pd.DatetimeIndex,
    us_macro_dir: Path,
    symbols_list: list[str],
    features_25: np.ndarray,
    valid_price: np.ndarray,
    above_ma20_mat: np.ndarray,
) -> np.ndarray:
    """Build 7 strictly causal [D, 7] US macro & cross-asset regime channels (zero look-ahead)."""
    num_days = len(all_dates)
    macro_mat = np.zeros((num_days, 7), dtype=np.float64)

    # 1-3) VIX daily (strict T-1 shift to guarantee zero intraday look-ahead)
    vix_path = us_macro_dir / "vix_daily.csv"
    if vix_path.exists():
        vdf = pd.read_csv(vix_path, usecols=["date", "close"])
        vdf["date"] = pd.to_datetime(vdf["date"])
        vdf = vdf.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
        vix_s = pd.to_numeric(vdf["close"], errors="coerce").reindex(all_dates).ffill().shift(1).bfill()
        vix_vals = np.maximum(vix_s.to_numpy(dtype=np.float64), 5.0)
        vix_log = np.log(vix_vals)
        vix_ma20 = np.maximum(_roll_mean(vix_vals, 20), 5.0)
        vix_ratio = np.log(vix_vals / vix_ma20)
        vix_lag5 = np.roll(vix_log, 5)
        vix_lag5[:5] = vix_log[:5]
        macro_mat[:, 0] = _expanding_zscore(vix_log)
        macro_mat[:, 1] = _expanding_zscore(vix_ratio)
        macro_mat[:, 2] = _expanding_zscore(vix_log - vix_lag5)

    # 4) Buffett Indicator annual (strict +90 calendar day publication lag)
    buf_path = us_macro_dir / "buffett_indicator_annual.csv"
    if buf_path.exists():
        bdf = pd.read_csv(buf_path, usecols=["date", "buffett_ratio_pct"])
        bdf["date"] = pd.to_datetime(bdf["date"]) + pd.Timedelta(days=90)
        bdf = bdf.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
        buf_s = pd.to_numeric(bdf["buffett_ratio_pct"], errors="coerce").reindex(all_dates, method="ffill").bfill()
        buf_log = np.log(np.maximum(buf_s.to_numpy(dtype=np.float64), 10.0))
        macro_mat[:, 3] = _expanding_zscore(buf_log)

    # 5) Cross-asset Risk-On Breadth (% of live futures above 20d EMA)
    live_counts = np.maximum(valid_price.sum(axis=1), 1)
    breadth = (above_ma20_mat * valid_price).sum(axis=1) / live_counts
    macro_mat[:, 4] = _expanding_zscore(breadth)

    # 6) Equity vs Bond 21d relative momentum (feature index 4 = ret_21d vol-scaled)
    sym_idx = {s: i for i, s in enumerate(symbols_list)}
    eq_cols = [sym_idx[s] for s in ("ES", "NQ", "YM") if s in sym_idx]
    bd_cols = [sym_idx[s] for s in ("ZN", "ZB", "ZF") if s in sym_idx]
    if eq_cols and bd_cols:
        eq_mom = np.mean(features_25[:, eq_cols, 4], axis=1)
        bd_mom = np.mean(features_25[:, bd_cols, 4], axis=1)
        macro_mat[:, 5] = _expanding_zscore(eq_mom - bd_mom)

    # 7) Commodity inflation momentum (energy + metals + ags 21d avg)
    comm_cols = [sym_idx[s] for s in ("CL", "NG", "GC", "HG", "ZC", "ZS", "ZW") if s in sym_idx]
    if comm_cols:
        comm_mom = np.mean(features_25[:, comm_cols, 4], axis=1)
        macro_mat[:, 6] = _expanding_zscore(comm_mom)

    return np.clip(np.nan_to_num(macro_mat, nan=0.0), -5.0, 5.0).astype(np.float32)


def build_or_load_cta_daily_panel(
    config: FuturesCTAConfig,
    rebuild: bool = False,
) -> Dict[str, np.ndarray]:
    """Build or load the 26-year 28-contract daily futures CTA panel ``[D, N, F]``."""
    cache_path = Path(config.panel_cache_path())
    symbols_list = [str(s).strip().upper() for s in config.symbols]
    active_feature_names = get_cta_feature_names(config)

    if cache_path.exists() and not rebuild:
        archive = np.load(cache_path, allow_pickle=False)
        if (
            [str(s) for s in archive["symbols"]] == symbols_list
            and [str(f) for f in archive["feature_names"]] == list(active_feature_names)
        ):
            return {key: archive[key] for key in archive.files}

    t0 = time.time()
    csv_path = Path(config.daily_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Daily futures CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df = df[df["ticker"].isin(symbols_list)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"]).drop_duplicates(["date", "ticker"], keep="last")

    counts_by_date = df.groupby("date")["ticker"].nunique()
    all_dates = pd.DatetimeIndex(counts_by_date[counts_by_date >= 6].index.sort_values())
    num_days = len(all_dates)
    num_assets = len(symbols_list)

    close_np = df.pivot(index="date", columns="ticker", values="adj_close").reindex(index=all_dates, columns=symbols_list).to_numpy(dtype=np.float64)
    open_np = df.pivot(index="date", columns="ticker", values="open").reindex(index=all_dates, columns=symbols_list).to_numpy(dtype=np.float64)
    high_np = df.pivot(index="date", columns="ticker", values="high").reindex(index=all_dates, columns=symbols_list).to_numpy(dtype=np.float64)
    low_np = df.pivot(index="date", columns="ticker", values="low").reindex(index=all_dates, columns=symbols_list).to_numpy(dtype=np.float64)
    vol_np = df.pivot(index="date", columns="ticker", values="volume").reindex(index=all_dates, columns=symbols_list).to_numpy(dtype=np.float64)

    valid_price = np.isfinite(close_np) & (close_np > 1e-8)
    features = np.zeros((num_days, num_assets, len(CTA_FEATURE_NAMES)), dtype=np.float32)
    daily_ret = np.zeros((num_days, num_assets), dtype=np.float32)
    realized_vol = np.zeros((num_days, num_assets), dtype=np.float32)
    tsmom_prior = np.zeros((num_days, num_assets), dtype=np.float32)
    above_ma20_mat = np.zeros((num_days, num_assets), dtype=np.float32)

    for j in range(num_assets):
        f25, r1, v20, tsmom_j, ma20_j = _compute_daily_asset_features(
            open_np[:, j], high_np[:, j], low_np[:, j], close_np[:, j], vol_np[:, j]
        )
        features[:, j, :25] = f25
        daily_ret[:, j] = r1
        realized_vol[:, j] = v20
        tsmom_prior[:, j] = tsmom_j
        above_ma20_mat[:, j] = ma20_j

    # Cross-sectional momentum z-scores across active futures on day t (channels 25 & 26)
    for ch_src, ch_dst in ((2, 25), (4, 26)):
        raw_mat = features[:, :, ch_src].astype(np.float64)
        xs_z = np.zeros_like(raw_mat)
        for d in range(num_days):
            m = valid_price[d]
            if m.sum() >= 4:
                vals = raw_mat[d, m]
                xs_z[d, m] = (vals - np.mean(vals)) / max(float(np.std(vals)), 1e-4)
        features[:, :, ch_dst] = np.clip(xs_z, -5.0, 5.0).astype(np.float32)

    # Broadcast 7 strictly causal US macro & cross-asset channels to all contracts (channels 27..33)
    macro_7 = _build_causal_macro_channels(
        all_dates=all_dates,
        us_macro_dir=Path(config.us_macro_dir),
        symbols_list=symbols_list,
        features_25=features[:, :, :25],
        valid_price=valid_price,
        above_ma20_mat=above_ma20_mat,
    )
    features[:, :, 27:34] = macro_7[:, None, :]

    # Optional low-coupling feature blocks appended after the 34-channel baseline
    extra_feature_blocks = []
    if config.enable_enhanced_macro_features:
        implied_macro = build_market_implied_macro_channels(
            symbols_list=symbols_list,
            daily_asset_features=features[:, :, :25],
        )
        extra_feature_blocks.append(np.broadcast_to(implied_macro[:, None, :], (num_days, num_assets, implied_macro.shape[1])).copy())
    if config.enable_intraday_15m_features:
        rollup_15m = build_15m_daily_rollup_tensor(
            all_dates=all_dates,
            symbols_list=symbols_list,
            rth_15m_csv_path=Path(config.intraday_15m_csv_path),
            eth_15m_csv_path=Path(config.intraday_15m_eth_csv_path),
        )
        extra_feature_blocks.append(rollup_15m)
    if config.enable_intraday_5m_features:
        rollup_5m = build_5m_daily_rollup_tensor(
            all_dates=all_dates,
            symbols_list=symbols_list,
            rth_5m_csv_path=Path(config.intraday_5m_csv_path),
        )
        extra_feature_blocks.append(rollup_5m)

    # Expanding causal z-score normalization for per-asset channels 0..24
    for j in range(num_assets):
        for f_idx in range(25):
            features[:, j, f_idx] = _expanding_zscore(features[:, j, f_idx], min_periods=120).astype(np.float32)

    if extra_feature_blocks:
        features = np.concatenate([features] + extra_feature_blocks, axis=2).astype(np.float32)

    features[~valid_price] = 0.0

    # Clean forward compounded returns over horizon_days & aux_horizon_days
    cum_log = np.cumsum(np.log1p(daily_ret.astype(np.float64)), axis=0)

    def _fwd(step: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_r = np.zeros((num_days, num_assets), dtype=np.float32)
        y_s = np.zeros((num_days, num_assets), dtype=np.float32)
        y_v = np.zeros((num_days, num_assets), dtype=bool)
        ok = valid_price[:-step] & valid_price[step:]
        fwd_r = np.where(ok, np.expm1(cum_log[step:] - cum_log[:-step]), 0.0)
        fwd_r = np.clip(np.nan_to_num(fwd_r, nan=0.0), -0.35, 0.35)
        scale = np.maximum(realized_vol[:-step] * np.sqrt(float(step)), 2e-3)
        y_r[:-step] = fwd_r.astype(np.float32)
        y_s[:-step] = np.where(ok, np.clip(fwd_r / scale, -5.0, 5.0), 0.0).astype(np.float32)
        y_v[:-step] = ok
        return y_r, y_s, y_v

    y_raw, y_scaled, y_valid = _fwd(int(config.prediction_horizon_days))
    _, y_aux_scaled, y_aux_valid = _fwd(int(config.aux_horizon_days))
    next_ret, _, next_valid = _fwd(1)

    date_strs = np.asarray(all_dates.strftime("%Y-%m-%d"), dtype="U10")
    panel: Dict[str, np.ndarray] = {
        "dates": date_strs,
        "years": np.asarray(all_dates.year, dtype=np.int32),
        "symbols": np.asarray(symbols_list, dtype="U12"),
        "feature_names": np.asarray(active_feature_names, dtype="U40"),
        "features": features.astype(np.float16),
        "realized_vol": realized_vol.astype(np.float32),
        "tsmom_prior": tsmom_prior.astype(np.float32),
        "valid_price": valid_price,
        "y_raw": y_raw,
        "y_scaled": y_scaled,
        "y_valid": y_valid,
        "y_aux_scaled": y_aux_scaled,
        "y_aux_valid": y_aux_valid,
        "next_day_ret": next_ret,
        "next_day_valid": next_valid,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **panel)
    print(
        f"[futures-cta-v2] saved {cache_path} | D={num_days:,} days ({date_strs[0]}..{date_strs[-1]}) | "
        f"N={num_assets} | F={len(active_feature_names)} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return panel
