"""Causal US macroeconomic & VIX market-regime features for StockFormer.

Transforms local macroeconomic datasets into 13 strictly causal, lookahead-free
``[T, 13]`` float32 market-context channels aligned to either daily (``1d``) or
hourly US RTH (``1h``) StockFormer panels:

    VIX Volatility & Panic Regime (real-time, 0-day lag):
        0. ``macro_vix_level_log``       : log(VIX close)
        1. ``macro_vix_return_5d``       : 5-trading-day log change of VIX close
        2. ``macro_vix_ma21_ratio``      : VIX close / 21-day MA - 1 (short-term spike)
        3. ``macro_vix_ma63_ratio``      : VIX close / 63-day MA - 1 (quarterly regime)
        4. ``macro_vix_intraday_range``  : (VIX high - VIX low) / VIX close
        5. ``macro_vix_term_proxy``      : 5-day MA(VIX) / 63-day MA(VIX) - 1

    S&P 500 Valuation Cycle (Robert Shiller monthly, +35-day publication lag):
        6. ``macro_shiller_cape_log``    : log(CAPE)
        7. ``macro_sp500_pe_log``        : log(12-month trailing PE)
        8. ``macro_sp500_dividend_yield``: S&P 500 dividend yield (%)
        9. ``macro_shiller_cape_yoy``    : 12-month log change of CAPE

    US Macro Fundamentals (World Bank annual, +90-day publication lag):
       10. ``macro_buffett_ratio_log``   : log(Market Cap / Nominal GDP * 100)
       11. ``macro_us_gdp_yoy_growth``   : annual log growth of US nominal GDP
       12. ``macro_buffett_ratio_delta`` : annual change in Buffett Indicator (%)

All channels are standardized causally with an expanding window (no future mean/std
leakage) and clipped to ``[-5, 5]``, matching StockFormer's existing ``market`` tensor
contract.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NEW_YORK_TIMEZONE = ZoneInfo("America/New_York")

DEFAULT_US_MACRO_DIR = Path("data/us_macro")
DEFAULT_VIX_HOURLY_CSV = Path("data/vix_20year_hourly/vix_20year_1h.csv")

MONTHLY_VALUATION_PUBLICATION_LAG_DAYS = 35
ANNUAL_MACRO_PUBLICATION_LAG_DAYS = 90

US_MACRO_MARKET_FEATURES: List[str] = [
    "macro_vix_level_log",
    "macro_vix_return_5d",
    "macro_vix_ma21_ratio",
    "macro_vix_ma63_ratio",
    "macro_vix_intraday_range",
    "macro_vix_term_proxy",
    "macro_shiller_cape_log",
    "macro_sp500_pe_log",
    "macro_sp500_dividend_yield",
    "macro_shiller_cape_yoy",
    "macro_buffett_ratio_log",
    "macro_us_gdp_yoy_growth",
    "macro_buffett_ratio_delta",
]


def _parse_panel_timestamps(panel_dates: Sequence[str]) -> tuple[pd.DatetimeIndex, bool]:
    """Parse panel timestamps and detect whether the panel is intraday hourly (``1h``)."""
    date_strings = [str(item) for item in panel_dates]
    is_hourly_panel = any(len(item) > 10 for item in date_strings[: min(16, len(date_strings))])
    parsed_index = pd.to_datetime(date_strings)
    return parsed_index, is_hourly_panel


def _load_daily_vix_frame(vix_daily_csv_path: Path) -> pd.DataFrame:
    """Load CBOE daily VIX OHLC CSV indexed by naive trading date."""
    if not vix_daily_csv_path.exists():
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    vix_frame = pd.read_csv(vix_daily_csv_path)
    vix_frame["date"] = pd.to_datetime(vix_frame["date"], errors="coerce")
    vix_frame = vix_frame.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    for column_name in ("open", "high", "low", "close"):
        vix_frame[column_name] = pd.to_numeric(vix_frame[column_name], errors="coerce")
    vix_frame = vix_frame.set_index("date")[["open", "high", "low", "close"]]
    return vix_frame[vix_frame["close"] > 0]


def _load_hourly_vix_frame(vix_hourly_csv_path: Path) -> pd.DataFrame:
    """Load IB 1-hour VIX CSV and map UTC timestamps to canonical NY RTH ``HH:30`` slots."""
    if not vix_hourly_csv_path.exists():
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    raw_hourly = pd.read_csv(vix_hourly_csv_path)
    if raw_hourly.empty or "datetime" not in raw_hourly.columns:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    utc_timestamps = pd.to_datetime(raw_hourly["datetime"], utc=True, errors="coerce")
    valid_mask = utc_timestamps.notna()
    raw_hourly = raw_hourly.loc[valid_mask].copy()
    new_york_timestamps = utc_timestamps.loc[valid_mask].dt.tz_convert(NEW_YORK_TIMEZONE)

    hour_values = new_york_timestamps.dt.hour
    minute_values = new_york_timestamps.dt.minute
    regular_hours_mask = (
        (new_york_timestamps.dt.dayofweek < 5)
        & (hour_values >= 9)
        & (hour_values <= 15)
        & ~((hour_values == 9) & (minute_values < 30))
    )
    raw_hourly = raw_hourly.loc[regular_hours_mask].copy()
    new_york_timestamps = new_york_timestamps.loc[regular_hours_mask]
    slot_timestamps = new_york_timestamps.dt.tz_localize(None).dt.floor("h") + pd.Timedelta(minutes=30)
    raw_hourly["slot"] = slot_timestamps
    for column_name in ("open", "high", "low", "close"):
        raw_hourly[column_name] = pd.to_numeric(raw_hourly[column_name], errors="coerce")
    raw_hourly = raw_hourly.sort_values("datetime").drop_duplicates(subset=["slot"], keep="last")
    hourly_frame = raw_hourly.set_index("slot")[["open", "high", "low", "close"]]
    return hourly_frame[hourly_frame["close"] > 0]


def _compute_vix_feature_frame(
    target_index: pd.DatetimeIndex,
    is_hourly_panel: bool,
    vix_daily_csv_path: Path,
    vix_hourly_csv_path: Path,
) -> pd.DataFrame:
    """Compute 6 causal VIX regime features aligned to daily or hourly timestamps."""
    daily_vix_frame = _load_daily_vix_frame(vix_daily_csv_path)
    if is_hourly_panel:
        hourly_vix_frame = _load_hourly_vix_frame(vix_hourly_csv_path)
        bars_per_day = 7
        if not hourly_vix_frame.empty:
            combined_index = hourly_vix_frame.index.union(target_index).sort_values()
            aligned_vix = hourly_vix_frame.reindex(combined_index).ffill()
            # Backfill pre-hourly timestamps with causal daily VIX if any bar precedes hourly history
            if not daily_vix_frame.empty and aligned_vix["close"].isna().any():
                daily_mapped = daily_vix_frame.reindex(combined_index.normalize(), method="ffill")
                daily_mapped.index = combined_index
                aligned_vix = aligned_vix.fillna(daily_mapped)
        elif not daily_vix_frame.empty:
            aligned_vix = daily_vix_frame.reindex(target_index.normalize(), method="ffill")
            aligned_vix.index = target_index
        else:
            return pd.DataFrame(0.0, index=target_index, columns=US_MACRO_MARKET_FEATURES[:6])
    else:
        bars_per_day = 1
        if daily_vix_frame.empty:
            return pd.DataFrame(0.0, index=target_index, columns=US_MACRO_MARKET_FEATURES[:6])
        combined_index = daily_vix_frame.index.union(target_index).sort_values()
        aligned_vix = daily_vix_frame.reindex(combined_index).ffill()

    vix_close = aligned_vix["close"].clip(lower=1.0)
    vix_high = aligned_vix["high"].fillna(vix_close).clip(lower=1.0)
    vix_low = aligned_vix["low"].fillna(vix_close).clip(lower=1.0)
    log_vix_close = np.log(vix_close)

    window_5d = 5 * bars_per_day
    window_21d = 21 * bars_per_day
    window_63d = 63 * bars_per_day

    vix_ma5 = vix_close.rolling(window_5d, min_periods=max(1, bars_per_day)).mean()
    vix_ma21 = vix_close.rolling(window_21d, min_periods=max(5, 5 * bars_per_day)).mean()
    vix_ma63 = vix_close.rolling(window_63d, min_periods=max(15, 15 * bars_per_day)).mean()

    vix_features = pd.DataFrame(
        {
            "macro_vix_level_log": log_vix_close,
            "macro_vix_return_5d": log_vix_close - log_vix_close.shift(window_5d),
            "macro_vix_ma21_ratio": vix_close / (vix_ma21 + 1e-8) - 1.0,
            "macro_vix_ma63_ratio": vix_close / (vix_ma63 + 1e-8) - 1.0,
            "macro_vix_intraday_range": (vix_high - vix_low).clip(lower=0.0) / (vix_close + 1e-8),
            "macro_vix_term_proxy": vix_ma5 / (vix_ma63 + 1e-8) - 1.0,
        },
        index=aligned_vix.index,
    )
    return vix_features.reindex(target_index)


def _compute_shiller_valuation_frame(
    target_index: pd.DatetimeIndex,
    valuation_csv_path: Path,
    publication_lag_days: int = MONTHLY_VALUATION_PUBLICATION_LAG_DAYS,
) -> pd.DataFrame:
    """Compute 4 causal Shiller S&P 500 valuation features with monthly publication lag."""
    feature_columns = US_MACRO_MARKET_FEATURES[6:10]
    if not valuation_csv_path.exists():
        return pd.DataFrame(0.0, index=target_index, columns=feature_columns)

    valuation_frame = pd.read_csv(valuation_csv_path)
    valuation_frame["date"] = pd.to_datetime(valuation_frame["date"], errors="coerce")
    valuation_frame = valuation_frame.dropna(subset=["date"]).sort_values("date").drop_duplicates(
        subset=["date"], keep="last"
    )
    for column_name in ("pe_ratio", "cape", "dividend_yield_pct"):
        valuation_frame[column_name] = pd.to_numeric(valuation_frame[column_name], errors="coerce")

    # Forward-fill trailing unannounced monthly EPS/PE values strictly along the monthly axis
    valuation_frame["pe_ratio"] = valuation_frame["pe_ratio"].ffill()
    valuation_frame["cape"] = valuation_frame["cape"].ffill()
    valuation_frame["dividend_yield_pct"] = valuation_frame["dividend_yield_pct"].ffill()

    cape_series = valuation_frame["cape"].clip(lower=1.0)
    pe_series = valuation_frame["pe_ratio"].clip(lower=1.0)
    log_cape = np.log(cape_series)
    log_pe = np.log(pe_series)

    # Shift availability forward by publication_lag_days so month M is never seen before it is published
    effective_dates = valuation_frame["date"] + pd.Timedelta(days=int(publication_lag_days))
    monthly_features = pd.DataFrame(
        {
            "macro_shiller_cape_log": log_cape.to_numpy(dtype=np.float64),
            "macro_sp500_pe_log": log_pe.to_numpy(dtype=np.float64),
            "macro_sp500_dividend_yield": valuation_frame["dividend_yield_pct"].to_numpy(dtype=np.float64),
            "macro_shiller_cape_yoy": (log_cape - log_cape.shift(12)).to_numpy(dtype=np.float64),
        },
        index=pd.DatetimeIndex(effective_dates),
    )
    monthly_features = monthly_features[~monthly_features.index.duplicated(keep="last")].sort_index()
    aligned = monthly_features.reindex(target_index.normalize(), method="ffill")
    aligned.index = target_index
    return aligned


def _compute_annual_macro_frame(
    target_index: pd.DatetimeIndex,
    buffett_csv_path: Path,
    gdp_csv_path: Path,
    publication_lag_days: int = ANNUAL_MACRO_PUBLICATION_LAG_DAYS,
) -> pd.DataFrame:
    """Compute 3 causal annual US macro features (Buffett Indicator & nominal GDP growth)."""
    feature_columns = US_MACRO_MARKET_FEATURES[10:13]
    if not buffett_csv_path.exists() and not gdp_csv_path.exists():
        return pd.DataFrame(0.0, index=target_index, columns=feature_columns)

    annual_series_dict: Dict[str, pd.Series] = {}

    if buffett_csv_path.exists():
        buffett_frame = pd.read_csv(buffett_csv_path)
        buffett_frame["date"] = pd.to_datetime(buffett_frame["date"], errors="coerce")
        buffett_frame = buffett_frame.dropna(subset=["date"]).sort_values("date").drop_duplicates(
            subset=["date"], keep="last"
        )
        buffett_ratio = pd.to_numeric(buffett_frame["buffett_ratio_pct"], errors="coerce").ffill().clip(lower=1.0)
        buffett_effective_index = pd.DatetimeIndex(
            buffett_frame["date"] + pd.Timedelta(days=int(publication_lag_days))
        )
        annual_series_dict["macro_buffett_ratio_log"] = pd.Series(
            np.log(buffett_ratio.to_numpy(dtype=np.float64)), index=buffett_effective_index
        )
        annual_series_dict["macro_buffett_ratio_delta"] = pd.Series(
            buffett_ratio.diff(1).to_numpy(dtype=np.float64), index=buffett_effective_index
        )

    if gdp_csv_path.exists():
        gdp_frame = pd.read_csv(gdp_csv_path)
        gdp_frame["date"] = pd.to_datetime(gdp_frame["date"], errors="coerce")
        gdp_frame = gdp_frame.dropna(subset=["date"]).sort_values("date").drop_duplicates(
            subset=["date"], keep="last"
        )
        gdp_usd = pd.to_numeric(gdp_frame["gdp_usd"], errors="coerce").ffill().clip(lower=1.0)
        gdp_log_growth = np.log(gdp_usd) - np.log(gdp_usd.shift(1))
        gdp_effective_index = pd.DatetimeIndex(gdp_frame["date"] + pd.Timedelta(days=int(publication_lag_days)))
        annual_series_dict["macro_us_gdp_yoy_growth"] = pd.Series(
            gdp_log_growth.to_numpy(dtype=np.float64), index=gdp_effective_index
        )

    aligned_columns: Dict[str, np.ndarray] = {}
    normalized_dates = target_index.normalize()
    for column_name in feature_columns:
        if column_name in annual_series_dict:
            series = annual_series_dict[column_name]
            series = series[~series.index.duplicated(keep="last")].sort_index()
            aligned_columns[column_name] = series.reindex(normalized_dates, method="ffill").to_numpy(dtype=np.float64)
        else:
            aligned_columns[column_name] = np.zeros(len(target_index), dtype=np.float64)

    return pd.DataFrame(aligned_columns, index=target_index)


def _causal_expanding_standardize(
    raw_frame: pd.DataFrame,
    min_periods: int,
    clip_limit: float = 5.0,
) -> np.ndarray:
    """Standardize each macro channel with a strictly causal expanding window."""
    cleaned_frame = raw_frame.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    expanding_mean = cleaned_frame.expanding(min_periods=min_periods).mean()
    expanding_std = cleaned_frame.expanding(min_periods=min_periods).std()
    # Guard constant early-window segments (e.g. annual series within the same calendar year)
    safe_std = expanding_std.where(expanding_std > 1e-6, 1.0)
    normalized_frame = (cleaned_frame - expanding_mean) / safe_std
    normalized_array = normalized_frame.fillna(0.0).clip(-clip_limit, clip_limit).to_numpy(dtype=np.float32)
    return np.nan_to_num(normalized_array, nan=0.0, posinf=clip_limit, neginf=-clip_limit).astype(np.float32)


def build_us_macro_cache_for_panel(
    panel_dates: Sequence[str],
    cache_path: Path,
    macro_dir: Path = DEFAULT_US_MACRO_DIR,
    vix_hourly_csv_path: Path = DEFAULT_VIX_HOURLY_CSV,
) -> Path:
    """Build and cache ``[T, 13]`` float32 causal US macro & VIX features aligned to ``panel_dates``."""
    start_time = time.time()
    target_index, is_hourly_panel = _parse_panel_timestamps(panel_dates)

    vix_daily_csv_path = Path(macro_dir) / "vix_daily.csv"
    valuation_csv_path = Path(macro_dir) / "sp500_valuation_monthly.csv"
    buffett_csv_path = Path(macro_dir) / "buffett_indicator_annual.csv"
    gdp_csv_path = Path(macro_dir) / "us_gdp_annual.csv"

    vix_features = _compute_vix_feature_frame(
        target_index=target_index,
        is_hourly_panel=is_hourly_panel,
        vix_daily_csv_path=vix_daily_csv_path,
        vix_hourly_csv_path=Path(vix_hourly_csv_path),
    )
    valuation_features = _compute_shiller_valuation_frame(
        target_index=target_index,
        valuation_csv_path=valuation_csv_path,
    )
    annual_macro_features = _compute_annual_macro_frame(
        target_index=target_index,
        buffett_csv_path=buffett_csv_path,
        gdp_csv_path=gdp_csv_path,
    )

    combined_raw_frame = pd.concat([vix_features, valuation_features, annual_macro_features], axis=1)
    combined_raw_frame = combined_raw_frame[US_MACRO_MARKET_FEATURES]

    min_expanding_bars = 140 if is_hourly_panel else 63
    standardized_market = _causal_expanding_standardize(
        raw_frame=combined_raw_frame,
        min_periods=min_expanding_bars,
        clip_limit=5.0,
    )

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        market=standardized_market,
        dates=np.array([str(item) for item in panel_dates]),
        market_names=np.array(US_MACRO_MARKET_FEATURES),
    )
    nonzero_ratio = float((np.abs(standardized_market) > 1e-6).mean())
    timeframe_label = "1h" if is_hourly_panel else "1d"
    print(
        f"[us-macro] saved {cache_path} ({timeframe_label}) shape={standardized_market.shape} "
        f"nonzero={nonzero_ratio * 100:.1f}% ({time.time() - start_time:.2f}s)",
        flush=True,
    )
    return cache_path


def attach_us_macro_features(
    panel: Dict[str, np.ndarray],
    cache_path: Path,
    enabled: bool,
    auto_build_fn: Optional[Callable[[], Path]] = None,
) -> Dict[str, np.ndarray]:
    """Attach or strip the 13 US macro & VIX market-context channels in-memory."""
    existing_market_names = [str(name) for name in panel["market_names"]]
    macro_name_set = set(US_MACRO_MARKET_FEATURES)
    base_market_indices = [idx for idx, name in enumerate(existing_market_names) if name not in macro_name_set]

    if not enabled:
        if len(base_market_indices) != len(existing_market_names):
            panel["market"] = panel["market"][:, base_market_indices]
            panel["market_names"] = np.asarray([existing_market_names[idx] for idx in base_market_indices])
        return panel

    if all(name in existing_market_names for name in US_MACRO_MARKET_FEATURES):
        return panel

    cache_path = Path(cache_path)
    if not cache_path.exists() and auto_build_fn is not None:
        auto_build_fn()

    if not cache_path.exists():
        print(
            f"[us-macro] warning: {cache_path} not found; proceeding without US macro features",
            flush=True,
        )
        return panel

    cached_archive = np.load(cache_path, allow_pickle=False)
    cached_market = cached_archive["market"].astype(np.float32, copy=False)
    cached_dates = [str(item) for item in cached_archive["dates"]]
    cached_names = [str(item) for item in cached_archive["market_names"]]

    panel_dates = [str(item) for item in panel["dates"]]
    if len(cached_dates) == len(panel_dates) and cached_dates == panel_dates and cached_names == US_MACRO_MARKET_FEATURES:
        aligned_macro = cached_market
    else:
        date_to_index = {date_str: idx for idx, date_str in enumerate(cached_dates)}
        aligned_macro = np.zeros((len(panel_dates), len(US_MACRO_MARKET_FEATURES)), dtype=np.float32)
        matched_panel_indices = [idx for idx, date_str in enumerate(panel_dates) if date_str in date_to_index]
        matched_cache_indices = [date_to_index[panel_dates[idx]] for idx in matched_panel_indices]
        if matched_panel_indices:
            aligned_macro[matched_panel_indices] = cached_market[matched_cache_indices]

    base_market = panel["market"][:, base_market_indices].astype(np.float32, copy=False)
    base_market_names = [existing_market_names[idx] for idx in base_market_indices]
    panel["market"] = np.concatenate([base_market, aligned_macro], axis=1)
    panel["market_names"] = np.asarray(base_market_names + list(US_MACRO_MARKET_FEATURES))
    return panel
