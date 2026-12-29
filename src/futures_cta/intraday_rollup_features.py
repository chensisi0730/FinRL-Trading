"""Low-coupling multi-scale intraday rollup & market-implied macro features for daily futures CTA.

Design principles:
- Strictly causal (zero look-ahead bias): every intraday bar aggregated onto trading date D
  occurs at or before date D's US RTH close; expanding standardization uses only valid past days.
- Missing-history safe: 26-year daily history (2000-2026) is never truncated; dates without
  15m or 5m coverage are zero-filled and accompanied by explicit binary mask channels.
- Variable names use full descriptive English identifiers for readability and maintainability.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ENHANCED_MACRO_FEATURE_NAMES: Tuple[str, ...] = (
    "macro_yield_curve_slope_21d",
    "macro_copper_gold_ratio_21d",
    "macro_oil_gold_ratio_21d",
)

INTRADAY_15M_FEATURE_NAMES: Tuple[str, ...] = (
    "intraday_15m_efficiency_ratio",
    "intraday_15m_halfday_agreement",
    "intraday_15m_return_skewness",
    "intraday_15m_eth_rth_spread",
    "has_15m_intraday_features",
)

INTRADAY_5M_FEATURE_NAMES: Tuple[str, ...] = (
    "intraday_5m_realized_volatility",
    "intraday_5m_signed_semivariance",
    "intraday_5m_late_session_momentum",
    "intraday_5m_vwap_deviation",
    "has_5m_intraday_features",
)


def _causal_masked_expanding_zscore(
    values: np.ndarray,
    valid_mask: np.ndarray,
    min_valid_observations: int = 20,
    clip_value: float = 5.0,
) -> np.ndarray:
    """Standardize a 1D series causally using only past valid observations; missing entries stay 0."""
    total_length = len(values)
    standardized = np.zeros(total_length, dtype=np.float32)
    running_count = 0
    running_mean = 0.0
    running_m2 = 0.0

    for day_index in range(total_length):
        if not valid_mask[day_index] or not np.isfinite(values[day_index]):
            continue
        current_value = float(values[day_index])
        running_count += 1
        delta = current_value - running_mean
        running_mean += delta / running_count
        delta_after = current_value - running_mean
        running_m2 += delta * delta_after

        if running_count >= min_valid_observations:
            variance = running_m2 / max(running_count - 1, 1)
            std_dev = max(float(np.sqrt(max(variance, 0.0))), 1e-4)
            z_score = (current_value - running_mean) / std_dev
            standardized[day_index] = float(np.clip(z_score, -clip_value, clip_value))
        else:
            standardized[day_index] = float(np.clip(current_value, -clip_value, clip_value))

    return standardized


def build_market_implied_macro_channels(
    symbols_list: List[str],
    daily_asset_features: np.ndarray,
) -> np.ndarray:
    """Build 3 zero-lag market-implied macro channels [D, 3] from 26-year futures daily momentum.

    Uses channel index 4 (21-day volatility-scaled return) from the daily asset feature tensor:
    1. Yield curve slope proxy: long-bond (ZB) minus 2-year note (ZT) 21d vol-scaled return.
    2. Copper-to-Gold growth proxy: HG minus GC 21d vol-scaled return.
    3. Oil-to-Gold inflation proxy: CL minus GC 21d vol-scaled return.
    """
    num_days = daily_asset_features.shape[0]
    implied_macro_matrix = np.zeros((num_days, len(ENHANCED_MACRO_FEATURE_NAMES)), dtype=np.float32)
    symbol_to_index = {symbol: index for index, symbol in enumerate(symbols_list)}
    all_valid_mask = np.ones(num_days, dtype=bool)
    momentum_21d_channel = 4

    if "ZB" in symbol_to_index and "ZT" in symbol_to_index:
        slope_proxy = (
            daily_asset_features[:, symbol_to_index["ZB"], momentum_21d_channel].astype(np.float64)
            - daily_asset_features[:, symbol_to_index["ZT"], momentum_21d_channel].astype(np.float64)
        )
        implied_macro_matrix[:, 0] = _causal_masked_expanding_zscore(
            slope_proxy, all_valid_mask, min_valid_observations=120
        )

    if "HG" in symbol_to_index and "GC" in symbol_to_index:
        copper_gold_spread = (
            daily_asset_features[:, symbol_to_index["HG"], momentum_21d_channel].astype(np.float64)
            - daily_asset_features[:, symbol_to_index["GC"], momentum_21d_channel].astype(np.float64)
        )
        implied_macro_matrix[:, 1] = _causal_masked_expanding_zscore(
            copper_gold_spread, all_valid_mask, min_valid_observations=120
        )

    if "CL" in symbol_to_index and "GC" in symbol_to_index:
        oil_gold_spread = (
            daily_asset_features[:, symbol_to_index["CL"], momentum_21d_channel].astype(np.float64)
            - daily_asset_features[:, symbol_to_index["GC"], momentum_21d_channel].astype(np.float64)
        )
        implied_macro_matrix[:, 2] = _causal_masked_expanding_zscore(
            oil_gold_spread, all_valid_mask, min_valid_observations=120
        )

    return implied_macro_matrix


def _load_filtered_intraday_dataframe(
    csv_path: Path,
    symbols_set: set[str],
) -> Optional[pd.DataFrame]:
    """Load an intraday OHLCV CSV filtered to target futures symbols."""
    if not csv_path.exists():
        return None
    use_columns = ["datetime", "ticker", "open", "high", "low", "close", "volume"]
    dataframe = pd.read_csv(csv_path, usecols=use_columns)
    dataframe["ticker"] = dataframe["ticker"].astype(str).str.strip().str.upper()
    dataframe = dataframe[dataframe["ticker"].isin(symbols_set)].copy()
    if dataframe.empty:
        return None
    dataframe["datetime"] = pd.to_datetime(dataframe["datetime"], errors="coerce")
    dataframe = dataframe.dropna(subset=["datetime", "close"])
    for column_name in ("open", "high", "low", "close", "volume"):
        dataframe[column_name] = pd.to_numeric(dataframe[column_name], errors="coerce")
    dataframe = dataframe.dropna(subset=["close"])
    dataframe = dataframe[dataframe["close"] > 1e-8]
    dataframe["open"] = dataframe["open"].fillna(dataframe["close"])
    dataframe["volume"] = dataframe["volume"].fillna(0.0).clip(lower=0.0)
    dataframe = dataframe.sort_values(["ticker", "datetime"]).drop_duplicates(
        ["ticker", "datetime"], keep="last"
    )
    return dataframe


def _compute_overnight_eth_return_lookup(
    eth_15m_csv_path: Optional[Path],
    symbols_set: set[str],
) -> Dict[Tuple[str, pd.Timestamp], float]:
    """Compute strictly causal pre-RTH overnight (ETH) return mapped to each RTH trading date.

    Bars between 22:00 UTC on date D-1 and 14:15 UTC on date D belong to trading date D's
    pre-RTH overnight session and are fully known before US RTH open.
    """
    if eth_15m_csv_path is None or not eth_15m_csv_path.exists():
        return {}
    eth_dataframe = _load_filtered_intraday_dataframe(eth_15m_csv_path, symbols_set)
    if eth_dataframe is None or eth_dataframe.empty:
        return {}

    hour_series = eth_dataframe["datetime"].dt.hour
    minute_series = eth_dataframe["datetime"].dt.minute
    is_evening_session = hour_series >= 22
    is_premarket_session = (hour_series < 14) | ((hour_series == 14) & (minute_series < 30))
    overnight_mask = is_evening_session | is_premarket_session
    overnight_dataframe = eth_dataframe[overnight_mask].copy()
    if overnight_dataframe.empty:
        return {}

    # Shift evening (>=22:00 UTC) bars forward by 1 calendar day so they align to next trading date
    normalized_date = overnight_dataframe["datetime"].dt.normalize()
    overnight_dataframe["trading_date"] = normalized_date + pd.to_timedelta(
        np.where(overnight_dataframe["datetime"].dt.hour >= 22, 1, 0), unit="D"
    )

    overnight_lookup: Dict[Tuple[str, pd.Timestamp], float] = {}
    grouped = overnight_dataframe.groupby(["ticker", "trading_date"], sort=False)
    for (symbol, trading_date), group in grouped:
        if len(group) < 2:
            continue
        first_open = float(group["open"].iloc[0])
        last_close = float(group["close"].iloc[-1])
        if first_open > 1e-8 and last_close > 1e-8:
            overnight_return = float(np.clip(np.log(last_close / first_open), -0.15, 0.15))
            overnight_lookup[(str(symbol), pd.Timestamp(trading_date))] = overnight_return
    return overnight_lookup


def build_15m_daily_rollup_tensor(
    all_dates: pd.DatetimeIndex,
    symbols_list: List[str],
    rth_15m_csv_path: Path,
    eth_15m_csv_path: Optional[Path] = None,
) -> np.ndarray:
    """Aggregate 15-minute RTH (+ optional ETH) bars into daily features [D, N, 5].

    Channels:
    0. intraday_15m_efficiency_ratio : signed net move divided by total absolute bar path
    1. intraday_15m_halfday_agreement: signed product of first-half vs second-half session returns
    2. intraday_15m_return_skewness  : intraday 15m return distribution skewness
    3. intraday_15m_eth_rth_spread   : RTH return minus pre-RTH overnight ETH return
    4. has_15m_intraday_features     : binary availability mask (1.0 if present, else 0.0)
    """
    num_days = len(all_dates)
    num_assets = len(symbols_list)
    num_channels = len(INTRADAY_15M_FEATURE_NAMES)
    raw_tensor = np.zeros((num_days, num_assets, num_channels), dtype=np.float64)
    present_mask = np.zeros((num_days, num_assets), dtype=bool)

    symbols_set = set(symbols_list)
    rth_dataframe = _load_filtered_intraday_dataframe(rth_15m_csv_path, symbols_set)
    if rth_dataframe is None or rth_dataframe.empty:
        return raw_tensor.astype(np.float32)

    overnight_lookup = _compute_overnight_eth_return_lookup(eth_15m_csv_path, symbols_set)
    date_to_index = {pd.Timestamp(date_val): idx for idx, date_val in enumerate(all_dates)}
    symbol_to_index = {symbol: idx for idx, symbol in enumerate(symbols_list)}

    rth_dataframe["trading_date"] = rth_dataframe["datetime"].dt.normalize()
    grouped = rth_dataframe.groupby(["ticker", "trading_date"], sort=False)

    epsilon = 1e-8
    for (symbol, trading_date), group in grouped:
        day_index = date_to_index.get(pd.Timestamp(trading_date))
        asset_index = symbol_to_index.get(str(symbol))
        if day_index is None or asset_index is None or len(group) < 4:
            continue

        close_prices = group["close"].to_numpy(dtype=np.float64)
        open_prices = group["open"].to_numpy(dtype=np.float64)
        bar_log_returns = np.diff(np.log(np.maximum(close_prices, epsilon)))
        if len(bar_log_returns) < 3:
            continue

        session_open = max(open_prices[0], epsilon)
        session_close = max(close_prices[-1], epsilon)
        rth_session_return = float(np.clip(np.log(session_close / session_open), -0.15, 0.15))

        total_path_length = float(np.sum(np.abs(bar_log_returns)))
        efficiency_ratio = float(np.clip(rth_session_return / max(total_path_length, 1e-6), -1.0, 1.0))

        midpoint_index = len(close_prices) // 2
        midpoint_price = max(close_prices[midpoint_index], epsilon)
        first_half_return = float(np.log(midpoint_price / session_open))
        second_half_return = float(np.log(session_close / midpoint_price))
        session_vol = max(float(np.std(bar_log_returns)) * np.sqrt(len(bar_log_returns)), 1e-4)
        halfday_agreement = float(
            np.clip(
                np.sign(first_half_return * second_half_return)
                * np.sqrt(abs(first_half_return * second_half_return))
                / session_vol,
                -3.0,
                3.0,
            )
        )

        bar_std = float(np.std(bar_log_returns))
        if bar_std > 1e-7:
            centered_returns = (bar_log_returns - float(np.mean(bar_log_returns))) / bar_std
            return_skewness = float(np.clip(np.mean(centered_returns ** 3), -4.0, 4.0))
        else:
            return_skewness = 0.0

        overnight_return = overnight_lookup.get((str(symbol), pd.Timestamp(trading_date)), 0.0)
        eth_rth_spread = float(np.clip((rth_session_return - overnight_return) / session_vol, -4.0, 4.0))

        raw_tensor[day_index, asset_index, 0] = efficiency_ratio
        raw_tensor[day_index, asset_index, 1] = halfday_agreement
        raw_tensor[day_index, asset_index, 2] = return_skewness
        raw_tensor[day_index, asset_index, 3] = eth_rth_spread
        raw_tensor[day_index, asset_index, 4] = 1.0
        present_mask[day_index, asset_index] = True

    output_tensor = np.zeros((num_days, num_assets, num_channels), dtype=np.float32)
    for asset_index in range(num_assets):
        asset_mask = present_mask[:, asset_index]
        for channel_index in range(4):
            output_tensor[:, asset_index, channel_index] = _causal_masked_expanding_zscore(
                raw_tensor[:, asset_index, channel_index],
                asset_mask,
                min_valid_observations=20,
            )
        output_tensor[:, asset_index, 4] = asset_mask.astype(np.float32)

    return output_tensor


def build_5m_daily_rollup_tensor(
    all_dates: pd.DatetimeIndex,
    symbols_list: List[str],
    rth_5m_csv_path: Path,
) -> np.ndarray:
    """Aggregate 5-minute RTH bars into daily microstructure features [D, N, 5].

    Channels:
    0. intraday_5m_realized_volatility  : log realized volatility from 5m squared log-returns
    1. intraday_5m_signed_semivariance  : (upside RV - downside RV) / total RV
    2. intraday_5m_late_session_momentum: last 30 minutes (6 bars) return scaled by daily RV
    3. intraday_5m_vwap_deviation       : (session close - VWAP) / (VWAP * daily RV)
    4. has_5m_intraday_features         : binary availability mask (1.0 if present, else 0.0)
    """
    num_days = len(all_dates)
    num_assets = len(symbols_list)
    num_channels = len(INTRADAY_5M_FEATURE_NAMES)
    raw_tensor = np.zeros((num_days, num_assets, num_channels), dtype=np.float64)
    present_mask = np.zeros((num_days, num_assets), dtype=bool)

    symbols_set = set(symbols_list)
    rth_dataframe = _load_filtered_intraday_dataframe(rth_5m_csv_path, symbols_set)
    if rth_dataframe is None or rth_dataframe.empty:
        return raw_tensor.astype(np.float32)

    date_to_index = {pd.Timestamp(date_val): idx for idx, date_val in enumerate(all_dates)}
    symbol_to_index = {symbol: idx for idx, symbol in enumerate(symbols_list)}

    rth_dataframe["trading_date"] = rth_dataframe["datetime"].dt.normalize()
    grouped = rth_dataframe.groupby(["ticker", "trading_date"], sort=False)

    epsilon = 1e-8
    for (symbol, trading_date), group in grouped:
        day_index = date_to_index.get(pd.Timestamp(trading_date))
        asset_index = symbol_to_index.get(str(symbol))
        if day_index is None or asset_index is None or len(group) < 12:
            continue

        close_prices = group["close"].to_numpy(dtype=np.float64)
        volumes = group["volume"].to_numpy(dtype=np.float64)
        bar_log_returns = np.diff(np.log(np.maximum(close_prices, epsilon)))
        if len(bar_log_returns) < 10:
            continue

        squared_returns = bar_log_returns ** 2
        total_realized_variance = float(np.sum(squared_returns))
        realized_volatility = max(float(np.sqrt(max(total_realized_variance, 0.0))), 1e-4)
        log_realized_volatility = float(np.log(realized_volatility))

        upside_variance = float(np.sum(squared_returns[bar_log_returns > 0.0]))
        downside_variance = float(np.sum(squared_returns[bar_log_returns < 0.0]))
        signed_semivariance = float(
            np.clip((upside_variance - downside_variance) / max(total_realized_variance, 1e-10), -1.0, 1.0)
        )

        # Last 30 minutes = last 6 bars of 5m data
        late_window_bars = min(6, len(close_prices) - 1)
        late_start_price = max(close_prices[-late_window_bars - 1], epsilon)
        session_close = max(close_prices[-1], epsilon)
        late_session_return = float(np.log(session_close / late_start_price))
        late_session_momentum = float(np.clip(late_session_return / realized_volatility, -4.0, 4.0))

        total_volume = float(np.sum(volumes))
        if total_volume > 1e-6:
            session_vwap = float(np.sum(close_prices * volumes) / total_volume)
        else:
            session_vwap = float(np.mean(close_prices))
        vwap_deviation = float(
            np.clip((session_close - session_vwap) / max(session_vwap * realized_volatility, 1e-6), -4.0, 4.0)
        )

        raw_tensor[day_index, asset_index, 0] = log_realized_volatility
        raw_tensor[day_index, asset_index, 1] = signed_semivariance
        raw_tensor[day_index, asset_index, 2] = late_session_momentum
        raw_tensor[day_index, asset_index, 3] = vwap_deviation
        raw_tensor[day_index, asset_index, 4] = 1.0
        present_mask[day_index, asset_index] = True

    output_tensor = np.zeros((num_days, num_assets, num_channels), dtype=np.float32)
    for asset_index in range(num_assets):
        asset_mask = present_mask[:, asset_index]
        for channel_index in range(4):
            output_tensor[:, asset_index, channel_index] = _causal_masked_expanding_zscore(
                raw_tensor[:, asset_index, channel_index],
                asset_mask,
                min_valid_observations=20,
            )
        output_tensor[:, asset_index, 4] = asset_mask.astype(np.float32)

    return output_tensor
