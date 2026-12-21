"""Causal cross-asset futures market-context features for StockFormer.

Transforms local multi-asset US futures daily bars into 16 strictly causal,
lookahead-free ``[T, 16]`` float32 market-context channels aligned to either
daily (``1d``) or hourly US RTH (``1h``) StockFormer panels:

    US Treasury Rates & Yield Curve Regime (4 channels):
        0. ``futures_zn_return_21d``         : 10Y Treasury Note (ZN) 21-day robust cumulative log return
        1. ``futures_zn_return_63d``         : 10Y Treasury Note (ZN) 63-day robust cumulative log return
        2. ``futures_yield_curve_slope_21d`` : 30Y (ZB) minus 2Y (ZT) 21-day return spread (steepening/flattening proxy)
        3. ``futures_zn_volatility_21d``     : 10Y Treasury Note (ZN) 21-day realized volatility (rate-shock proxy)

    Commodities, Inflation & Industrial Cycle (6 channels):
        4. ``futures_cl_return_21d``          : WTI Crude Oil (CL) 21-day robust cumulative log return
        5. ``futures_cl_return_63d``          : WTI Crude Oil (CL) 63-day robust cumulative log return
        6. ``futures_hg_return_21d``          : Copper (HG) 21-day robust cumulative log return (industrial activity)
        7. ``futures_gc_return_21d``          : Gold (GC) 21-day robust cumulative log return (safe-haven / real rates)
        8. ``futures_copper_gold_ratio_21d``  : Copper minus Gold 21-day relative return (risk-on / risk-off proxy)
        9. ``futures_agri_basket_return_21d`` : Equal-weighted Corn (ZC) + Soybean (ZS) 21-day return (food inflation)

    Equity Index Futures Style & Risk Structure (4 channels):
       10. ``futures_nq_es_spread_21d``       : Nasdaq-100 (NQ) minus S&P 500 (ES) 21-day relative momentum
       11. ``futures_nq_ym_spread_21d``       : Nasdaq-100 (NQ) minus Dow (YM) 21-day growth-vs-value spread
       12. ``futures_es_ma63_ratio``          : S&P 500 (ES) robust pseudo-price ratio vs 63-day moving average
       13. ``futures_es_volatility_21d``      : S&P 500 (ES) 21-day realized volatility

    Cross-Asset Stock-Bond & Stock-Gold Correlation Regime (2 channels):
       14. ``futures_stock_bond_corr_63d``    : 63-day rolling correlation between ES and ZN daily returns
       15. ``futures_stock_gold_corr_63d``    : 63-day rolling correlation between ES and GC daily returns

Robustness & causality guarantees:
- Negative or non-positive raw futures closes (e.g., WTI Crude Oil on 2020-04-20)
  are sanitized via forward-fill before log-return calculation.
- Daily log returns are gently winsorized to ``[-0.25, +0.25]`` to dampen unadjusted
  contract-roll jumps without requiring external roll calendars.
- On hourly (``1h``) US RTH panels, daily futures features are strictly lagged by
  1 trading day (previous close only) so intraday bars never peek at same-day closes.
- Every channel is standardized with a strictly causal expanding window and clipped
  to ``[-5.0, 5.0]``, matching StockFormer's ``market`` tensor contract.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_FUTURES_DAILY_CSV = Path("data/futures_daily/futures_daily_combined.csv")

REQUIRED_FUTURES_TICKERS: List[str] = [
    "ES",
    "NQ",
    "YM",
    "ZN",
    "ZB",
    "ZT",
    "CL",
    "HG",
    "GC",
    "ZC",
    "ZS",
]

FUTURES_MACRO_MARKET_FEATURES: List[str] = [
    "futures_zn_return_21d",
    "futures_zn_return_63d",
    "futures_yield_curve_slope_21d",
    "futures_zn_volatility_21d",
    "futures_cl_return_21d",
    "futures_cl_return_63d",
    "futures_hg_return_21d",
    "futures_gc_return_21d",
    "futures_copper_gold_ratio_21d",
    "futures_agri_basket_return_21d",
    "futures_nq_es_spread_21d",
    "futures_nq_ym_spread_21d",
    "futures_es_ma63_ratio",
    "futures_es_volatility_21d",
    "futures_stock_bond_corr_63d",
    "futures_stock_gold_corr_63d",
]

DAILY_LOG_RETURN_CLIP_LIMIT = 0.25
STANDARDIZED_VALUE_CLIP_LIMIT = 5.0


def _parse_panel_timestamps(panel_dates: Sequence[str]) -> tuple[pd.DatetimeIndex, bool]:
    """Parse panel timestamps and detect whether the panel is intraday hourly (``1h``)."""
    date_strings = [str(date_item) for date_item in panel_dates]
    is_hourly_panel = any(len(date_item) > 10 for date_item in date_strings[: min(16, len(date_strings))])
    parsed_timestamps = pd.to_datetime(date_strings)
    return parsed_timestamps, is_hourly_panel


def _load_futures_daily_close_matrix(futures_daily_csv_path: Path) -> pd.DataFrame:
    """Load wide ``[date x ticker]`` futures close matrix with positive-price sanitization."""
    csv_path = Path(futures_daily_csv_path)
    if not csv_path.exists():
        return pd.DataFrame(columns=REQUIRED_FUTURES_TICKERS)

    raw_table = pd.read_csv(csv_path)
    if raw_table.empty or "date" not in raw_table.columns or "ticker" not in raw_table.columns:
        return pd.DataFrame(columns=REQUIRED_FUTURES_TICKERS)

    filtered_table = raw_table[raw_table["ticker"].isin(REQUIRED_FUTURES_TICKERS)].copy()
    if filtered_table.empty:
        return pd.DataFrame(columns=REQUIRED_FUTURES_TICKERS)

    filtered_table["date"] = pd.to_datetime(filtered_table["date"], errors="coerce")
    filtered_table = filtered_table.dropna(subset=["date"])

    # Prefer adj_close when present and finite; fall back to raw close
    if "adj_close" in filtered_table.columns:
        adjusted_close = pd.to_numeric(filtered_table["adj_close"], errors="coerce")
        raw_close = pd.to_numeric(filtered_table["close"], errors="coerce")
        filtered_table["effective_close"] = adjusted_close.where(adjusted_close.notna(), raw_close)
    else:
        filtered_table["effective_close"] = pd.to_numeric(filtered_table["close"], errors="coerce")

    filtered_table = filtered_table.sort_values(["date", "ticker"]).drop_duplicates(
        subset=["date", "ticker"],
        keep="last",
    )
    wide_close_frame = filtered_table.pivot(index="date", columns="ticker", values="effective_close")
    wide_close_frame = wide_close_frame.sort_index()

    # Ensure every expected ticker column exists even if a symbol is missing locally
    for ticker_symbol in REQUIRED_FUTURES_TICKERS:
        if ticker_symbol not in wide_close_frame.columns:
            wide_close_frame[ticker_symbol] = np.nan
    wide_close_frame = wide_close_frame[REQUIRED_FUTURES_TICKERS]

    # Guard non-positive prices (e.g., WTI Crude Oil negative settlement on 2020-04-20)
    sanitized_close_frame = wide_close_frame.where(wide_close_frame > 0.0, np.nan).ffill()
    return sanitized_close_frame


def _compute_robust_daily_log_returns(sanitized_close_frame: pd.DataFrame) -> pd.DataFrame:
    """Compute winsorized daily log returns to dampen unadjusted contract-roll jumps."""
    if sanitized_close_frame.empty:
        return pd.DataFrame(columns=REQUIRED_FUTURES_TICKERS)
    log_price_frame = np.log(sanitized_close_frame)
    daily_log_returns = log_price_frame.diff()
    clipped_daily_returns = daily_log_returns.clip(
        lower=-DAILY_LOG_RETURN_CLIP_LIMIT,
        upper=DAILY_LOG_RETURN_CLIP_LIMIT,
    )
    return clipped_daily_returns.fillna(0.0)


def _build_daily_futures_feature_frame(futures_daily_csv_path: Path) -> pd.DataFrame:
    """Compute the 16 raw daily cross-asset futures features indexed by futures trading date."""
    sanitized_close_frame = _load_futures_daily_close_matrix(futures_daily_csv_path)
    if sanitized_close_frame.empty:
        return pd.DataFrame(columns=FUTURES_MACRO_MARKET_FEATURES)

    daily_returns = _compute_robust_daily_log_returns(sanitized_close_frame)
    cumulative_21d = daily_returns.rolling(window=21, min_periods=5).sum()
    cumulative_63d = daily_returns.rolling(window=63, min_periods=15).sum()

    # Reconstruct roll-dampened pseudo-price for ES moving-average deviation
    es_pseudo_price = np.exp(daily_returns["ES"].cumsum())
    es_ma63 = es_pseudo_price.rolling(window=63, min_periods=15).mean()
    es_ma63_ratio = (es_pseudo_price / es_ma63.replace(0.0, np.nan)) - 1.0

    # Realized volatilities (21-day annualized scale)
    annualization_factor = float(np.sqrt(252.0))
    zn_volatility_21d = daily_returns["ZN"].rolling(window=21, min_periods=5).std() * annualization_factor
    es_volatility_21d = daily_returns["ES"].rolling(window=21, min_periods=5).std() * annualization_factor

    # Cross-asset 63-day rolling correlations
    stock_bond_corr_63d = daily_returns["ES"].rolling(window=63, min_periods=21).corr(daily_returns["ZN"])
    stock_gold_corr_63d = daily_returns["ES"].rolling(window=63, min_periods=21).corr(daily_returns["GC"])

    feature_columns: Dict[str, pd.Series] = {
        "futures_zn_return_21d": cumulative_21d["ZN"],
        "futures_zn_return_63d": cumulative_63d["ZN"],
        "futures_yield_curve_slope_21d": cumulative_21d["ZB"] - cumulative_21d["ZT"],
        "futures_zn_volatility_21d": zn_volatility_21d,
        "futures_cl_return_21d": cumulative_21d["CL"],
        "futures_cl_return_63d": cumulative_63d["CL"],
        "futures_hg_return_21d": cumulative_21d["HG"],
        "futures_gc_return_21d": cumulative_21d["GC"],
        "futures_copper_gold_ratio_21d": cumulative_21d["HG"] - cumulative_21d["GC"],
        "futures_agri_basket_return_21d": 0.5 * (cumulative_21d["ZC"] + cumulative_21d["ZS"]),
        "futures_nq_es_spread_21d": cumulative_21d["NQ"] - cumulative_21d["ES"],
        "futures_nq_ym_spread_21d": cumulative_21d["NQ"] - cumulative_21d["YM"],
        "futures_es_ma63_ratio": es_ma63_ratio,
        "futures_es_volatility_21d": es_volatility_21d,
        "futures_stock_bond_corr_63d": stock_bond_corr_63d,
        "futures_stock_gold_corr_63d": stock_gold_corr_63d,
    }
    daily_feature_frame = pd.DataFrame(feature_columns, index=daily_returns.index)
    return daily_feature_frame[FUTURES_MACRO_MARKET_FEATURES]


def _align_daily_features_to_panel(
    daily_feature_frame: pd.DataFrame,
    target_timestamps: pd.DatetimeIndex,
    is_hourly_panel: bool,
) -> pd.DataFrame:
    """Align daily futures features to daily or hourly panel timestamps with strict causality."""
    if daily_feature_frame.empty:
        return pd.DataFrame(0.0, index=target_timestamps, columns=FUTURES_MACRO_MARKET_FEATURES)

    source_frame = daily_feature_frame.sort_index().copy()
    source_frame.index = pd.to_datetime(source_frame.index).normalize()

    if is_hourly_panel:
        # Strict causal lag: intraday RTH bars only see the previous trading day's futures close.
        # Map each panel bar's calendar date strictly backward using merge_asof(..., allow_exact_matches=False).
        bar_dates_frame = pd.DataFrame({"bar_date": target_timestamps.normalize()})
        source_reset = source_frame.reset_index().rename(columns={source_frame.index.name or "index": "futures_date"})
        source_reset = source_reset.sort_values("futures_date")
        aligned_merged = pd.merge_asof(
            bar_dates_frame,
            source_reset,
            left_on="bar_date",
            right_on="futures_date",
            direction="backward",
            allow_exact_matches=False,
        )
        aligned_frame = aligned_merged[FUTURES_MACRO_MARKET_FEATURES].copy()
        aligned_frame.index = target_timestamps
        return aligned_frame

    # Daily panel: backward-align on or before trading date t (signal at close t, executed at close t+1).
    target_dates_frame = pd.DataFrame({"panel_date": target_timestamps.normalize()})
    source_reset = source_frame.reset_index().rename(columns={source_frame.index.name or "index": "futures_date"})
    source_reset = source_reset.sort_values("futures_date")
    aligned_merged = pd.merge_asof(
        target_dates_frame,
        source_reset,
        left_on="panel_date",
        right_on="futures_date",
        direction="backward",
        allow_exact_matches=True,
    )
    aligned_frame = aligned_merged[FUTURES_MACRO_MARKET_FEATURES].copy()
    aligned_frame.index = target_timestamps
    return aligned_frame


def _standardize_causally_expanding(
    raw_feature_frame: pd.DataFrame,
    min_periods: int = 63,
    clip_limit: float = STANDARDIZED_VALUE_CLIP_LIMIT,
) -> np.ndarray:
    """Standardize each futures macro channel with a strictly causal expanding window."""
    cleaned_frame = raw_feature_frame.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    expanding_mean = cleaned_frame.expanding(min_periods=min_periods).mean()
    expanding_std = cleaned_frame.expanding(min_periods=min_periods).std()
    safe_std = expanding_std.where(expanding_std > 1e-6, 1.0)
    normalized_frame = (cleaned_frame - expanding_mean) / safe_std
    normalized_array = normalized_frame.fillna(0.0).clip(-clip_limit, clip_limit).to_numpy(dtype=np.float32)
    return np.nan_to_num(
        normalized_array,
        nan=0.0,
        posinf=clip_limit,
        neginf=-clip_limit,
    ).astype(np.float32)


def build_futures_macro_cache_for_panel(
    panel_dates: Sequence[str],
    cache_path: Path,
    futures_daily_csv_path: Path = DEFAULT_FUTURES_DAILY_CSV,
) -> Path:
    """Build and cache ``[T, 16]`` float32 causal cross-asset futures features aligned to ``panel_dates``."""
    start_time = time.time()
    target_timestamps, is_hourly_panel = _parse_panel_timestamps(panel_dates)

    daily_feature_frame = _build_daily_futures_feature_frame(Path(futures_daily_csv_path))
    aligned_feature_frame = _align_daily_features_to_panel(
        daily_feature_frame=daily_feature_frame,
        target_timestamps=target_timestamps,
        is_hourly_panel=is_hourly_panel,
    )

    min_expanding_bars = 140 if is_hourly_panel else 63
    standardized_market = _standardize_causally_expanding(
        raw_feature_frame=aligned_feature_frame,
        min_periods=min_expanding_bars,
        clip_limit=STANDARDIZED_VALUE_CLIP_LIMIT,
    )

    resolved_cache_path = Path(cache_path)
    resolved_cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        resolved_cache_path,
        market=standardized_market,
        dates=np.array([str(date_item) for date_item in panel_dates]),
        market_names=np.array(FUTURES_MACRO_MARKET_FEATURES),
    )
    nonzero_ratio = float((np.abs(standardized_market) > 1e-6).mean())
    timeframe_label = "1h" if is_hourly_panel else "1d"
    print(
        f"[futures-macro] saved {resolved_cache_path} ({timeframe_label}) shape={standardized_market.shape} "
        f"nonzero={nonzero_ratio * 100:.1f}% ({time.time() - start_time:.2f}s)",
        flush=True,
    )
    return resolved_cache_path


def attach_futures_macro_features(
    panel: Dict[str, np.ndarray],
    cache_path: Path,
    enabled: bool,
    auto_build_fn: Optional[Callable[[], Path]] = None,
) -> Dict[str, np.ndarray]:
    """Attach or strip the 16 cross-asset futures market-context channels in-memory."""
    existing_market_names = [str(name) for name in panel["market_names"]]
    futures_name_set = set(FUTURES_MACRO_MARKET_FEATURES)
    base_market_indices = [idx for idx, name in enumerate(existing_market_names) if name not in futures_name_set]

    if not enabled:
        if len(base_market_indices) != len(existing_market_names):
            panel["market"] = panel["market"][:, base_market_indices]
            panel["market_names"] = np.asarray([existing_market_names[idx] for idx in base_market_indices])
        return panel

    if all(name in existing_market_names for name in FUTURES_MACRO_MARKET_FEATURES):
        return panel

    resolved_cache_path = Path(cache_path)
    if not resolved_cache_path.exists() and auto_build_fn is not None:
        auto_build_fn()

    if not resolved_cache_path.exists():
        print(
            f"[futures-macro] warning: {resolved_cache_path} not found; proceeding without futures macro features",
            flush=True,
        )
        return panel

    cached_archive = np.load(resolved_cache_path, allow_pickle=False)
    cached_market = cached_archive["market"].astype(np.float32, copy=False)
    cached_dates = [str(date_item) for date_item in cached_archive["dates"]]
    cached_names = [str(name) for name in cached_archive["market_names"]]

    panel_dates = [str(date_item) for date_item in panel["dates"]]
    if (
        len(cached_dates) == len(panel_dates)
        and cached_dates == panel_dates
        and cached_names == FUTURES_MACRO_MARKET_FEATURES
    ):
        aligned_futures_market = cached_market
    else:
        date_to_index = {date_str: idx for idx, date_str in enumerate(cached_dates)}
        aligned_futures_market = np.zeros((len(panel_dates), len(FUTURES_MACRO_MARKET_FEATURES)), dtype=np.float32)
        matched_panel_indices = [idx for idx, date_str in enumerate(panel_dates) if date_str in date_to_index]
        matched_cache_indices = [date_to_index[panel_dates[idx]] for idx in matched_panel_indices]
        if matched_panel_indices:
            aligned_futures_market[matched_panel_indices] = cached_market[matched_cache_indices]

    base_market = panel["market"][:, base_market_indices].astype(np.float32, copy=False)
    base_market_names = [existing_market_names[idx] for idx in base_market_indices]
    panel["market"] = np.concatenate([base_market, aligned_futures_market], axis=1)
    panel["market_names"] = np.asarray(base_market_names + list(FUTURES_MACRO_MARKET_FEATURES))
    return panel
