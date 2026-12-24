"""Dedicated SEC EDGAR 8-K/6-K event-conditioning feature channels for StockFormer.

Separates high-signal regulatory SEC filings (``source='sec_edgar_8k'``) from general
financial news so that low-frequency corporate events (earnings, M&A, restatements,
bankruptcy, executive turnover) are never diluted by high-volume media articles.

Produces 8 strictly causal, lookahead-free stock-level event channels aligned to
``[T, N]`` daily (``1d``) or hourly (``1h``) StockFormer panels:

    0. ``sec_event_sentiment_ema5``        : 5-day EWMA of confidence-weighted SEC net sentiment
    1. ``sec_event_sentiment_ema20``       : 20-day EWMA of SEC sentiment (post-event drift)
    2. ``sec_severe_negative_decay5``      : 5-day decaying severe-negative shock intensity
    3. ``sec_earnings_window_decay5``      : 5-day decaying earnings release (Item 2.02) window
    4. ``sec_positive_catalyst_decay10``   : 10-day decaying positive catalyst (M&A / agreements)
    5. ``sec_negative_governance_decay10`` : 10-day decaying governance / distress risk intensity
    6. ``sec_filing_intensity_20d``        : 20-day rolling log1p SEC filing count
    7. ``sec_days_since_filing_decay``     : Exponential recency decay ``exp(-days_since / 10)``
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

SEC_EVENT_FEATURES: List[str] = [
    "sec_event_sentiment_ema5",
    "sec_event_sentiment_ema20",
    "sec_severe_negative_decay5",
    "sec_earnings_window_decay5",
    "sec_positive_catalyst_decay10",
    "sec_negative_governance_decay10",
    "sec_filing_intensity_20d",
    "sec_days_since_filing_decay",
]

EARNINGS_EVENT_TAGS = frozenset({
    "earnings_release",
    "earnings",
})

POSITIVE_CATALYST_TAGS = frozenset({
    "merger_completed",
    "material_agreement",
    "change_of_control",
    "mna",
})

NEGATIVE_GOVERNANCE_WEIGHTS: Dict[str, float] = {
    "agreement_terminated": 1.0,
    "restructuring_cost": 0.85,
    "debt_acceleration": 0.90,
    "auditor_change": 0.70,
    "equity_dilution": 0.55,
    "officer_change": 0.35,
    "holder_rights_change": 0.45,
    "debt_obligation": 0.30,
    "plan_trading_suspension": 0.40,
}

LLM_CONDITIONAL_RISK_TAGS = frozenset({
    "regulatory",
    "legal",
})


def _normalize_ticker_symbol(ticker_symbol: str) -> str:
    return str(ticker_symbol).upper().replace("-", ".").replace("/", ".")


def _causal_ewma_matrix(value_matrix: np.ndarray, span_days: int) -> np.ndarray:
    """Compute causal exponential moving average along time axis 0 for a [D, N] matrix."""
    num_days, num_stocks = value_matrix.shape
    smoothed_matrix = np.zeros((num_days, num_stocks), dtype=np.float32)
    if num_days == 0:
        return smoothed_matrix
    alpha_weight = 2.0 / (float(span_days) + 1.0)
    decay_weight = 1.0 - alpha_weight
    running_state = np.zeros(num_stocks, dtype=np.float32)
    for day_index in range(num_days):
        running_state = alpha_weight * value_matrix[day_index] + decay_weight * running_state
        smoothed_matrix[day_index] = running_state
    return smoothed_matrix


def _causal_event_decay_matrix(impulse_matrix: np.ndarray, half_life_days: float) -> np.ndarray:
    """Compute causal exponentially decaying event shock memory along time axis 0."""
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


def _causal_rolling_sum_matrix(value_matrix: np.ndarray, window_days: int) -> np.ndarray:
    """Compute causal rolling sum over ``window_days`` along axis 0."""
    cumulative_sum = np.cumsum(value_matrix, axis=0, dtype=np.float64)
    rolling_sum = cumulative_sum.copy()
    if len(value_matrix) > window_days:
        rolling_sum[window_days:] = cumulative_sum[window_days:] - cumulative_sum[:-window_days]
    return rolling_sum.astype(np.float32)


def _causal_recency_decay_matrix(has_event_matrix: np.ndarray, scale_days: float = 10.0) -> np.ndarray:
    """Compute ``exp(-days_since_last_filing / scale_days)`` causally (0 before first filing)."""
    num_days, num_stocks = has_event_matrix.shape
    recency_matrix = np.zeros((num_days, num_stocks), dtype=np.float32)
    if num_days == 0:
        return recency_matrix
    decay_step = float(np.exp(-1.0 / max(scale_days, 1e-3)))
    running_recency = np.zeros(num_stocks, dtype=np.float32)
    for day_index in range(num_days):
        running_recency = np.where(has_event_matrix[day_index] > 0.0, 1.0, running_recency * decay_step)
        recency_matrix[day_index] = running_recency
    return recency_matrix


def _cross_sectional_robust_zscore(
    raw_matrix: np.ndarray,
    clip_limit: float = 5.0,
) -> np.ndarray:
    """Normalize per-date cross section using median/MAD, keeping quiet rows at 0."""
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


def load_sec_edgar_filings_frame(
    sqlite_path: Path,
    csv_fallback_path: Path = Path("data/news_archive/edgar_8k/edgar_8k_filings.csv"),
) -> pd.DataFrame:
    """Load SEC EDGAR 8-K/6-K records from SQLite cache (or CSV fallback)."""
    columns = [
        "ticker",
        "effective_date",
        "event_tag",
        "sentiment_score",
        "confidence",
        "severe_negative",
        "severe_positive",
        "title",
    ]
    if sqlite_path.exists():
        try:
            connection = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True, timeout=15.0)
            query = (
                "SELECT ticker, effective_date, event_tag, sentiment_score, confidence, "
                "severe_negative, COALESCE(severe_positive, 0) AS severe_positive, "
                "COALESCE(title, '') AS title "
                "FROM articles WHERE source = 'sec_edgar_8k'"
            )
            filings_frame = pd.read_sql_query(query, connection)
            connection.close()
            if not filings_frame.empty:
                return filings_frame
        except Exception as exc:  # noqa: BLE001
            print(f"[sec-events] sqlite read warning ({exc}); trying CSV fallback", flush=True)

    if csv_fallback_path.exists():
        base_csv_columns = ["ticker", "effective_date", "event_tag", "sentiment_score", "confidence", "severe_negative"]
        filings_frame = pd.read_csv(csv_fallback_path, usecols=base_csv_columns)
        filings_frame["severe_positive"] = 0
        filings_frame["title"] = ""
        return filings_frame

    return pd.DataFrame(columns=columns)


def build_sec_event_tensor_for_dates(
    filings_frame: pd.DataFrame,
    trading_dates: Sequence[str],
    tickers: Sequence[str],
) -> np.ndarray:
    """Build [D, N, 8] float16 causal SEC event-conditioning tensor aligned to daily dates."""
    date_strings = [str(item)[:10] for item in trading_dates]
    normalized_tickers = [_normalize_ticker_symbol(item) for item in tickers]
    num_days = len(date_strings)
    num_stocks = len(normalized_tickers)

    if filings_frame.empty or num_days == 0 or num_stocks == 0:
        return np.zeros((num_days, num_stocks, len(SEC_EVENT_FEATURES)), dtype=np.float16)

    date_to_index = {date_str: idx for idx, date_str in enumerate(date_strings)}
    ticker_to_index = {ticker_str: idx for idx, ticker_str in enumerate(normalized_tickers)}

    work_frame = filings_frame.copy()
    work_frame["ticker"] = work_frame["ticker"].map(_normalize_ticker_symbol)
    work_frame["effective_date"] = work_frame["effective_date"].astype(str).str.slice(0, 10)
    work_frame["day_index"] = work_frame["effective_date"].map(date_to_index)
    work_frame["stock_index"] = work_frame["ticker"].map(ticker_to_index)
    work_frame = work_frame.dropna(subset=["day_index", "stock_index"])

    daily_weighted_sentiment = np.zeros((num_days, num_stocks), dtype=np.float32)
    daily_confidence_sum = np.zeros((num_days, num_stocks), dtype=np.float32)
    daily_filing_count = np.zeros((num_days, num_stocks), dtype=np.float32)
    daily_severe_negative = np.zeros((num_days, num_stocks), dtype=np.float32)
    daily_earnings_flag = np.zeros((num_days, num_stocks), dtype=np.float32)
    daily_positive_catalyst = np.zeros((num_days, num_stocks), dtype=np.float32)
    daily_negative_governance = np.zeros((num_days, num_stocks), dtype=np.float32)

    if not work_frame.empty:
        day_indices = work_frame["day_index"].astype(np.int64).to_numpy()
        stock_indices = work_frame["stock_index"].astype(np.int64).to_numpy()
        sentiment_values = pd.to_numeric(work_frame["sentiment_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        confidence_values = np.clip(
            pd.to_numeric(work_frame["confidence"], errors="coerce").fillna(0.3).to_numpy(dtype=np.float32),
            0.05,
            1.0,
        )
        severe_neg_flags = (
            work_frame["severe_negative"].astype(str).str.lower().isin({"1", "true", "yes"}).to_numpy(dtype=np.float32)
        )
        if "severe_positive" in work_frame.columns:
            severe_pos_flags = (
                work_frame["severe_positive"].astype(str).str.lower().isin({"1", "true", "yes"}).to_numpy(dtype=np.float32)
            )
        else:
            severe_pos_flags = np.zeros(len(work_frame), dtype=np.float32)
        event_tags = work_frame["event_tag"].fillna("").astype(str).str.strip().str.lower().to_numpy()
        if "title" in work_frame.columns:
            has_item_202 = work_frame["title"].fillna("").astype(str).str.contains("2.02", regex=False).to_numpy()
        else:
            has_item_202 = np.zeros(len(work_frame), dtype=bool)

        severe_magnitude = severe_neg_flags * np.maximum(np.abs(np.minimum(sentiment_values, -0.5)), 0.7)
        earnings_indicator = (
            np.isin(event_tags, list(EARNINGS_EVENT_TAGS)) | has_item_202
        ).astype(np.float32)
        positive_tag_mask = np.isin(event_tags, list(POSITIVE_CATALYST_TAGS)) & (
            (event_tags != "mna") | (sentiment_values >= 0.0)
        )
        positive_catalyst_indicator = (positive_tag_mask | (severe_pos_flags > 0.5)).astype(np.float32)
        governance_risk_weights = np.array(
            [
                NEGATIVE_GOVERNANCE_WEIGHTS.get(
                    tag,
                    0.60 if (tag in LLM_CONDITIONAL_RISK_TAGS and sent_val <= -0.25) else 0.0,
                )
                for tag, sent_val in zip(event_tags, sentiment_values)
            ],
            dtype=np.float32,
        )

        np.add.at(daily_weighted_sentiment, (day_indices, stock_indices), sentiment_values * confidence_values)
        np.add.at(daily_confidence_sum, (day_indices, stock_indices), confidence_values)
        np.add.at(daily_filing_count, (day_indices, stock_indices), 1.0)
        np.add.at(daily_severe_negative, (day_indices, stock_indices), severe_magnitude)
        np.add.at(daily_earnings_flag, (day_indices, stock_indices), earnings_indicator)
        np.add.at(daily_positive_catalyst, (day_indices, stock_indices), positive_catalyst_indicator)
        np.add.at(daily_negative_governance, (day_indices, stock_indices), governance_risk_weights)

    daily_net_sentiment = np.divide(
        daily_weighted_sentiment,
        daily_confidence_sum,
        out=np.zeros_like(daily_weighted_sentiment),
        where=daily_confidence_sum > 1e-6,
    )

    sentiment_ema5 = _causal_ewma_matrix(daily_net_sentiment, span_days=5)
    sentiment_ema20 = _causal_ewma_matrix(daily_net_sentiment, span_days=20)
    severe_negative_decay5 = _causal_event_decay_matrix(np.clip(daily_severe_negative, 0.0, 3.0), half_life_days=3.0)
    earnings_window_decay5 = _causal_event_decay_matrix(np.clip(daily_earnings_flag, 0.0, 1.0), half_life_days=3.0)
    positive_catalyst_decay10 = _causal_event_decay_matrix(np.clip(daily_positive_catalyst, 0.0, 2.0), half_life_days=6.0)
    negative_governance_decay10 = _causal_event_decay_matrix(
        np.clip(daily_negative_governance, 0.0, 2.0),
        half_life_days=6.0,
    )
    filing_intensity_20d = np.log1p(_causal_rolling_sum_matrix(daily_filing_count, window_days=20))
    days_since_filing_decay = _causal_recency_decay_matrix(daily_filing_count, scale_days=10.0)

    # Keep sparse shock/event channels in bounded natural scale or robust z-score
    channel_arrays = [
        _cross_sectional_robust_zscore(sentiment_ema5),
        _cross_sectional_robust_zscore(sentiment_ema20),
        np.clip(severe_negative_decay5, 0.0, 5.0),
        np.clip(earnings_window_decay5, 0.0, 3.0),
        np.clip(positive_catalyst_decay10, 0.0, 3.0),
        np.clip(negative_governance_decay10, 0.0, 3.0),
        _cross_sectional_robust_zscore(filing_intensity_20d),
        _cross_sectional_robust_zscore(days_since_filing_decay),
    ]
    feature_tensor = np.stack(channel_arrays, axis=-1).astype(np.float16)
    return feature_tensor


def save_sec_event_cache(
    cache_path: Path,
    feature_tensor: np.ndarray,
    timestamps: Sequence[str],
    tickers: Sequence[str],
) -> Path:
    """Persist aligned SEC event-conditioning tensor to ``.npz`` cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        feats=feature_tensor.astype(np.float16),
        dates=np.asarray(list(timestamps)),
        tickers=np.asarray(list(tickers)),
        feature_names=np.asarray(SEC_EVENT_FEATURES),
    )
    return cache_path


def build_sec_event_cache_for_panel(
    panel_dates: Sequence[str],
    panel_tickers: Sequence[str],
    cache_path: Path,
    sqlite_path: Path = Path("data/stock_former/news_sentiment_cache.sqlite"),
    csv_fallback_path: Path = Path("data/news_archive/edgar_8k/edgar_8k_filings.csv"),
) -> Path:
    """Build and cache SEC event-conditioning features aligned to daily or hourly panel timestamps."""
    start_time = time.time()
    filings_frame = load_sec_edgar_filings_frame(
        sqlite_path=sqlite_path,
        csv_fallback_path=csv_fallback_path,
    )
    raw_timestamps = [str(item) for item in panel_dates]
    day_keys = [timestamp[:10] for timestamp in raw_timestamps]
    unique_days = list(dict.fromkeys(day_keys))

    daily_tensor = build_sec_event_tensor_for_dates(
        filings_frame=filings_frame,
        trading_dates=unique_days,
        tickers=panel_tickers,
    )

    if len(unique_days) == len(raw_timestamps):
        aligned_tensor = daily_tensor
    else:
        # Map daily effective_date SEC channels onto intraday (1h) bars of the same trading day
        day_to_index = {day_str: idx for idx, day_str in enumerate(unique_days)}
        row_indices = np.array([day_to_index[day_str] for day_str in day_keys], dtype=np.int64)
        aligned_tensor = daily_tensor[row_indices]

    save_sec_event_cache(
        cache_path=cache_path,
        feature_tensor=aligned_tensor,
        timestamps=raw_timestamps,
        tickers=[_normalize_ticker_symbol(t) for t in panel_tickers],
    )
    print(
        f"[sec-events] saved {cache_path}  T={aligned_tensor.shape[0]} N={aligned_tensor.shape[1]} "
        f"F={aligned_tensor.shape[2]} (source rows={len(filings_frame)}) ({time.time() - start_time:.1f}s)",
        flush=True,
    )
    return cache_path


def attach_sec_event_features(
    panel: Dict[str, np.ndarray],
    cache_path: Path,
    enabled: bool,
    auto_build_fn: Optional[Callable[[], Path]] = None,
) -> Dict[str, np.ndarray]:
    """Attach or strip the 8 dedicated SEC EDGAR event-conditioning channels in-memory."""
    existing_feature_names = [str(name) for name in panel["feature_names"]]
    sec_name_set = set(SEC_EVENT_FEATURES)
    base_indices = [idx for idx, name in enumerate(existing_feature_names) if name not in sec_name_set]

    if not enabled:
        if len(base_indices) != len(existing_feature_names):
            panel["feats"] = panel["feats"][:, :, base_indices]
            panel["feature_names"] = np.asarray([existing_feature_names[idx] for idx in base_indices])
        return panel

    if all(name in existing_feature_names for name in SEC_EVENT_FEATURES):
        return panel

    if not cache_path.exists():
        if auto_build_fn is not None:
            auto_build_fn()
        else:
            print(f"[sec-events] warning: cache {cache_path} not found; skipping SEC event channels", flush=True)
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
        and cached_names == SEC_EVENT_FEATURES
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
            (len(panel_dates), len(panel_tickers), len(SEC_EVENT_FEATURES)),
            dtype=np.float16,
        )
        if panel_date_indices and panel_ticker_indices:
            aligned_extra[np.ix_(panel_date_indices, panel_ticker_indices)] = cached_feats[
                np.ix_(cache_date_indices, cache_ticker_indices)
            ]

    base_feats = panel["feats"][:, :, base_indices]
    base_names = [existing_feature_names[idx] for idx in base_indices]
    panel["feats"] = np.concatenate([base_feats, aligned_extra], axis=2)
    panel["feature_names"] = np.asarray(base_names + list(SEC_EVENT_FEATURES))
    return panel
