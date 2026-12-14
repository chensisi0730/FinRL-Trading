#!/usr/bin/env python3
"""Fetch structured historical Earnings Surprise data (EPS Actual vs Consensus Estimate).

Downloads 20+ years of quarterly earnings surprises for the StockFormer equity universe
and strictly aligns each release timestamp to a lookahead-free US trading ``effective_date``
using America/New_York 16:00 close rules:

- Primary source (free, no key required): Yahoo Finance ``Ticker.get_earnings_dates(limit=100)``
  providing exact Eastern release timestamps, ``EPS Estimate``, ``Reported EPS``, and ``Surprise(%)``.
- Optional secondary source: Financial Modeling Prep (FMP) when ``FMP_API_KEY`` is configured.
- Local offline fallback: ``data/fundamental_data_full.csv`` seasonal EPS (for delisted/missing symbols).

Output:
    ``data/earnings_surprise/earnings_surprise_history.csv``
    ``data/earnings_surprise/summary.json``

Examples:
    # 1. Fetch full 20y earnings surprise history for all panel tickers (resumable):
    /home/css/miniconda3/bin/python3 scripts/fetch_earnings_surprise.py

    # 2. Quick probe on 5 tickers:
    /home/css/miniconda3/bin/python3 scripts/fetch_earnings_surprise.py --tickers AAPL,MSFT,NVDA,AMZN,COST

    # 3. Incremental refresh of recent earnings season (only re-fetch tickers missing recent updates):
    /home/css/miniconda3/bin/python3 scripts/fetch_earnings_surprise.py --refresh-recent
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # noqa: BLE001
    pass

NEW_YORK_TZ = ZoneInfo("America/New_York")
DEFAULT_OUT_DIR = Path("data/earnings_surprise")
DEFAULT_PANEL_PATH = Path("data/stock_former/panel.npz")
DEFAULT_RAW_CSV = Path("data/top500_20y_daily/top500_combined_20y_daily.csv")
DEFAULT_FUNDAMENTAL_CSV = Path("data/fundamental_data_full.csv")


def normalize_ticker_symbol(ticker_symbol: str) -> str:
    return str(ticker_symbol).upper().strip().replace("-", ".").replace("/", ".")


def to_yahoo_ticker_symbol(ticker_symbol: str) -> str:
    return normalize_ticker_symbol(ticker_symbol).replace(".", "-")


def load_trading_calendar_dates(
    panel_path: Path = DEFAULT_PANEL_PATH,
    raw_csv_path: Path = DEFAULT_RAW_CSV,
) -> np.ndarray:
    """Return sorted array of trading date strings ``YYYY-MM-DD`` for effective-date alignment."""
    if panel_path.exists():
        archive = np.load(panel_path, allow_pickle=False)
        dates = sorted({str(item)[:10] for item in archive["dates"]})
        if dates:
            return np.asarray(dates)
    if raw_csv_path.exists():
        raw_dates = pd.read_csv(raw_csv_path, usecols=["date"])["date"].dropna().astype(str).str.slice(0, 10).unique()
        return np.asarray(sorted(raw_dates))
    # Fallback business-day calendar
    business_days = pd.bdate_range("2000-01-01", "2028-12-31")
    return np.asarray([str(ts.date()) for ts in business_days])


def load_universe_tickers(
    panel_path: Path = DEFAULT_PANEL_PATH,
    raw_csv_path: Path = DEFAULT_RAW_CSV,
    explicit_tickers: Optional[str] = None,
) -> List[str]:
    """Resolve target equity tickers from CLI argument, panel.npz, or raw daily CSV."""
    if explicit_tickers:
        return sorted({normalize_ticker_symbol(t) for t in explicit_tickers.split(",") if t.strip()})
    if panel_path.exists():
        archive = np.load(panel_path, allow_pickle=False)
        return sorted({normalize_ticker_symbol(str(t)) for t in archive["tickers"]})
    if raw_csv_path.exists():
        raw_tickers = pd.read_csv(raw_csv_path, usecols=["ticker"])["ticker"].dropna().astype(str).unique()
        return sorted({normalize_ticker_symbol(t) for t in raw_tickers})
    raise SystemExit("No ticker source found; pass --tickers or build data/stock_former/panel.npz first.")


def align_release_to_effective_date(
    release_timestamp: pd.Timestamp,
    trading_dates_array: np.ndarray,
) -> str:
    """Map an earnings release timestamp to the first US trading day whose close reflects the release.

    Strict lookahead-free rule (America/New_York):
    - Release strictly before 16:00 ET on a trading day -> same trading day (known before close t).
    - Release at or after 16:00 ET (after-market close) -> strictly next trading day.
    - Release on weekend / holiday -> next trading day.
    - Date-only naive timestamps (unknown release time) -> conservatively treated as after-close
      (rolled to next trading day) to prevent intraday lookahead leakage.
    """
    if release_timestamp.tzinfo is None:
        # Unknown intraday time -> conservative after-close handling
        base_date_str = release_timestamp.strftime("%Y-%m-%d")
        idx = int(np.searchsorted(trading_dates_array, base_date_str, side="right"))
        if idx < len(trading_dates_array):
            return str(trading_dates_array[idx])
        return (release_timestamp + pd.offsets.BDay(1)).strftime("%Y-%m-%d")

    eastern_timestamp = release_timestamp.tz_convert(NEW_YORK_TZ)
    date_str = eastern_timestamp.strftime("%Y-%m-%d")
    is_after_market_close = (eastern_timestamp.hour > 16) or (
        eastern_timestamp.hour == 16 and eastern_timestamp.minute >= 0
    )

    if is_after_market_close:
        idx = int(np.searchsorted(trading_dates_array, date_str, side="right"))
    else:
        idx = int(np.searchsorted(trading_dates_array, date_str, side="left"))

    if idx < len(trading_dates_array):
        return str(trading_dates_array[idx])
    fallback_offset = pd.offsets.BDay(1) if is_after_market_close else pd.offsets.BDay(0)
    return (eastern_timestamp.tz_localize(None) + fallback_offset).strftime("%Y-%m-%d")


def fetch_single_ticker_yahoo(
    ticker_symbol: str,
    trading_dates_array: np.ndarray,
    limit: int = 100,
    max_retries: int = 3,
) -> List[Dict[str, object]]:
    """Fetch historical earnings surprises for one ticker via Yahoo Finance."""
    import yfinance as yf

    yahoo_symbol = to_yahoo_ticker_symbol(ticker_symbol)
    normalized_symbol = normalize_ticker_symbol(ticker_symbol)
    last_error: Optional[Exception] = None

    for attempt in range(max_retries):
        try:
            ticker_client = yf.Ticker(yahoo_symbol)
            earnings_frame = ticker_client.get_earnings_dates(limit=limit)
            if earnings_frame is None or earnings_frame.empty:
                return []

            rows: List[Dict[str, object]] = []
            for release_ts, record in earnings_frame.iterrows():
                reported_eps = pd.to_numeric(record.get("Reported EPS"), errors="coerce")
                estimated_eps = pd.to_numeric(record.get("EPS Estimate"), errors="coerce")
                surprise_pct = pd.to_numeric(record.get("Surprise(%)"), errors="coerce")
                if not np.isfinite(reported_eps):
                    continue

                timestamp_obj = pd.Timestamp(release_ts)
                effective_date = align_release_to_effective_date(timestamp_obj, trading_dates_array)
                release_iso = (
                    timestamp_obj.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
                    if timestamp_obj.tzinfo is not None
                    else timestamp_obj.strftime("%Y-%m-%dT21:00:00Z")
                )

                eps_diff = float(reported_eps - estimated_eps) if np.isfinite(estimated_eps) else np.nan
                if not np.isfinite(surprise_pct) and np.isfinite(estimated_eps):
                    denom = max(abs(float(estimated_eps)), 0.05)
                    surprise_pct = float(np.clip((eps_diff / denom) * 100.0, -500.0, 500.0))

                rows.append(
                    {
                        "ticker": normalized_symbol,
                        "effective_date": effective_date,
                        "release_utc": release_iso,
                        "eps_estimate": float(estimated_eps) if np.isfinite(estimated_eps) else np.nan,
                        "eps_actual": float(reported_eps),
                        "eps_surprise_diff": eps_diff,
                        "eps_surprise_pct": float(surprise_pct) if np.isfinite(surprise_pct) else np.nan,
                        "source": "yahoo_earnings",
                    }
                )
            return rows
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(1.0 * (attempt + 1))

    if last_error is not None:
        print(f"[earnings-fetch] warning {normalized_symbol}: {last_error}", flush=True)
    return []


def load_fundamental_fallback_rows(
    missing_tickers: Sequence[str],
    trading_dates_array: np.ndarray,
    fundamental_csv: Path = DEFAULT_FUNDAMENTAL_CSV,
) -> List[Dict[str, object]]:
    """Build seasonal-random-walk EPS surprise fallback rows from local fundamental_data_full.csv."""
    if not missing_tickers or not fundamental_csv.exists():
        return []
    target_set = {normalize_ticker_symbol(t) for t in missing_tickers}
    frame = pd.read_csv(
        fundamental_csv,
        usecols=["ticker", "datadate", "EPS", "filing_date", "accepted_date"],
    )
    frame["ticker"] = frame["ticker"].map(normalize_ticker_symbol)
    frame = frame[frame["ticker"].isin(target_set)].copy()
    if frame.empty:
        return []

    frame["eps_actual"] = pd.to_numeric(frame["EPS"], errors="coerce")
    frame = frame.dropna(subset=["eps_actual"]).copy()
    frame["release_date"] = frame["accepted_date"].fillna(frame["filing_date"]).fillna(frame["datadate"])
    frame = frame.dropna(subset=["release_date"]).sort_values(["ticker", "release_date"])

    rows: List[Dict[str, object]] = []
    for ticker_symbol, group in frame.groupby("ticker", sort=False):
        group = group.drop_duplicates(subset=["release_date"], keep="last").reset_index(drop=True)
        eps_series = group["eps_actual"].to_numpy(dtype=np.float64)
        for row_idx in range(len(group)):
            raw_date = pd.Timestamp(str(group.loc[row_idx, "release_date"])[:10])
            effective_date = align_release_to_effective_date(raw_date, trading_dates_array)
            eps_actual = float(eps_series[row_idx])
            # Seasonal random walk proxy estimate: EPS from 4 quarters ago
            eps_est = float(eps_series[row_idx - 4]) if row_idx >= 4 else np.nan
            eps_diff = eps_actual - eps_est if np.isfinite(eps_est) else np.nan
            surprise_pct = (
                float(np.clip((eps_diff / max(abs(eps_est), 0.05)) * 100.0, -500.0, 500.0))
                if np.isfinite(eps_diff)
                else np.nan
            )
            rows.append(
                {
                    "ticker": str(ticker_symbol),
                    "effective_date": effective_date,
                    "release_utc": raw_date.strftime("%Y-%m-%dT21:00:00Z"),
                    "eps_estimate": eps_est,
                    "eps_actual": eps_actual,
                    "eps_surprise_diff": eps_diff,
                    "eps_surprise_pct": surprise_pct,
                    "source": "local_fundamental_fallback",
                }
            )
    return rows


def enrich_causal_surprise_metrics(raw_frame: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal per-ticker SUE, YoY EPS growth/acceleration, and beat streak."""
    if raw_frame.empty:
        return raw_frame

    work = raw_frame.copy()
    work["ticker"] = work["ticker"].map(normalize_ticker_symbol)
    work["effective_date"] = work["effective_date"].astype(str).str.slice(0, 10)
    work = work.sort_values(["ticker", "effective_date", "release_utc"])
    # Deduplicate same (ticker, effective_date), preferring yahoo_earnings over fallback
    source_rank = {"yahoo_earnings": 0, "fmp_earnings": 0, "local_fundamental_fallback": 1}
    work["_src_rank"] = work["source"].map(lambda s: source_rank.get(str(s), 2))
    work = work.sort_values(["ticker", "effective_date", "_src_rank", "release_utc"])
    work = work.drop_duplicates(subset=["ticker", "effective_date"], keep="first").drop(columns=["_src_rank"])

    enriched_groups: List[pd.DataFrame] = []
    for _, group in work.groupby("ticker", sort=False):
        group = group.sort_values("effective_date").reset_index(drop=True)
        num_rows = len(group)

        eps_actual = pd.to_numeric(group["eps_actual"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        eps_diff = pd.to_numeric(group["eps_surprise_diff"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        surprise_pct = pd.to_numeric(group["eps_surprise_pct"], errors="coerce").to_numpy(dtype=np.float64, copy=True)

        # Fill missing eps_diff with seasonal random-walk diff (EPS_q - EPS_{q-4}) strictly causally
        for idx in range(num_rows):
            if not np.isfinite(eps_diff[idx]) and idx >= 4 and np.isfinite(eps_actual[idx]) and np.isfinite(eps_actual[idx - 4]):
                eps_diff[idx] = eps_actual[idx] - eps_actual[idx - 4]
                if not np.isfinite(surprise_pct[idx]):
                    surprise_pct[idx] = float(
                        np.clip((eps_diff[idx] / max(abs(eps_actual[idx - 4]), 0.05)) * 100.0, -500.0, 500.0)
                    )

        # (1) Causal SUE: standardized unexpected earnings over trailing 8 quarters (including current)
        sue_scores = np.full(num_rows, np.nan, dtype=np.float64)
        for idx in range(num_rows):
            if not np.isfinite(eps_diff[idx]):
                continue
            window_start = max(0, idx - 7)
            hist_window = eps_diff[window_start : idx + 1]
            valid_hist = hist_window[np.isfinite(hist_window)]
            if len(valid_hist) >= 3:
                hist_std = float(np.std(valid_hist, ddof=1))
                sue_val = eps_diff[idx] / max(hist_std, 0.02)
            else:
                # Early warmup fallback using scaled surprise_pct
                sue_val = (surprise_pct[idx] / 10.0) if np.isfinite(surprise_pct[idx]) else 0.0
            sue_scores[idx] = float(np.clip(sue_val, -5.0, 5.0))

        # (2) Causal YoY EPS growth & YoY acceleration
        eps_yoy_growth = np.full(num_rows, np.nan, dtype=np.float64)
        for idx in range(4, num_rows):
            if np.isfinite(eps_actual[idx]) and np.isfinite(eps_actual[idx - 4]):
                base_mag = max(abs(eps_actual[idx - 4]), 0.10)
                eps_yoy_growth[idx] = float(np.clip((eps_actual[idx] - eps_actual[idx - 4]) / base_mag, -5.0, 5.0))

        eps_yoy_accel = np.full(num_rows, np.nan, dtype=np.float64)
        for idx in range(5, num_rows):
            if np.isfinite(eps_yoy_growth[idx]) and np.isfinite(eps_yoy_growth[idx - 1]):
                eps_yoy_accel[idx] = float(np.clip(eps_yoy_growth[idx] - eps_yoy_growth[idx - 1], -5.0, 5.0))

        # (3) Consecutive beat / miss streak (strictly causal)
        beat_streak = np.zeros(num_rows, dtype=np.float64)
        current_streak = 0
        for idx in range(num_rows):
            val = eps_diff[idx]
            if not np.isfinite(val):
                current_streak = 0
            elif val > 1e-4:
                current_streak = current_streak + 1 if current_streak > 0 else 1
            elif val < -1e-4:
                current_streak = current_streak - 1 if current_streak < 0 else -1
            else:
                current_streak = 0
            beat_streak[idx] = float(np.clip(current_streak, -8, 8))

        group["eps_surprise_diff"] = np.round(eps_diff, 5)
        group["eps_surprise_pct"] = np.round(surprise_pct, 4)
        group["sue_score"] = np.round(sue_scores, 4)
        group["eps_yoy_growth"] = np.round(eps_yoy_growth, 4)
        group["eps_yoy_accel"] = np.round(eps_yoy_accel, 4)
        group["beat_streak"] = beat_streak.astype(np.int32)
        enriched_groups.append(group)

    return pd.concat(enriched_groups, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch structured Earnings Surprise history for StockFormer")
    parser.add_argument("--tickers", help="Comma-separated ticker list (default: full panel.npz universe)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory")
    parser.add_argument("--limit", type=int, default=100, help="Max quarterly records per ticker from Yahoo (default: 100)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent download threads (default: 6)")
    parser.add_argument("--resume", action="store_true", default=True, help="Skip tickers already present in output CSV")
    parser.add_argument("--force", action="store_true", help="Re-fetch all tickers from scratch")
    parser.add_argument("--refresh-recent", action="store_true", help="Re-fetch tickers whose latest release is >90d old")
    parser.add_argument("--retry-fallback", action="store_true", help="Re-fetch tickers that only have local fallback rows")
    parser.add_argument("--proxy", help="Optional HTTP/HTTPS proxy URL (e.g. http://127.0.0.1:7890)")
    args = parser.parse_args()

    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "earnings_surprise_history.csv"
    raw_ckpt_path = out_dir / "earnings_surprise_raw_ckpt.csv"
    summary_path = out_dir / "summary.json"

    trading_dates = load_trading_calendar_dates()
    all_tickers = load_universe_tickers(explicit_tickers=args.tickers)
    print(f"[earnings-fetch] target tickers={len(all_tickers)} | trading_dates={len(trading_dates)}", flush=True)

    existing_df = pd.DataFrame()
    done_tickers: set[str] = set()
    resume_source = csv_path if csv_path.exists() else (raw_ckpt_path if raw_ckpt_path.exists() else None)
    if resume_source is not None and not args.force:
        existing_df = pd.read_csv(resume_source)
        if not existing_df.empty and "ticker" in existing_df.columns:
            existing_df["ticker"] = existing_df["ticker"].map(normalize_ticker_symbol)
            if args.refresh_recent:
                cutoff = (pd.Timestamp.today() - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
                latest_by_ticker = existing_df.groupby("ticker")["effective_date"].max()
                done_tickers = set(latest_by_ticker[latest_by_ticker >= cutoff].index)
            elif args.retry_fallback:
                yahoo_only = existing_df[existing_df["source"] == "yahoo_earnings"]
                done_tickers = set(yahoo_only["ticker"].unique())
            elif args.resume:
                done_tickers = set(existing_df["ticker"].unique())

    pending_tickers = [t for t in all_tickers if t not in done_tickers]
    print(f"[earnings-fetch] already cached={len(done_tickers)} | pending={len(pending_tickers)}", flush=True)

    start_time = time.time()
    fetched_rows: List[Dict[str, object]] = []
    empty_tickers: List[str] = []

    if pending_tickers:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            future_map = {
                pool.submit(fetch_single_ticker_yahoo, tk, trading_dates, args.limit): tk
                for tk in pending_tickers
            }
            for completed_idx, future in enumerate(concurrent.futures.as_completed(future_map), 1):
                ticker_symbol = future_map[future]
                try:
                    rows = future.result()
                    if rows:
                        fetched_rows.extend(rows)
                    else:
                        empty_tickers.append(ticker_symbol)
                except Exception as exc:  # noqa: BLE001
                    print(f"[earnings-fetch] error {ticker_symbol}: {exc}", flush=True)
                    empty_tickers.append(ticker_symbol)

                if completed_idx % 25 == 0 or completed_idx == len(pending_tickers):
                    elapsed = time.time() - start_time
                    print(
                        f"[earnings-fetch] {completed_idx}/{len(pending_tickers)} tickers | "
                        f"rows={len(fetched_rows)} empty={len(empty_tickers)} ({elapsed:.1f}s)",
                        flush=True,
                    )
                if completed_idx % 100 == 0 and fetched_rows:
                    partial_df = pd.DataFrame(fetched_rows)
                    ckpt_df = pd.concat([existing_df, partial_df], ignore_index=True) if not existing_df.empty else partial_df
                    ckpt_df.to_csv(raw_ckpt_path, index=False)

    # Local offline fallback for tickers that Yahoo could not serve (e.g. recently acquired/delisted)
    if empty_tickers:
        fallback_rows = load_fundamental_fallback_rows(empty_tickers, trading_dates)
        if fallback_rows:
            print(
                f"[earnings-fetch] supplemented {len(fallback_rows)} rows from local fundamental_data_full.csv "
                f"for {len({r['ticker'] for r in fallback_rows})}/{len(empty_tickers)} missing tickers",
                flush=True,
            )
            fetched_rows.extend(fallback_rows)

    new_df = pd.DataFrame(fetched_rows)
    if not existing_df.empty and not new_df.empty:
        # Place freshly fetched rows first so --refresh-recent updates supersede stale rows
        combined_df = pd.concat([new_df, existing_df], ignore_index=True)
    elif not new_df.empty:
        combined_df = new_df
    else:
        combined_df = existing_df

    if combined_df.empty:
        raise SystemExit("[earnings-fetch] no earnings records collected!")

    enriched_df = enrich_causal_surprise_metrics(combined_df)
    enriched_df.to_csv(csv_path, index=False)
    if raw_ckpt_path.exists():
        raw_ckpt_path.unlink(missing_ok=True)

    covered_tickers = int(enriched_df["ticker"].nunique())
    with_estimate = int(enriched_df["eps_estimate"].notna().sum())
    summary = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "csv_path": str(csv_path),
        "total_rows": int(len(enriched_df)),
        "covered_tickers": covered_tickers,
        "target_tickers": len(all_tickers),
        "coverage_pct": round(covered_tickers / max(len(all_tickers), 1) * 100.0, 2),
        "rows_with_consensus_estimate": with_estimate,
        "min_effective_date": str(enriched_df["effective_date"].min()),
        "max_effective_date": str(enriched_df["effective_date"].max()),
        "source_counts": {str(k): int(v) for k, v in enriched_df["source"].value_counts().items()},
        "elapsed_seconds": round(time.time() - start_time, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[earnings-fetch] DONE -> {csv_path}")
    for key, value in summary.items():
        print(f"  {key:<28}: {value}")


if __name__ == "__main__":
    main()
