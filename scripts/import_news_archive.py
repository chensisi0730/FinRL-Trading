#!/usr/bin/env python3
"""Import the downloaded FNSPID news archive into the StockFormer SQLite cache (灌库).

Reads the FNSPID CSV(s) that were downloaded to ``data/news_archive/fnspid/`` and
inserts the rows for the training panel universe into
``data/stock_former/news_sentiment_cache.sqlite`` so the regular LLM scorer
(``build_news_sentiment_features.py`` / ``QwenSentimentClient``) can pick them up.

Key guarantees:
- Ticker filter: default = the 499 StockFormer panel tickers (``panel.npz``).
- Time filter: default = panel date range; ``effective_date`` is computed with
  ``align_to_trading_date`` (16:00 ET close rule, post-close news rolls forward
  to the next trading session, zero look-ahead).
- Per-ticker-per-day cap (``--max-per-ticker-day``, default 2) to bound LLM
  scoring cost; 0 disables the cap.
- Dedupe via the existing ``make_article_id(ticker, title, pub_utc)`` hash and
  ``INSERT OR IGNORE`` so repeated runs are idempotent.
- ``--dry-run`` prints counts without writing to SQLite.

Notes:
- ``nasdaq_exteral_data.csv`` (22 GB, full text + Lsa_summary) is a superset of
  ``All_external.csv`` by ``(ticker, date, normalized headline)``; importing the
  nasdaq file alone covers both.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.stock_former.llm_sentiment import (  # noqa: E402
    NewsSentimentCache,
    align_to_trading_date,
    make_article_id,
    norm_ticker,
)

DEFAULT_CSV = "data/news_archive/fnspid/Stock_news/nasdaq_exteral_data.csv"
DEFAULT_DATA_DIR = "data/stock_former"
SUMMARY_COLUMNS = ["Lsa_summary", "Luhn_summary", "Textrank_summary", "Lexrank_summary"]
USECOLS = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher"] + SUMMARY_COLUMNS


def _load_panel(data_dir: Path):
    z = np.load(data_dir / "panel.npz", allow_pickle=True)
    dates = [str(d)[:10] for d in z["dates"]]
    tickers = {norm_ticker(t) for t in z["tickers"]}
    return dates, tickers


def _load_sp500_tickers() -> set[str]:
    p = Path("data/sp500_historical_constituents.csv")
    if not p.exists():
        return set()
    df = pd.read_csv(p)
    out = set()
    for s in df["tickers"].astype(str):
        for t in s.split(","):
            t = t.strip()
            if t:
                out.add(norm_ticker(t))
    return out


def make_exact_article_id(ticker: str, title: str, pub_utc, url: str = "") -> str:
    """Exact per-article deterministic ID without weekly/headline deduplication."""
    raw = f"{norm_ticker(ticker)}|{pub_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}|{url.strip()}|{title.strip()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def import_csv(
    csv_paths,
    data_dir: Path,
    db_path: Path,
    universe: str = "panel",
    start: str | None = None,
    end: str | None = None,
    max_per_ticker_day: int = 2,
    summary_chars: int = 600,
    chunksize: int = 200000,
    dry_run: bool = False,
    source: str = "fnspid",
    no_dedupe: bool = False,
):
    panel_dates, panel_tickers = _load_panel(data_dir)
    universe_tickers = set(panel_tickers)
    if universe == "sp500":
        universe_tickers = universe_tickers | _load_sp500_tickers()
    elif universe == "all":
        universe_tickers = None

    panel_start = ("1999-01-01" if universe == "all" else panel_dates[0]) if start is None else start
    panel_end = panel_dates[-1] if end is None else end

    cache = None if dry_run else NewsSentimentCache(db_path)
    day_counts: dict[tuple[str, str], int] = defaultdict(int)
    stats = dict(
        rows_scanned=0, rows_in_universe=0, rows_out_of_range=0,
        rows_skipped_cap=0, rows_deduped=0, rows_inserted=0,
        unique_tickers=set(), date_min=None, date_max=None,
    )
    t0 = time.time()

    for csv_path in csv_paths:
        csv_path = Path(csv_path)
        if not csv_path.exists():
            print(f"[import] missing csv: {csv_path}", flush=True)
            continue
        print(f"[import] reading {csv_path} ...", flush=True)
        for ch in pd.read_csv(csv_path, usecols=USECOLS, chunksize=chunksize, low_memory=False):
            stats["rows_scanned"] += len(ch)
            sym = ch["Stock_symbol"].fillna("").astype(str).str.strip().str.upper().str.replace("-", ".").str.replace("/", ".")
            valid_sym = sym.ne("") & ~sym.isin({"NAN", "NONE", "NULL"})
            if universe_tickers is not None:
                m = valid_sym & sym.isin(universe_tickers)
            else:
                m = valid_sym
            ch = ch[m].copy()
            sym = sym[m]
            if not len(ch):
                continue

            dt = pd.to_datetime(ch["Date"], utc=True, errors="coerce")
            title = ch["Article_title"].astype(str).str.strip()
            keep = dt.notna() & title.ne("") & title.str.lower().ne("nan")
            ch = ch[keep].copy()
            sym = sym[keep]
            dt = dt[keep]
            title = title[keep]
            if not len(ch):
                continue

            summary = ch[SUMMARY_COLUMNS[0]].astype("string")
            for c in SUMMARY_COLUMNS[1:]:
                summary = summary.fillna(ch[c].astype("string"))
            summary = summary.fillna("").astype(str).str.strip().str.slice(0, summary_chars)
            url = ch["Url"].astype("string").fillna("").astype(str)
            publisher = ch["Publisher"].astype("string").fillna("").astype(str)

            # Strip the trailing " UTC" before making a datetime object.
            pub_list = dt.dt.tz_convert("UTC").tolist()
            tick_list = sym.tolist()
            title_list = title.tolist()
            sum_list = summary.tolist()
            url_list = url.tolist()
            pub_list_raw = publisher.tolist()

            batch = []
            for i in range(len(ch)):
                pub_utc = pub_list[i].to_pydatetime()
                ticker = norm_ticker(tick_list[i])
                if not ticker:
                    continue
                eff = align_to_trading_date(pub_utc, panel_dates)
                if eff < panel_start or eff > panel_end:
                    stats["rows_out_of_range"] += 1
                    continue
                stats["rows_in_universe"] += 1
                key = (ticker, eff)
                if max_per_ticker_day and day_counts[key] >= max_per_ticker_day:
                    stats["rows_skipped_cap"] += 1
                    continue
                aid = (
                    make_exact_article_id(ticker, title_list[i], pub_utc, url_list[i])
                    if no_dedupe
                    else make_article_id(ticker, title_list[i], pub_utc)
                )
                day_counts[key] += 1
                stats["unique_tickers"].add(ticker)
                d = eff
                if stats["date_min"] is None or d < stats["date_min"]:
                    stats["date_min"] = d
                if stats["date_max"] is None or d > stats["date_max"]:
                    stats["date_max"] = d
                batch.append({
                    "article_id": aid,
                    "ticker": ticker,
                    "published_utc": pub_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "effective_date": eff,
                    "source": source,
                    "publisher": pub_list_raw[i],
                    "title": title_list[i],
                    "summary": sum_list[i],
                    "url": url_list[i],
                })
                if not dry_run and len(batch) >= 10000:
                    stats["rows_inserted"] += cache.upsert_raw_articles(batch)
                    batch = []
            if not dry_run and batch:
                stats["rows_inserted"] += cache.upsert_raw_articles(batch)
            elapsed = time.time() - t0
            print(
                f"[import] scanned {stats['rows_scanned']:,} | in-universe {stats['rows_in_universe']:,} | "
                f"inserted {stats['rows_inserted']:,} | {elapsed:.1f}s",
                flush=True,
            )

    if not dry_run:
        stats["rows_deduped"] = max(
            0,
            stats["rows_in_universe"] - stats["rows_skipped_cap"] - stats["rows_inserted"],
        )
    stats["unique_tickers"] = len(stats["unique_tickers"])
    stats["elapsed_s"] = round(time.time() - t0, 1)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Import FNSPID news archive into sqlite cache")
    ap.add_argument("--csv", action="append", default=None,
                    help="CSV path(s); default = nasdaq_exteral_data.csv (superset, has Lsa_summary)")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--db", default=None, help="sqlite path (default: <data-dir>/news_sentiment_cache.sqlite)")
    ap.add_argument("--universe", choices=["panel", "sp500", "all"], default="panel")
    ap.add_argument("--start", default=None, help="effective_date >= start")
    ap.add_argument("--end", default=None, help="effective_date <= end")
    ap.add_argument("--max-per-ticker-day", type=int, default=2,
                    help="cap articles per (ticker, effective_date); 0 = no cap (default: 2)")
    ap.add_argument("--summary-chars", type=int, default=600)
    ap.add_argument("--chunksize", type=int, default=200000)
    ap.add_argument("--no-dedupe", action="store_true",
                    help="disable weekly/headline dedupe (keep every article using exact timestamp+url hash)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    csvs = args.csv or [DEFAULT_CSV]
    data_dir = Path(args.data_dir)
    db_path = Path(args.db) if args.db else data_dir / "news_sentiment_cache.sqlite"
    stats = import_csv(
        csv_paths=csvs,
        data_dir=data_dir,
        db_path=db_path,
        universe=args.universe,
        start=args.start,
        end=args.end,
        max_per_ticker_day=args.max_per_ticker_day,
        summary_chars=args.summary_chars,
        chunksize=args.chunksize,
        dry_run=args.dry_run,
        no_dedupe=args.no_dedupe,
    )
    print("\n=== import summary ===")
    for k, v in stats.items():
        print(f"  {k:<20}: {v}")


if __name__ == "__main__":
    main()
