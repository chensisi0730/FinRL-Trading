#!/usr/bin/env python3
"""Batch news collection, qwen3.8 sentiment scoring, and RTX 5090 GPU feature tensor builder.

Examples:
  # 1) Score recent 30 days of news for Top-40 StockFormer candidates + build GPU tensor:
  /home/css/miniconda3/bin/python3 scripts/build_news_sentiment_features.py --from-weights --days 30

  # 2) Backfill historical news across full S&P 500 panel for 2024-2026 and merge into panel.npz:
  /home/css/miniconda3/bin/python3 scripts/build_news_sentiment_features.py \
      --start 2024-01-01 --end 2026-12-09 --llm-workers 6 --batch-size 15 --merge-panel

  # 3) Rebuild GPU feature tensor directly from existing SQLite cache (no network calls):
  /home/css/miniconda3/bin/python3 scripts/build_news_sentiment_features.py --skip-fetch --skip-score
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.stock_former.llm_sentiment import (  # noqa: E402
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMConfig,
    norm_ticker,
)
from src.stock_former.news_features import run_news_feature_pipeline  # noqa: E402


def _resolve_tickers(args) -> Optional[List[str]]:
    if args.tickers:
        return [norm_ticker(t) for t in args.tickers.split(",") if t.strip()]
    if args.from_weights:
        w_path = Path(args.data_dir) / "weights_latest.json"
        if not w_path.exists():
            raise SystemExit(f"{w_path} not found; pass --tickers or run StockFormer signal first.")
        sig = json.loads(w_path.read_text())
        cands = list(sig.get("weights", {}).keys()) + list(sig.get("scores_top", {}).keys())
        seen = []
        for c in cands:
            nt = norm_ticker(c)
            if nt not in seen:
                seen.append(nt)
        return seen
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="RTX 5090 + qwen3.8 batch news sentiment feature builder")
    ap.add_argument("--data-dir", default="data/stock_former", help="StockFormer data directory")
    ap.add_argument("--tickers", help="Comma-separated tickers (omit for full panel universe)")
    ap.add_argument(
        "--from-weights",
        action="store_true",
        help="Use holdings + top-40 candidates from data/stock_former/weights_latest.json",
    )
    ap.add_argument("--start", help="Start date YYYY-MM-DD")
    ap.add_argument("--end", help="End date YYYY-MM-DD")
    ap.add_argument("--days", type=int, default=30, help="Lookback days when --start is omitted (default: 30)")
    ap.add_argument("--recent-hours", type=int, help="Fast live fetch mode using past N hours (Yahoo+Google+FMP)")
    ap.add_argument("--window-days", type=int, default=60, help="Historical RSS slice window in days")
    ap.add_argument("--fetch-workers", type=int, default=8, help="Concurrent news download threads")

    # LLM configuration (defaults to user's local qwen3.8 endpoint)
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", DEFAULT_API_KEY))
    ap.add_argument("--model", default=os.getenv("OPENAI_MODEL", DEFAULT_MODEL))
    ap.add_argument("--batch-size", type=int, default=12, help="Articles packed per LLM request")
    ap.add_argument("--llm-workers", type=int, default=4, help="Concurrent LLM scoring threads")
    ap.add_argument("--timeout", type=int, default=45, help="HTTP timeout per LLM call (seconds)")
    ap.add_argument("--score-limit", type=int, help="Cap max unscored articles to score in this run")

    # Execution switches
    ap.add_argument("--skip-fetch", action="store_true", help="Use cached raw articles without downloading")
    ap.add_argument("--skip-score", action="store_true", help="Skip LLM scoring and only build GPU tensor")
    ap.add_argument("--merge-panel", action="store_true", help="Merge emotion features into panel.npz")
    ap.add_argument(
        "--dsa-only",
        action="store_true",
        help="When --merge-panel is set, only merge the 7 100%% full-history DSA emotion factors (F+4, M+3)",
    )
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    if args.device == "cuda" and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"[GPU] {name} ({mem:.1f} GiB) | LLM: {args.model} @ {args.base_url}", flush=True)
    else:
        print(f"[CPU fallback] LLM: {args.model} @ {args.base_url}", flush=True)

    tickers = _resolve_tickers(args)
    end_date = args.end or pd.Timestamp.today().strftime("%Y-%m-%d")
    start_date = args.start or (pd.Timestamp(end_date) - pd.Timedelta(days=max(1, args.days))).strftime("%Y-%m-%d")

    llm_cfg = LLMConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        timeout=args.timeout,
        batch_size=args.batch_size,
        max_workers=args.llm_workers,
    )

    stats = run_news_feature_pipeline(
        data_dir=args.data_dir,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        recent_hours=args.recent_hours,
        window_days=args.window_days,
        fetch_workers=args.fetch_workers,
        skip_fetch=args.skip_fetch,
        skip_score=args.skip_score,
        merge_panel=args.merge_panel,
        dsa_only=args.dsa_only,
        device=args.device,
        llm_cfg=llm_cfg,
        score_limit=args.score_limit,
    )
    print("\n=== News Sentiment Feature Build Summary ===")
    for k, v in stats.items():
        print(f"  {k:<22}: {v}")


if __name__ == "__main__":
    main()
