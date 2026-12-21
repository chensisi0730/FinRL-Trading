#!/usr/bin/env python3
"""Batch-score ingested FNSPID news articles in SQLite cache using the local OpenAI-compatible LLM in `.env`.

Features:
- Automatically reads `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY`, `OPENAI_REQUEST_TIMEOUT`
  from repository `.env` and bypasses system HTTP proxy for private LAN / localhost endpoints.
- Uses compact JSON scoring (`--compact`, enabled by default) + bounded concurrent workers
  (`--batch-size 24 --llm-workers 4`) to maximize local LLM throughput (~2.2x over verbose JSON).
- Strictly resumable: persists scores to SQLite after every chunk, ordered newest-first
  (`effective_date DESC`) so the most recent out-of-sample years (2023 -> 2015) finish first.
- Optionally rebuilds `data/stock_former/news_features.npz` (`--rebuild-features`) upon completion.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.stock_former.llm_sentiment import LLMConfig, NewsSentimentCache, QwenSentimentClient  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Score FNSPID news in SQLite using local LLM from .env")
    parser.add_argument("--db", default="data/stock_former/news_sentiment_cache.sqlite", help="SQLite cache path")
    parser.add_argument("--source", default="fnspid", help="Article source filter (default: fnspid)")
    parser.add_argument("--start-date", default=None, help="Optional earliest effective_date YYYY-MM-DD")
    parser.add_argument("--end-date", default=None, help="Optional latest effective_date YYYY-MM-DD")
    parser.add_argument("--batch-size", type=int, default=24, help="Articles packed per LLM prompt (default: 24)")
    parser.add_argument("--llm-workers", type=int, default=4, help="Concurrent LLM request workers (default: 4)")
    parser.add_argument("--timeout", type=int, default=None, help="Per-request timeout seconds (default from .env)")
    parser.add_argument("--verbose-json", action="store_true", help="Use verbose JSON with Chinese reason (slower)")
    parser.add_argument("--limit", type=int, default=None, help="Optional max articles to score in this run")
    parser.add_argument("--rebuild-features", action="store_true", help="Rebuild news_features.npz after scoring")
    args = parser.parse_args()

    default_cfg = LLMConfig()
    timeout_sec = int(args.timeout) if args.timeout is not None else max(int(default_cfg.timeout), 120)
    llm_cfg = LLMConfig(
        base_url=default_cfg.base_url,
        api_key=default_cfg.api_key,
        model=default_cfg.model,
        timeout=timeout_sec,
        batch_size=max(1, int(args.batch_size)),
        max_workers=max(1, int(args.llm_workers)),
        compact_output=not bool(args.verbose_json),
    )

    cache = NewsSentimentCache(args.db)
    pending_count = cache.count_unscored(
        start_date=args.start_date,
        end_date=args.end_date,
        source=args.source,
    )
    target_count = min(pending_count, int(args.limit)) if args.limit is not None else pending_count
    print(
        f"[score-fnspid] source={args.source} | pending={pending_count:,} (target={target_count:,}) | "
        f"model={llm_cfg.model} @ {llm_cfg.base_url} | "
        f"batch={llm_cfg.batch_size} workers={llm_cfg.max_workers} compact={llm_cfg.compact_output}",
        flush=True,
    )
    if target_count <= 0:
        print("[score-fnspid] Nothing to score.", flush=True)
    else:
        client = QwenSentimentClient(llm_cfg)
        start_time = time.time()
        scored_total = client.score_cached_unscored(
            cache=cache,
            start_date=args.start_date,
            end_date=args.end_date,
            limit=args.limit,
            source=args.source,
        )
        elapsed = max(time.time() - start_time, 1e-3)
        print(
            f"[score-fnspid] completed: scored {scored_total:,} articles in {elapsed / 60.0:.1f} min "
            f"({scored_total / elapsed:.2f} art/s)",
            flush=True,
        )

    if args.rebuild_features:
        from src.stock_former.config import SFConfig
        from src.stock_former.news_features import build_news_features_for_panel

        sf_cfg = SFConfig()
        build_news_features_for_panel(sf_cfg, db_path=args.db)
        print("[score-fnspid] rebuilt news_features.npz successfully.", flush=True)


if __name__ == "__main__":
    main()
