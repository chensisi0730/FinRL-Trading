#!/usr/bin/env python3
"""Batch-score unscored SEC EDGAR 8-K/6-K announcements in the SQLite cache with the LLM.

The corpus text was back-filled by ``fetch_edgar_8k.py --text-only --mark-unscored``
(score/event_tag cleared for neutral rule-scored rows). This script fills those
``sentiment_score IS NULL`` rows using the OpenAI-compatible endpoint configured in
``.env`` (OPENAI_BASE_URL / OPENAI_MODEL / OPENAI_API_KEY).

Notes:
- Only ``source='sec_edgar_8k'`` rows are selected (the cache also holds FNSPID news,
  which must not be swept into EDGAR scoring by accident).
- ``llm_sentiment._score_one_chunk`` strips the ``正文摘要：`` metadata prefix so the
  model sees the actual filing body text instead of the item-description header.
- Compact JSON mode is enabled by default for higher local-LLM throughput and fewer
  read timeouts (pass ``--verbose-json`` to restore verbose Chinese reasons).
- ``score_cached_unscored`` persists after every chunk, so the job is resumable:
  just re-run the same command and it continues from the remaining NULL rows.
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
    parser = argparse.ArgumentParser(description="LLM score unscored SEC EDGAR 8-K/6-K texts")
    parser.add_argument("--db", default="data/stock_former/news_sentiment_cache.sqlite", help="SQLite cache path")
    parser.add_argument("--source", default="sec_edgar_8k", help="Source filter (default: sec_edgar_8k)")
    parser.add_argument("--batch-size", type=int, default=16, help="Filings packed per LLM prompt (default: 16)")
    parser.add_argument("--llm-workers", type=int, default=2, help="Concurrent LLM request workers (default: 2)")
    parser.add_argument("--timeout", type=int, default=120, help="Per-request timeout seconds (default: 120)")
    parser.add_argument("--verbose-json", action="store_true", help="Use verbose JSON with Chinese reason (slower)")
    parser.add_argument("--limit", type=int, default=None, help="Optional max filings to score in this run")
    parser.add_argument("--rebuild-features", action="store_true", help="Rebuild news_features.npz after scoring")
    args = parser.parse_args()

    default_cfg = LLMConfig()
    llm_config = LLMConfig(
        base_url=default_cfg.base_url,
        api_key=default_cfg.api_key,
        model=default_cfg.model,
        timeout=max(30, int(args.timeout)),
        batch_size=max(1, int(args.batch_size)),
        max_workers=max(1, int(args.llm_workers)),
        compact_output=not bool(args.verbose_json),
    )
    cache = NewsSentimentCache(args.db)
    pending_count = cache.count_unscored(source=args.source)
    target_count = min(pending_count, int(args.limit)) if args.limit is not None else pending_count
    print(
        f"[score-edgar] source={args.source} | pending={pending_count:,} (target={target_count:,}) | "
        f"model={llm_config.model} @ {llm_config.base_url} | "
        f"batch={llm_config.batch_size} workers={llm_config.max_workers} compact={llm_config.compact_output}",
        flush=True,
    )
    if target_count <= 0:
        print("[score-edgar] Nothing to score.", flush=True)
    else:
        client = QwenSentimentClient(llm_config)
        start_time = time.time()
        scored_total = client.score_cached_unscored(cache, source=args.source, limit=args.limit)
        elapsed_seconds = max(time.time() - start_time, 1e-3)
        print(
            f"[score-edgar] done: scored {scored_total:,} in {elapsed_seconds / 60.0:.1f} min "
            f"({scored_total / elapsed_seconds:.2f} art/s)",
            flush=True,
        )

    if args.rebuild_features:
        from src.stock_former.config import SFConfig
        from src.stock_former.news_features import build_news_features_for_panel

        sf_config = SFConfig()
        build_news_features_for_panel(sf_config, db_path=args.db)
        print("[score-edgar] rebuilt news_features.npz successfully.", flush=True)


if __name__ == "__main__":
    main()
