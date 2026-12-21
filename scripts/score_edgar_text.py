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
- ``score_cached_unscored`` persists after every chunk, so the job is resumable:
  just re-run the same command and it continues from the remaining NULL rows.
- Single worker is the fastest mode against this endpoint (concurrency degrades it).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.stock_former.llm_sentiment import LLMConfig, NewsSentimentCache, QwenSentimentClient  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM score unscored SEC EDGAR 8-K/6-K texts")
    ap.add_argument("--db", default="data/stock_former/news_sentiment_cache.sqlite")
    ap.add_argument("--source", default="sec_edgar_8k")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--llm-workers", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = LLMConfig(batch_size=args.batch_size, max_workers=args.llm_workers, timeout=args.timeout)
    cache = NewsSentimentCache(args.db)
    pending_count = cache.count_unscored(source=args.source)
    target_count = min(pending_count, int(args.limit)) if args.limit is not None else pending_count
    print(
        f"[score-edgar] pending unscored={pending_count:,} (target={target_count:,}) | LLM {cfg.model} @ {cfg.base_url}",
        flush=True,
    )
    if target_count <= 0:
        return

    client = QwenSentimentClient(cfg)
    t0 = time.time()
    scored = client.score_cached_unscored(cache, source=args.source, limit=args.limit)
    elapsed = max(time.time() - t0, 1e-3)
    print(f"[score-edgar] done: scored {scored} in {elapsed:.0f}s ({scored / elapsed:.2f} art/s)", flush=True)


if __name__ == "__main__":
    main()
