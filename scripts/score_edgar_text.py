#!/usr/bin/env python3
"""Batch-score unscored SEC EDGAR 8-K/6-K announcements in the SQLite cache with the LLM.

Enhancements:
- Enables ``sec_filing_mode=True`` by default so ``clean_sec_filing_summary`` strips
  repetitive SEC cover-page boilerplate (Washington D.C. header, Form 20-F/40-F checkboxes)
  and feeds up to 700 characters of substantive filing body text into the SEC-specific
  compact prompt (``SEC_COMPACT_BATCH_SYSTEM_PROMPT``).
- Optional targeted re-scoring flags (for upgrading legacy rows when the local LLM is idle):
  - ``--mark-rescore-zero``: reset previously LLM-scored ``0.0 / general`` rows that have
    filing body text (previously truncated inside SEC cover boilerplate) so they are re-scored.
  - ``--mark-rule-with-body``: reset rule-scored rows (``edgar_8k_items_rule_v1``) that
    already have fetched body text (``正文摘要：``) so the LLM can score their actual text.
- Strictly resumable: persists after every chunk; supports ``--dry-run`` to inspect counts
  without modifying SQLite or invoking the LLM.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.stock_former.llm_sentiment import LLMConfig, NewsSentimentCache, QwenSentimentClient  # noqa: E402


def _reset_rows_for_rescoring(
    db_path: str | Path,
    source: str,
    mark_rescore_zero: bool,
    mark_rule_with_body: bool,
    dry_run: bool,
) -> int:
    """Optionally clear sentiment_score on legacy boilerplate-truncated or rule-scored body rows."""
    if not mark_rescore_zero and not mark_rule_with_body:
        return 0

    conditions = []
    if mark_rescore_zero:
        conditions.append(
            "(model IS NOT NULL AND model != 'edgar_8k_items_rule_v1' "
            "AND sentiment_score = 0.0 AND event_tag = 'general' AND summary LIKE '%正文摘要：%')"
        )
    if mark_rule_with_body:
        conditions.append("(model = 'edgar_8k_items_rule_v1' AND summary LIKE '%正文摘要：%')")

    where_sql = f"source = ? AND ({' OR '.join(conditions)})"
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        matched = int(conn.execute(f"SELECT COUNT(*) FROM articles WHERE {where_sql}", (source,)).fetchone()[0])
        if dry_run:
            print(f"[score-edgar] dry-run: would reset {matched:,} rows for SEC re-scoring", flush=True)
            return matched
        if matched > 0:
            conn.execute(
                f"""
                UPDATE articles
                   SET sentiment_score = NULL,
                       confidence = NULL,
                       severe_negative = 0,
                       severe_positive = 0,
                       scored_at = NULL
                 WHERE {where_sql}
                """,
                (source,),
            )
            conn.commit()
            print(f"[score-edgar] reset {matched:,} rows to unscored for SEC body re-scoring", flush=True)
        return matched
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM score unscored SEC EDGAR 8-K/6-K texts")
    parser.add_argument("--db", default="data/stock_former/news_sentiment_cache.sqlite", help="SQLite cache path")
    parser.add_argument("--source", default="sec_edgar_8k", help="Source filter (default: sec_edgar_8k)")
    parser.add_argument("--batch-size", type=int, default=12, help="Filings packed per LLM prompt (default: 12)")
    parser.add_argument("--llm-workers", type=int, default=2, help="Concurrent LLM request workers (default: 2)")
    parser.add_argument("--timeout", type=int, default=120, help="Per-request timeout seconds (default: 120)")
    parser.add_argument("--verbose-json", action="store_true", help="Use verbose JSON with Chinese reason (slower)")
    parser.add_argument("--limit", type=int, default=None, help="Optional max filings to score in this run")
    parser.add_argument(
        "--mark-rescore-zero",
        action="store_true",
        help="Reset legacy LLM 0.0/general rows with body text (previously hit cover boilerplate) for re-scoring",
    )
    parser.add_argument(
        "--mark-rule-with-body",
        action="store_true",
        help="Reset rule-scored SEC rows that already have body text for LLM scoring",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print target counts without writing DB or calling LLM")
    parser.add_argument("--rebuild-features", action="store_true", help="Rebuild sec_event_features.npz & news_features.npz after scoring")
    args = parser.parse_args()

    _reset_rows_for_rescoring(
        db_path=args.db,
        source=args.source,
        mark_rescore_zero=bool(args.mark_rescore_zero),
        mark_rule_with_body=bool(args.mark_rule_with_body),
        dry_run=bool(args.dry_run),
    )

    default_cfg = LLMConfig()
    llm_config = LLMConfig(
        base_url=default_cfg.base_url,
        api_key=default_cfg.api_key,
        model=default_cfg.model,
        timeout=max(30, int(args.timeout)),
        batch_size=max(1, int(args.batch_size)),
        max_workers=max(1, int(args.llm_workers)),
        compact_output=not bool(args.verbose_json),
        sec_filing_mode=True,
    )
    cache = NewsSentimentCache(args.db)
    pending_count = cache.count_unscored(source=args.source)
    target_count = min(pending_count, int(args.limit)) if args.limit is not None else pending_count
    print(
        f"[score-edgar] source={args.source} | pending={pending_count:,} (target={target_count:,}) | "
        f"model={llm_config.model} @ {llm_config.base_url} | "
        f"batch={llm_config.batch_size} workers={llm_config.max_workers} "
        f"compact={llm_config.compact_output} sec_mode={llm_config.sec_filing_mode}",
        flush=True,
    )
    if args.dry_run:
        return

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
        import numpy as np
        from src.stock_former.config import SFConfig
        from src.stock_former.news_features import build_news_features_for_panel
        from src.stock_former.sec_event_features import build_sec_event_cache_for_panel

        sf_config = SFConfig()
        panel_path = Path(sf_config.data_dir) / "panel.npz"
        if panel_path.exists():
            panel_archive = np.load(panel_path, allow_pickle=False)
            build_sec_event_cache_for_panel(
                panel_dates=panel_archive["dates"],
                panel_tickers=panel_archive["tickers"],
                cache_path=Path(sf_config.sec_event_cache_path),
                sqlite_path=Path(args.db),
            )
        build_news_features_for_panel(sf_config, db_path=args.db)
        print("[score-edgar] rebuilt sec_event_features.npz and news_features.npz successfully.", flush=True)


if __name__ == "__main__":
    main()
