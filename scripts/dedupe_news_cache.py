#!/usr/bin/env python3
"""Deduplicate redundant news articles in StockFormer's SQLite sentiment cache.

Removes duplicate rows sharing the same ``(source, ticker, effective_date, title)``
key (e.g. caused by importing FNSPID once with weekly headline hashing and once
with ``--no-dedupe`` exact hashing).

Retention priority inside each duplicate group:
1. Already LLM-scored rows (``sentiment_score IS NOT NULL``) are ALWAYS kept first.
2. Longer article summary (``LENGTH(COALESCE(summary, '')) DESC``).
3. Earliest inserted row (``rowid ASC``).
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path


def deduplicate_articles(
    database_path: Path,
    source_filter: str = "fnspid",
    delete_batch_size: int = 50000,
    dry_run: bool = False,
    run_vacuum: bool = False,
) -> dict[str, int | float]:
    """Identify and delete duplicate rows for a given source while preserving scored entries."""
    if not database_path.exists():
        raise FileNotFoundError(f"SQLite cache not found: {database_path}")

    start_time = time.time()
    connection = sqlite3.connect(str(database_path), timeout=60.0)
    try:
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute("PRAGMA synchronous=NORMAL;")
        connection.execute("PRAGMA temp_store=FILE;")

        cursor = connection.cursor()
        before_total, before_scored = cursor.execute(
            """
            SELECT COUNT(*),
                   SUM(CASE WHEN sentiment_score IS NOT NULL THEN 1 ELSE 0 END)
              FROM articles
             WHERE source = ?
            """,
            (source_filter,),
        ).fetchone()
        before_total = int(before_total or 0)
        before_scored = int(before_scored or 0)

        print(
            f"[dedupe] source={source_filter} | before_total={before_total:,} | "
            f"before_scored={before_scored:,} | scanning duplicates...",
            flush=True,
        )

        cursor.execute("DROP TABLE IF EXISTS temp.duplicate_article_rowids")
        cursor.execute(
            """
            CREATE TEMP TABLE duplicate_article_rowids AS
            SELECT row_id, is_scored
              FROM (
                    SELECT rowid AS row_id,
                           CASE WHEN sentiment_score IS NOT NULL THEN 1 ELSE 0 END AS is_scored,
                           ROW_NUMBER() OVER (
                               PARTITION BY source, ticker, effective_date, title
                               ORDER BY CASE WHEN sentiment_score IS NOT NULL THEN 0 ELSE 1 END,
                                        LENGTH(COALESCE(summary, '')) DESC,
                                        rowid ASC
                           ) AS duplicate_rank
                      FROM articles
                     WHERE source = ?
                   )
             WHERE duplicate_rank > 1
            """,
            (source_filter,),
        )
        duplicate_total, duplicate_scored = cursor.execute(
            "SELECT COUNT(*), COALESCE(SUM(is_scored), 0) FROM temp.duplicate_article_rowids"
        ).fetchone()
        duplicate_total = int(duplicate_total or 0)
        duplicate_scored = int(duplicate_scored or 0)

        print(
            f"[dedupe] found duplicate_rows={duplicate_total:,} "
            f"(of which both-scored redundant={duplicate_scored:,}) | "
            f"expected_remaining={before_total - duplicate_total:,}",
            flush=True,
        )

        deleted_total = 0
        if not dry_run and duplicate_total > 0:
            cursor.execute("CREATE INDEX temp.idx_dup_row_id ON duplicate_article_rowids(row_id)")
            last_row_id = -1
            while True:
                batch_bounds = cursor.execute(
                    """
                    SELECT COUNT(*), MAX(row_id)
                      FROM (
                            SELECT row_id
                              FROM temp.duplicate_article_rowids
                             WHERE row_id > ?
                             ORDER BY row_id ASC
                             LIMIT ?
                           )
                    """,
                    (last_row_id, int(delete_batch_size)),
                ).fetchone()
                batch_count = int(batch_bounds[0] or 0)
                if batch_count == 0:
                    break
                max_row_id = int(batch_bounds[1])
                cursor.execute(
                    """
                    DELETE FROM articles
                     WHERE rowid IN (
                           SELECT row_id
                             FROM temp.duplicate_article_rowids
                            WHERE row_id > ? AND row_id <= ?
                           )
                    """,
                    (last_row_id, max_row_id),
                )
                connection.commit()
                deleted_total += batch_count
                last_row_id = max_row_id
                print(
                    f"[dedupe] deleted {deleted_total:,}/{duplicate_total:,} "
                    f"({deleted_total / max(duplicate_total, 1) * 100:.1f}%)",
                    flush=True,
                )

            if run_vacuum:
                print("[dedupe] running VACUUM to reclaim disk space...", flush=True)
                connection.execute("VACUUM;")

        after_total, after_scored = cursor.execute(
            """
            SELECT COUNT(*),
                   SUM(CASE WHEN sentiment_score IS NOT NULL THEN 1 ELSE 0 END)
              FROM articles
             WHERE source = ?
            """,
            (source_filter,),
        ).fetchone()
        after_total = int(after_total or 0)
        after_scored = int(after_scored or 0)

        elapsed_seconds = round(time.time() - start_time, 1)
        summary: dict[str, int | float] = {
            "before_total": before_total,
            "before_scored": before_scored,
            "duplicate_found": duplicate_total,
            "duplicate_both_scored": duplicate_scored,
            "deleted_rows": deleted_total,
            "after_total": after_total,
            "after_scored": after_scored,
            "elapsed_seconds": elapsed_seconds,
        }
        return summary
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate redundant news articles in SQLite cache")
    parser.add_argument(
        "--db",
        default="data/stock_former/news_sentiment_cache.sqlite",
        help="Path to SQLite news sentiment cache",
    )
    parser.add_argument(
        "--source",
        default="fnspid",
        help="Article source to deduplicate (default: fnspid)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50000,
        help="Rows deleted per transaction batch (default: 50000)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only count duplicate rows without deleting",
    )
    parser.add_argument(
        "--vacuum",
        action="store_true",
        help="Run SQLite VACUUM after deletion to shrink file size on disk",
    )
    args = parser.parse_args()

    result = deduplicate_articles(
        database_path=Path(args.db),
        source_filter=args.source,
        delete_batch_size=max(1000, int(args.batch_size)),
        dry_run=bool(args.dry_run),
        run_vacuum=bool(args.vacuum),
    )
    print("\n=== deduplication summary ===")
    for key_name, value in result.items():
        print(f"  {key_name:<24}: {value}")


if __name__ == "__main__":
    main()
