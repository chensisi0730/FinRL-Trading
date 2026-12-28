"""OpenAI-compatible local LLM (qwen3.8) news collector, cache, and batch sentiment scorer.

Key guarantees:
1. Strict US market close alignment (16:00 America/New_York): post-close and weekend/holiday
   news rolls forward to the NEXT trading day to eliminate look-ahead bias.
2. Multi-source free + paid news retrieval: Yahoo Finance JSON/RSS, Google News RSS
   (including historical ``after:/before:`` windows), FMP (if ``FMP_API_KEY`` is set),
   and existing ``finrl_trading.db`` SQLite ``news_articles`` records.
3. Persistent SQLite cache (``data/stock_former/news_sentiment_cache.sqlite``) with headline
   deduplication and multi-article packed JSON prompts against ``qwen3.8`` (thinking disabled
   for low-latency structured output).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import email.utils
import hashlib
import html
import ipaddress
import json
import logging
import os
import re
import sqlite3
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()  # 读取仓库根目录 .env，取得 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL

logger = logging.getLogger(__name__)

NY_TZ = ZoneInfo("America/New_York")
DEFAULT_BASE_URL = "https://cline.ssdsadasfdasf.xyz/v1"
DEFAULT_API_KEY = ""  # 由 .env 的 OPENAI_API_KEY 提供，禁止硬编码密钥
DEFAULT_MODEL = "qwen3.8"

# 宏观/大盘综述标题识别：这类新闻只是把指数或板块行情挂到个股代码上，
# 不能把指数级波动当成单只股票的重度事件；同时显式豁免"超/不及华尔街预期"与"纳入/剔除标普500"等真个股事件。
MACRO_HEADLINE_EXEMPT_PATTERN = re.compile(
    r"(?:"
    r"\b(?:beats?|misses?|tops?|lags?|exceeds?|falls?\s+short\s+of|impress(?:es|ed)?|disappoints?)\s+wall\s+st(?:reet)?\b"
    r"|\bwall\s+st(?:reet)?\s+(?:estimates?|views?|forecasts?|expectations?|analysts?|consensus|targets?|upgrades?|downgrades?|ratings?)\b"
    r"|\b(?:joins?|added\s+to|removed\s+from|dropped\s+from|enters?|exits?|inclusion\s+in)\s+(?:the\s+)?s\s*&\s*p\s*500\b"
    r")",
    re.IGNORECASE,
)

MACRO_HEADLINE_PATTERN = re.compile(
    r"(?:"
    r"^\s*U\.?S\.?\s+STOCKS\b"
    r"|^\s*GLOBAL\s+MARKETS\b"
    r"|^\s*MARKET\s+SNAPSHOT\b"
    r"|^\s*MIDDAY\s+UPDATE\b"
    r"|^\s*STOCKS\s+(?:CLOSE|END|OPEN|SLIP|RISE|FALL|GAIN|JUMP|TUMBLE|CLIMB|EDGE|DROP|SURGE|TRADE|EXTEND|ADVANCE|DECLINE)\b"
    r"|\bWALL\s+ST(?:REET)?\s+(?:WEEK\s+AHEAD|RISES|FALLS|SLIDES|SLIPS|SLUMPS|GAINS|DROPS|CLIMBS|EDGES|OPENS|CLOSES|ENDS|TRADES|HOLDS|STEADIES|REBOUNDS|EXTENDS|TUMBLES|JUMPS|SURGES|ADVANCES|DECLINES|RALLIES|EYES|MIXED|SUBDUED|IS|ARE|SET|HIGHER|LOWER|FLAT|STARTS|TICKS|DRIFTS|WAVERS|PULLS\s+BACK|LITTLE\s+CHANGED)\b"
    r"|\bCHOPPY\s+TRADING\s+ON\s+WALL\s+ST(?:REET)?\b"
    r"|^\s*S\s*&\s*P\s+500\b"
    r"|\bS\s*&\s*P\s+500\s+(?:ENDS|CLOSES|OPENS|RISES|FALLS|GAINS|DROPS|SLIPS|SLUMPS|EDGES|FUTURES|SET|HITS|POSTS|TUMBLES|CLIMBS|SURGES|DECLINES|ADVANCES|CONFIRMS|MOVERS)\b"
    r"|\b(?:NASDAQ|DOW\s+JONES)\b.{0,40}\bS\s*&\s*P\s+500\b"
    r"|\bS\s*&\s*P\s+500\b.{0,40}\b(?:NASDAQ|DOW\s+JONES|DOW)\b"
    r"|\bS\s*&\s*P\s+500(?:'S)?\s+(?:BIGGEST|WORST|BEST)\b"
    r"|^\s*DOW\s+JONES\b"
    r"|\b(?:SECTOR|INDUSTRY)\s+UPDATE\b"
    r"|\bSTOCK\s+MARKET\s+TODAY\b"
    r")",
    re.IGNORECASE,
)
MACRO_SCORE_ABS_CAP = 0.2
MACRO_CONFIDENCE_CAP = 0.25


def is_macro_roundup_headline(title: str) -> bool:
    """Return True if title is a market/sector roundup headline (with stock-event exemptions)."""
    headline_text = str(title or "").strip()
    if not headline_text:
        return False
    if MACRO_HEADLINE_EXEMPT_PATTERN.search(headline_text):
        return False
    return bool(MACRO_HEADLINE_PATTERN.search(headline_text))


def apply_macro_headline_guard(
    title: str,
    sentiment_score: float,
    severe_negative: bool,
    severe_positive: bool,
    event_tag: str,
    confidence: Optional[float] = None,
    source: str = "",
) -> tuple[float, bool, bool, str] | tuple[float, float, bool, bool, str]:
    """Apply macro-roundup guard: force macro tag, clear severe flags, clamp score to ±0.2 & conf<=0.25."""
    is_exempt_source = str(source or "").strip().lower() == "sec_edgar_8k"
    triggered = (not is_exempt_source) and is_macro_roundup_headline(title)
    if triggered:
        guarded_score = float(np.clip(sentiment_score, -MACRO_SCORE_ABS_CAP, MACRO_SCORE_ABS_CAP))
        guarded_sev_neg = False
        guarded_sev_pos = False
        guarded_tag = "macro"
        guarded_conf = min(float(confidence), MACRO_CONFIDENCE_CAP) if confidence is not None else None
    else:
        guarded_score = float(sentiment_score)
        guarded_sev_neg = bool(severe_negative)
        guarded_sev_pos = bool(severe_positive)
        guarded_tag = str(event_tag)
        guarded_conf = float(confidence) if confidence is not None else None

    if confidence is not None:
        return guarded_score, float(guarded_conf), guarded_sev_neg, guarded_sev_pos, guarded_tag
    return guarded_score, guarded_sev_neg, guarded_sev_pos, guarded_tag


@dataclass
class LLMConfig:
    """OpenAI-compatible LLM endpoint configuration."""

    base_url: str = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    api_key: str = os.getenv("OPENAI_API_KEY", DEFAULT_API_KEY)
    model: str = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
    timeout: int = int(os.getenv("OPENAI_REQUEST_TIMEOUT", "45"))
    batch_size: int = 12
    max_workers: int = 4
    max_retries: int = 2
    disable_thinking: bool = True
    compact_output: bool = False
    sec_filing_mode: bool = False


def _is_private_or_local_url(url: str) -> bool:
    """Return True if URL targets localhost or an RFC1918/private LAN IP (should bypass HTTP proxy)."""
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
        if not host:
            return False
        if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
            return True
        ip_obj = ipaddress.ip_address(host)
        return bool(ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local)
    except ValueError:
        return False


def norm_ticker(ticker: str) -> str:
    """Normalise ticker symbol across Yahoo / S&P 500 panel conventions (e.g. BRK-B -> BRK.B)."""
    return str(ticker).strip().upper().replace("-", ".").replace("/", ".")


def yahoo_ticker(ticker: str) -> str:
    """Convert internal ticker (BRK.B) to Yahoo query format (BRK-B)."""
    return str(ticker).strip().upper().replace(".", "-")


def normalize_headline(title: str) -> str:
    """Canonicalize headline for cross-syndication deduplication."""
    t = html.unescape(str(title or "")).strip()
    # Strip trailing ' - Publisher' common in Google/Yahoo RSS
    if " - " in t:
        parts = t.rsplit(" - ", 1)
        if len(parts[1]) <= 35:
            t = parts[0]
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", t.lower()).strip()
    return re.sub(r"\s+", " ", t)


def make_article_id(ticker: str, title: str, pub_utc: datetime) -> str:
    """Deterministic hash per (ticker, canonical_headline, UTC calendar week)."""
    canon = normalize_headline(title)
    iso_year, iso_week, _ = pub_utc.isocalendar()
    raw = f"{norm_ticker(ticker)}|{canon}|{iso_year}-W{iso_week:02d}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def parse_timestamp_utc(value: Any) -> Optional[datetime]:
    """Parse epoch seconds, RFC-2822 RSS pubDate, or ISO-8601 string into UTC datetime."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e12:
            ts /= 1000.0
        if ts <= 0:
            return None
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    s = str(value).strip()
    if not s:
        return None
    if s.isdigit():
        return parse_timestamp_utc(int(s))
    try:
        dt = email.utils.parsedate_to_datetime(s)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
    except Exception:  # noqa: BLE001
        pass
    try:
        dt_pd = pd.to_datetime(s, utc=True)
        if pd.isna(dt_pd):
            return None
        return dt_pd.to_pydatetime()
    except Exception:  # noqa: BLE001
        return None


def align_to_trading_date(
    pub_utc: datetime,
    trading_dates: Optional[Sequence[str]] = None,
    market_close_hour_et: int = 16,
) -> str:
    """Map UTC publish time to the first US trading session whose close can observe it.

    Rule (zero look-ahead bias):
    - Convert ``pub_utc`` to ``America/New_York``.
    - If published BEFORE 16:00 ET on day D, its earliest observable daily close is D
      (so a close-of-D signal entering at D+1 can legally use it).
    - If published AT OR AFTER 16:00 ET on day D (after-hours earnings/news), shift to D+1.
    - Snap forward to the first date in ``trading_dates`` >= candidate date (or skip Sat/Sun
      when no calendar array is supplied).
    """
    if pub_utc.tzinfo is None:
        pub_utc = pub_utc.replace(tzinfo=timezone.utc)
    dt_et = pub_utc.astimezone(NY_TZ)
    cand = dt_et.date()
    if dt_et.hour >= market_close_hour_et:
        cand = cand + timedelta(days=1)

    cand_str = cand.strftime("%Y-%m-%d")
    if trading_dates is not None and len(trading_dates) > 0:
        arr = np.asarray(trading_dates, dtype="U10")
        if cand_str >= str(arr[0]):
            idx = int(np.searchsorted(arr, cand_str, side="left"))
            if idx < len(arr):
                return str(arr[idx])
        # Before the first or beyond the last cached panel date -> snap to next weekday
    while cand.weekday() >= 5:
        cand = cand + timedelta(days=1)
    return cand.strftime("%Y-%m-%d")


def _parse_bool_flag(raw_value: Any, default_value: bool = False) -> bool:
    """Safely parse LLM JSON boolean/integer/string flags without treating '0'/'false' as True."""
    if raw_value is None:
        return default_value
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, (int, float, np.number)):
        numeric_value = float(raw_value)
        return False if not np.isfinite(numeric_value) else numeric_value != 0.0
    if isinstance(raw_value, str):
        normalized_text = raw_value.strip().lower()
        if normalized_text in {"0", "false", "no", "n", "off", "none", "null", ""}:
            return False
        if normalized_text in {"1", "true", "yes", "y", "on"}:
            return True
        try:
            numeric_value = float(normalized_text)
            return False if not np.isfinite(numeric_value) else numeric_value != 0.0
        except ValueError:
            return default_value
    return bool(raw_value)


def _parse_float_value(raw_value: Any, default_value: float = 0.0) -> float:
    """Safely parse LLM numeric outputs, preserving valid 0.0 and falling back on invalid values."""
    if raw_value is None or raw_value == "":
        return default_value
    try:
        numeric_value = float(raw_value)
        return default_value if not np.isfinite(numeric_value) else numeric_value
    except (TypeError, ValueError):
        return default_value


class NewsSentimentCache:
    """Thread-safe SQLite store for raw & LLM-scored news articles."""

    def __init__(self, db_path: str | Path = "data/stock_former/news_sentiment_cache.sqlite"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a WAL-mode SQLite connection and guarantee deterministic close on exit."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS articles (
                    article_id TEXT PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    published_utc TEXT NOT NULL,
                    effective_date TEXT NOT NULL,
                    source TEXT,
                    publisher TEXT,
                    title TEXT NOT NULL,
                    summary TEXT,
                    url TEXT,
                    sentiment_score REAL,
                    confidence REAL,
                    severe_negative INTEGER DEFAULT 0,
                    severe_positive INTEGER DEFAULT 0,
                    event_tag TEXT,
                    reason_zh TEXT,
                    model TEXT,
                    scored_at TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_articles_ticker_date ON articles(ticker, effective_date)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_articles_unscored ON articles(scored_at)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_articles_source_score_date "
                "ON articles(source, sentiment_score, effective_date)"
            )
            conn.commit()

    def upsert_raw_articles(self, rows: Iterable[Dict[str, Any]]) -> int:
        """Insert new raw articles without overwriting existing LLM scores."""
        payload = []
        for r in rows:
            payload.append(
                (
                    r["article_id"],
                    norm_ticker(r["ticker"]),
                    r["published_utc"],
                    r["effective_date"],
                    r.get("source", ""),
                    r.get("publisher", ""),
                    r["title"],
                    r.get("summary", ""),
                    r.get("url", ""),
                )
            )
        if not payload:
            return 0
        with self._lock, self._connect() as conn:
            cur = conn.executemany(
                """
                INSERT OR IGNORE INTO articles
                    (article_id, ticker, published_utc, effective_date, source, publisher, title, summary, url)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
            conn.commit()
            return max(cur.rowcount, 0)

    def refresh_raw_content(self, rows: Iterable[Dict[str, Any]]) -> int:
        """用更丰富的正文/摘要覆盖已有行（幂等补抓，例如事后补抓 8-K 新闻稿正文）。

        只在新 summary 更长时才更新，因此可以反复调用而不会把已抓到的正文覆盖成空。
        """
        payload = []
        for r in rows:
            summary = r.get("summary", "") or ""
            payload.append(
                (
                    r["title"],
                    summary,
                    r.get("url", "") or "",
                    r["article_id"],  # 绑定顺序必须与 SQL 占位符一致：title/summary/url/article_id/长度
                    len(summary),
                )
            )
        if not payload:
            return 0
        with self._lock, self._connect() as conn:
            cur = conn.executemany(
                """
                UPDATE articles
                   SET title = ?, summary = ?, url = ?
                 WHERE article_id = ?
                   AND (summary IS NULL OR length(summary) < ?)
                """,
                payload,
            )
            conn.commit()
            return max(cur.rowcount, 0)

    def update_scores(self, scored_rows: Iterable[Dict[str, Any]], model_name: str) -> int:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        payload = []
        for r in scored_rows:
            payload.append(
                (
                    float(np.clip(float(r.get("sentiment_score", 0.0)), -1.0, 1.0)),
                    float(np.clip(float(r.get("confidence", 0.6)), 0.0, 1.0)),
                    1 if bool(r.get("severe_negative", False)) else 0,
                    1 if bool(r.get("severe_positive", False)) else 0,
                    str(r.get("event_tag", "general"))[:64],
                    str(r.get("reason_zh", ""))[:240],
                    model_name,
                    now_str,
                    r["article_id"],
                )
            )
        if not payload:
            return 0
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                UPDATE articles
                   SET sentiment_score = ?,
                       confidence = ?,
                       severe_negative = ?,
                       severe_positive = ?,
                       event_tag = ?,
                       reason_zh = ?,
                       model = ?,
                       scored_at = ?
                 WHERE article_id = ?
                """,
                payload,
            )
            conn.commit()
        return len(payload)

    def _build_scope_where(
        self,
        tickers: Optional[Sequence[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        source: Optional[str] = None,
        only_unscored: bool = True,
    ) -> Tuple[str, List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if only_unscored:
            clauses.append("sentiment_score IS NULL")
        if source:
            clauses.append("source = ?")
            params.append(source)
        if tickers:
            normed = sorted({norm_ticker(t) for t in tickers if norm_ticker(t)})
            if normed:
                placeholders = ",".join("?" for _ in normed)
                clauses.append(f"ticker IN ({placeholders})")
                params.extend(normed)
        if start_date:
            clauses.append("effective_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("effective_date <= ?")
            params.append(end_date)
        where_sql = " AND ".join(clauses) if clauses else "1=1"
        return where_sql, params

    def get_unscored(
        self,
        tickers: Optional[Sequence[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: Optional[int] = None,
        source: Optional[str] = None,
        max_per_ticker_day: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        daily_cap = int(max_per_ticker_day or 0)
        lim_sql = f" LIMIT {int(limit)}" if limit else ""
        if daily_cap > 0:
            base_where_sql, params = self._build_scope_where(
                tickers=tickers,
                start_date=start_date,
                end_date=end_date,
                source=source,
                only_unscored=False,
            )
            sql = f"""
                WITH scoped_articles AS (
                    SELECT article_id, ticker, published_utc, effective_date, publisher, title, summary,
                           sentiment_score,
                           ROW_NUMBER() OVER (
                               PARTITION BY ticker, effective_date
                               ORDER BY CASE WHEN sentiment_score IS NOT NULL THEN 0 ELSE 1 END,
                                        LENGTH(COALESCE(summary, '')) DESC,
                                        rowid ASC
                           ) AS daily_slot_rank
                      FROM articles
                     WHERE {base_where_sql}
                )
                SELECT article_id, ticker, published_utc, effective_date, publisher, title, summary
                  FROM scoped_articles
                 WHERE sentiment_score IS NULL
                   AND daily_slot_rank <= ?
                 ORDER BY effective_date DESC, ticker ASC, daily_slot_rank ASC
                 {lim_sql}
            """
            params.append(daily_cap)
        else:
            where_sql, params = self._build_scope_where(
                tickers=tickers,
                start_date=start_date,
                end_date=end_date,
                source=source,
                only_unscored=True,
            )
            sql = f"""
                SELECT article_id, ticker, published_utc, effective_date, publisher, title, summary
                  FROM articles
                 WHERE {where_sql}
                 ORDER BY effective_date DESC
                 {lim_sql}
            """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def count_unscored(
        self,
        tickers: Optional[Sequence[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        source: Optional[str] = None,
        max_per_ticker_day: Optional[int] = None,
    ) -> int:
        daily_cap = int(max_per_ticker_day or 0)
        if daily_cap > 0:
            base_where_sql, params = self._build_scope_where(
                tickers=tickers,
                start_date=start_date,
                end_date=end_date,
                source=source,
                only_unscored=False,
            )
            sql = f"""
                WITH scoped_articles AS (
                    SELECT sentiment_score,
                           ROW_NUMBER() OVER (
                               PARTITION BY ticker, effective_date
                               ORDER BY CASE WHEN sentiment_score IS NOT NULL THEN 0 ELSE 1 END,
                                        LENGTH(COALESCE(summary, '')) DESC,
                                        rowid ASC
                           ) AS daily_slot_rank
                      FROM articles
                     WHERE {base_where_sql}
                )
                SELECT COUNT(*)
                  FROM scoped_articles
                 WHERE sentiment_score IS NULL
                   AND daily_slot_rank <= ?
            """
            params.append(daily_cap)
        else:
            where_sql, params = self._build_scope_where(
                tickers=tickers,
                start_date=start_date,
                end_date=end_date,
                source=source,
                only_unscored=True,
            )
            sql = f"SELECT COUNT(*) FROM articles WHERE {where_sql}"
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
            return int(row[0]) if row else 0

    def get_unscored_by_ids(self, article_ids: Sequence[str], chunk_size: int = 400) -> List[Dict[str, Any]]:
        """按 ``article_id`` 批量取仍未打分的文章（用于端点抖动的延迟重试阶段）。"""
        ids = [str(a) for a in article_ids if a]
        results: List[Dict[str, Any]] = []
        if not ids:
            return results
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            for start in range(0, len(ids), max(1, int(chunk_size))):
                part = ids[start : start + max(1, int(chunk_size))]
                placeholders = ",".join("?" for _ in part)
                sql = f"""
                    SELECT article_id, ticker, published_utc, effective_date, publisher, title, summary
                      FROM articles
                     WHERE article_id IN ({placeholders})
                       AND sentiment_score IS NULL
                """
                results.extend(dict(r) for r in conn.execute(sql, part).fetchall())
        return results

    def load_scored_df(
        self,
        tickers: Optional[Sequence[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        clauses = ["sentiment_score IS NOT NULL"]
        params: List[Any] = []
        if tickers:
            normed = [norm_ticker(t) for t in tickers]
            placeholders = ",".join("?" for _ in normed)
            clauses.append(f"ticker IN ({placeholders})")
            params.extend(normed)
        if start_date:
            clauses.append("effective_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("effective_date <= ?")
            params.append(end_date)
        where_sql = " AND ".join(clauses)
        sql = f"""
            SELECT article_id, ticker, published_utc, effective_date, source, publisher,
                   title, sentiment_score, confidence, severe_negative, severe_positive,
                   event_tag, reason_zh, model
              FROM articles
             WHERE {where_sql}
             ORDER BY effective_date ASC
        """
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)


class NewsCollector:
    """Multi-source financial news collector with deduplication and 16:00 ET alignment."""

    USER_AGENT = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )

    def __init__(self, trading_dates: Optional[Sequence[str]] = None, timeout: int = 12):
        self.trading_dates = list(trading_dates) if trading_dates is not None else None
        self.timeout = timeout
        self.fmp_api_key = os.getenv("FMP_API_KEY", "").strip()
        if self.fmp_api_key == "your_fmp_api_key_here":
            self.fmp_api_key = ""

    def _make_record(
        self,
        ticker: str,
        title: str,
        pub_utc: Optional[datetime],
        source: str,
        publisher: str = "",
        summary: str = "",
        url: str = "",
    ) -> Optional[Dict[str, Any]]:
        clean_title = html.unescape(str(title or "")).strip()
        if not clean_title or pub_utc is None:
            return None
        clean_summary = re.sub(r"<[^>]+>", " ", html.unescape(str(summary or ""))).strip()
        clean_summary = re.sub(r"\s+", " ", clean_summary)[:600]
        if not publisher and " - " in clean_title:
            publisher = clean_title.rsplit(" - ", 1)[-1][:64]
        eff_date = align_to_trading_date(pub_utc, self.trading_dates)
        return {
            "article_id": make_article_id(ticker, clean_title, pub_utc),
            "ticker": norm_ticker(ticker),
            "published_utc": pub_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "effective_date": eff_date,
            "source": source,
            "publisher": publisher[:80],
            "title": clean_title[:300],
            "summary": clean_summary,
            "url": url[:500],
        }

    def fetch_yahoo_search(self, ticker: str, count: int = 15) -> List[Dict[str, Any]]:
        ytk = yahoo_ticker(ticker)
        url = (
            f"https://query2.finance.yahoo.com/v1/finance/search?"
            f"q={urllib.parse.quote(ytk)}&quotesCount=1&newsCount={int(count)}"
        )
        out: List[Dict[str, Any]] = []
        try:
            r = requests.get(url, headers={"User-Agent": self.USER_AGENT}, timeout=self.timeout)
            if r.status_code != 200:
                return out
            for item in r.json().get("news", []) or []:
                pub_utc = parse_timestamp_utc(item.get("providerPublishTime"))
                rec = self._make_record(
                    ticker=ticker,
                    title=item.get("title", ""),
                    pub_utc=pub_utc,
                    source="yahoo_json",
                    publisher=item.get("publisher", ""),
                    summary=item.get("summary", ""),
                    url=item.get("link", ""),
                )
                if rec:
                    out.append(rec)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Yahoo search news failed for %s: %s", ticker, exc)
        return out

    def fetch_yahoo_rss(self, ticker: str) -> List[Dict[str, Any]]:
        ytk = yahoo_ticker(ticker)
        url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={urllib.parse.quote(ytk)}&region=US&lang=en-US"
        out: List[Dict[str, Any]] = []
        try:
            r = requests.get(url, headers={"User-Agent": self.USER_AGENT}, timeout=self.timeout)
            if r.status_code != 200:
                return out
            root = ET.fromstring(r.text)
            for it in root.findall("./channel/item"):
                pub_utc = parse_timestamp_utc(it.findtext("pubDate"))
                rec = self._make_record(
                    ticker=ticker,
                    title=it.findtext("title") or "",
                    pub_utc=pub_utc,
                    source="yahoo_rss",
                    summary=it.findtext("description") or "",
                    url=it.findtext("link") or "",
                )
                if rec:
                    out.append(rec)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Yahoo RSS failed for %s: %s", ticker, exc)
        return out

    def fetch_google_rss(
        self,
        ticker: str,
        when_days: Optional[int] = None,
        after_date: Optional[str] = None,
        before_date: Optional[str] = None,
        max_items: int = 50,
    ) -> List[Dict[str, Any]]:
        ytk = yahoo_ticker(ticker)
        q_parts = [f'"{ytk}"', "stock"]
        if when_days is not None:
            q_parts.append(f"when:{max(1, int(when_days))}d")
        else:
            if after_date:
                q_parts.append(f"after:{after_date}")
            if before_date:
                q_parts.append(f"before:{before_date}")
        q = urllib.parse.quote(" ".join(q_parts))
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        out: List[Dict[str, Any]] = []
        try:
            r = requests.get(url, headers={"User-Agent": self.USER_AGENT}, timeout=self.timeout)
            if r.status_code != 200:
                return out
            root = ET.fromstring(r.text)
            for it in root.findall("./channel/item")[:max_items]:
                pub_utc = parse_timestamp_utc(it.findtext("pubDate"))
                src_el = it.find("source")
                publisher = src_el.text.strip() if (src_el is not None and src_el.text) else ""
                rec = self._make_record(
                    ticker=ticker,
                    title=it.findtext("title") or "",
                    pub_utc=pub_utc,
                    source="google_rss",
                    publisher=publisher,
                    summary="",
                    url=it.findtext("link") or "",
                )
                if rec:
                    out.append(rec)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Google RSS failed for %s: %s", ticker, exc)
        return out

    def fetch_fmp(self, ticker: str, start_date: str, end_date: str) -> List[Dict[str, Any]]:
        if not self.fmp_api_key:
            return []
        ytk = yahoo_ticker(ticker)
        url = (
            f"https://financialmodelingprep.com/stable/news/stock?"
            f"symbols={urllib.parse.quote(ytk)}&from={start_date}&to={end_date}&apikey={self.fmp_api_key}"
        )
        out: List[Dict[str, Any]] = []
        try:
            r = requests.get(url, timeout=self.timeout)
            if r.status_code != 200:
                return out
            payload = r.json()
            items = payload.get("news", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
            for it in items:
                pub_utc = parse_timestamp_utc(it.get("publishedDate"))
                rec = self._make_record(
                    ticker=ticker,
                    title=it.get("title", ""),
                    pub_utc=pub_utc,
                    source="fmp",
                    publisher=it.get("site") or it.get("publisher") or "",
                    summary=it.get("text", ""),
                    url=it.get("url", ""),
                )
                if rec:
                    out.append(rec)
        except Exception as exc:  # noqa: BLE001
            logger.debug("FMP news failed for %s: %s", ticker, exc)
        return out

    def fetch_recent_for_ticker(self, ticker: str, lookback_hours: int = 72) -> List[Dict[str, Any]]:
        """Collect & deduplicate recent live news for pre-trade risk screening."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=max(1, lookback_hours))
        days = max(1, int(np.ceil(lookback_hours / 24.0)) + 1)
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        from_str = cutoff.strftime("%Y-%m-%d")

        merged: Dict[str, Dict[str, Any]] = {}
        sources = (
            self.fetch_yahoo_search(ticker, count=20)
            + self.fetch_yahoo_rss(ticker)
            + self.fetch_google_rss(ticker, when_days=days, max_items=25)
            + self.fetch_fmp(ticker, from_str, today_str)
        )
        for rec in sources:
            pub_dt = parse_timestamp_utc(rec["published_utc"])
            if pub_dt is None or pub_dt < cutoff:
                continue
            aid = rec["article_id"]
            # Prefer record with richer summary
            if aid not in merged or len(rec.get("summary", "")) > len(merged[aid].get("summary", "")):
                merged[aid] = rec
        return sorted(merged.values(), key=lambda x: x["published_utc"], reverse=True)

    def fetch_history_for_ticker(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        window_days: int = 60,
        max_items_per_window: int = 40,
    ) -> List[Dict[str, Any]]:
        """Fetch historical news slices across [start_date, end_date] with deduplication."""
        merged: Dict[str, Dict[str, Any]] = {}
        # 1) FMP if configured
        for rec in self.fetch_fmp(ticker, start_date, end_date):
            merged[rec["article_id"]] = rec

        # 2) Google News RSS sliced by date windows
        t_cur = pd.Timestamp(start_date)
        t_end = pd.Timestamp(end_date)
        step = pd.Timedelta(days=max(7, int(window_days)))
        while t_cur <= t_end:
            w_end = min(t_cur + step, t_end + pd.Timedelta(days=1))
            recs = self.fetch_google_rss(
                ticker,
                after_date=t_cur.strftime("%Y-%m-%d"),
                before_date=w_end.strftime("%Y-%m-%d"),
                max_items=max_items_per_window,
            )
            for rec in recs:
                if start_date <= rec["effective_date"] <= end_date:
                    merged.setdefault(rec["article_id"], rec)
            t_cur = w_end

        # 3) Supplement with Yahoo RSS/Search if end_date covers recent days
        if (pd.Timestamp.utcnow().tz_localize(None) - t_end).days <= 14:
            for rec in self.fetch_yahoo_search(ticker, count=20) + self.fetch_yahoo_rss(ticker):
                if start_date <= rec["effective_date"] <= end_date:
                    aid = rec["article_id"]
                    if aid not in merged or len(rec.get("summary", "")) > len(merged[aid].get("summary", "")):
                        merged[aid] = rec

        return sorted(merged.values(), key=lambda x: x["published_utc"])


def clean_sec_filing_summary(raw_summary: str, max_chars: int = 700) -> str:
    """Strip SEC 8-K/6-K cover-page boilerplate so the LLM reads actual filing substance.

    Preserves informative filing descriptions (e.g. ``TRANSACTION IN OWN SHARES``) while
    skipping the repetitive SEC Washington D.C. header, registrant address, and Form 20-F/40-F
    checkbox boilerplate that otherwise consumes the entire prompt budget.
    """
    text = (raw_summary or "").strip()
    if not text:
        return ""

    file_description = ""
    desc_match = re.search(r"文件描述：([^|]+)", text)
    if desc_match:
        candidate_desc = desc_match.group(1).strip()
        if candidate_desc and candidate_desc.upper() not in {"8-K", "6-K", "8-K/A", "6-K/A", "FORM 8-K", "FORM 6-K"}:
            file_description = candidate_desc

    if "正文摘要：" in text:
        body = text.split("正文摘要：", 1)[1].strip()
    else:
        body = text

    body = QwenSentimentClient._strip_edgar_exhibit_prefix(body)
    body = re.sub(r"[_\-—=]{4,}", " ", body)
    body = re.sub(r"\s+", " ", body).strip()

    head_probe = body[:650].upper()
    has_sec_cover = (
        "SECURITIES AND EXCHANGE COMMISSION" in head_probe
        or "REPORT OF FOREIGN PRIVATE ISSUER" in head_probe
        or "PURSUANT TO SECTION 13 OR 15(D)" in head_probe
    )

    if has_sec_cover and len(body) > 200:
        # 1) Prefer jumping straight to the first substantive 8-K Item section (e.g. "Item 2.02", "Item 8.01")
        item_match = re.search(r"\bItem\s+[1-9]\.\d{2}\b", body, flags=re.IGNORECASE)
        if item_match and item_match.start() >= 80:
            body = body[item_match.start() :].strip()
        else:
            # 2) Otherwise skip past the last cover-page checkbox / legal-header anchor
            cover_end_patterns = (
                r"Form\s+40-F(?:\s*[☒☐✓✔Xx])?",
                r"Rule\s+12g3-2\(b\)[^.]{0,140}",
                r"Emerging\s+growth\s+company[^.]{0,220}",
                r"\(Address\s+of\s+principal\s+executive\s+office[s]?\)",
                r"Indicate\s+by\s+check\s*mark[^.]{0,280}(?:Form\s+40-F|Exchange\s+Act|No\b|☐|☒)",
            )
            best_cut = 0
            for pattern in cover_end_patterns:
                for match in re.finditer(pattern, body[:1100], flags=re.IGNORECASE):
                    best_cut = max(best_cut, match.end())
            if best_cut > 0 and best_cut < len(body) - 40:
                body = body[best_cut:].strip(" .:-;|")
            elif len(body) > 550:
                body = body[380:].strip()

    if file_description and file_description.lower() not in body[:180].lower():
        combined = f"[{file_description}] {body}" if body else f"[{file_description}]"
    else:
        combined = body
    return combined[: max(100, int(max_chars))].strip()


def _is_transient_endpoint_error(exc: BaseException) -> bool:
    """判断异常是否来自模型端点连接/超时（端点抖动），用于避免失败后长时间逐条空转重试。"""
    message = f"{type(exc).__name__}: {exc}".lower()
    for marker in (
        "connecttimeout",
        "readtimeout",
        "timedout",
        "max retries exceeded",
        "connection refused",
        "connection reset",
        "connection to ",
        "timeout=",
    ):
        if marker in message:
            return True
    return False


def _extract_json_payload(text: str) -> Any:
    """Robustly parse the first valid JSON array or object from LLM output."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Use raw_decode to tolerate duplicated JSON blocks or trailing markdown commentary
    decoder = json.JSONDecoder()
    for open_ch in ("[", "{"):
        search_pos = 0
        while True:
            idx = cleaned.find(open_ch, search_pos)
            if idx == -1:
                break
            try:
                parsed_obj, _ = decoder.raw_decode(cleaned, idx)
                return parsed_obj
            except json.JSONDecodeError:
                search_pos = idx + 1

    # Fallback: outermost [...] or {...}
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        i = cleaned.find(open_ch)
        j = cleaned.rfind(close_ch)
        if i != -1 and j > i:
            try:
                return json.loads(cleaned[i : j + 1])
            except json.JSONDecodeError:
                continue
    return None


class QwenSentimentClient:
    """High-throughput OpenAI-compatible LLM client tuned for qwen3.8."""

    # EDGAR 公告正文（EX-99 新闻稿/6-K 附件）开头常有文件名与 Exhibit 套话，
    # 普通新闻的 160 字截断会把真正的财报数字截掉，因此 EDGAR 正文单独放宽到 700 字。
    EDGAR_PROMPT_CHAR_LIMIT = 700
    EDGAR_EXHIBIT_PREFIX_PATTERN = re.compile(
        r"^\s*(?:"
        r"EX-?99(?:\.\d+)?\s+\d+\s+\S+\.(?:htm|html?)\s*"
        r"|EX-?99(?:\.\d+)?(?:\s+Document)?\s*"
        r"|Exhibit\s*99(?:\.\d+)?\s*"
        r"|Document\s+"
        r"|\S+\.(?:htm|html)\s+"
        r")",
        re.IGNORECASE,
    )

    @classmethod
    def _strip_edgar_exhibit_prefix(cls, edgar_body: str) -> str:
        """去掉 EDGAR 正文开头的文件名/Exhibit 标签套话，让新闻稿标题尽早进入 prompt。"""
        cleaned = edgar_body.lstrip()
        for _ in range(8):
            updated = cls.EDGAR_EXHIBIT_PREFIX_PATTERN.sub("", cleaned, count=1).lstrip()
            if updated == cleaned:
                break
            cleaned = updated
        return cleaned

    BATCH_SYSTEM_PROMPT = (
        "你是华尔街量化基金的金融新闻情绪与事件打分引擎。请对输入的每条美股新闻独立评估其对对应股票未来1~20个交易日股价的影响，"
        "严格只输出 JSON 数组（不要输出任何解释或 Markdown 代码块）。\n"
        "主体相关性纪律：若新闻主体是大盘盘前/盘后综述（如 US STOCKS / Wall St / 美联储宏观早报）或其他公司事件、仅顺带提及当前股票或关联极弱，"
        "必须给中性分 0.0、低置信度 conf<=0.2、tag 为 macro 或 general，且严禁将 sev_neg/sev_pos 设为 true；"
        "泛泛财经自媒体推荐文（如 3 Stocks to Buy）置信度不应高于 0.4。\n"
        "每个元素格式为：\n"
        '{"idx": 整数序号, "score": -1.0到1.0浮点数(利空为负,中性为0,利好为正), '
        '"conf": 0.0到1.0置信度, '
        '"sev_neg": true或false(仅限该股票自身发生财务造假/监管调查/破产违约/财报暴雷大幅下调指引/高管突辞/重大诉讼召回等实质重度利空为true), '
        '"sev_pos": true或false(仅限该股票自身发生溢价并购要约/财报远超预期大幅上调指引/重磅审批通过或巨额大单等实质重度利好为true), '
        '"tag": "earnings|guidance|mna|regulatory|legal|product|analyst|macro|general", '
        '"reason": "12字以内中文核心原因"}'
    )

    COMPACT_BATCH_SYSTEM_PROMPT = (
        "你是华尔街美股量化新闻情绪打分引擎。对每条新闻独立评估其对对应股票未来1~20个交易日股价的影响，"
        "严格只输出紧凑JSON数组（禁止任何解释、换行说明或Markdown代码块）。\n"
        "主体相关性纪律：若新闻主体是大盘综述(如US STOCKS/Wall St/美联储早报)或其他公司、仅顺带提及该股票或无关，"
        "必须给s=0.0、c<=0.2、t为macro或general，严禁标n=1或p=1；自媒体泛泛荐股文c<=0.4。\n"
        "每个元素格式为："
        '{"i":整数序号,"s":-1.0到1.0分数(利空负/中性0/利好正),"c":0.0到1.0置信度,'
        '"n":0或1(仅该股票自身财务造假/监管调查/破产违约/财报暴雷下调指引/高管突辞/重大诉讼召回等重度利空为1),'
        '"p":0或1(仅该股票自身溢价并购/财报远超预期上调指引/重磅审批或巨额大单等重度利好为1),'
        '"t":"earnings|guidance|mna|regulatory|legal|product|analyst|macro|general"}'
    )

    SEC_COMPACT_BATCH_SYSTEM_PROMPT = (
        "你是华尔街美股量化基金的SEC公告（8-K/6-K）专业审查引擎。请识破上市公司公关客套话，严格评估每份公告对未来1~20个交易日股价的实质影响，"
        "严格只输出紧凑JSON数组（禁止解释或Markdown代码块）。\n"
        "打分纪律：常规程序性披露/股东会例行投票/无方向6-K给0.0；只有实质业绩超预期、上调指引、重大利好合约、大额回购或溢价并购才给正分；"
        "对业绩不及预期、下调指引、增发稀释(equity dilution)、债务违约/加速到期、高管突辞、监管调查、重大诉讼或商誉减值果断给负分。\n"
        "每个元素格式为："
        '{"i":整数序号,"s":-1.0到1.0分数,"c":0.0到1.0置信度,'
        '"n":0或1(仅破产违约/退市/财务重述/监管调查/财报暴雷砍指引/重大减值或败诉等重度利空为1),'
        '"p":0或1(仅溢价并购/财报远超预期并上调指引/重磅获批或巨额协议等重度利好为1),'
        '"t":"earnings_release|guidance|merger_completed|material_agreement|agreement_terminated|officer_change|equity_dilution|regulatory|legal|general"}'
    )

    def __init__(self, cfg: Optional[LLMConfig] = None):
        self.cfg = cfg or LLMConfig()
        self._local = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            if _is_private_or_local_url(self.cfg.base_url):
                sess.trust_env = False
            sess.headers.update(
                {
                    "Authorization": f"Bearer {self.cfg.api_key}",
                    "Content-Type": "application/json",
                }
            )
            self._local.session = sess
        return sess

    def chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1200,
        temperature: float = 0.1,
    ) -> str:
        url = f"{self.cfg.base_url.rstrip('/')}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.cfg.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        last_err: Optional[Exception] = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self._session().post(url, json=payload, timeout=self.cfg.timeout)
                resp.raise_for_status()
                data = resp.json()
                msg = data.get("choices", [{}])[0].get("message", {})
                content = (msg.get("content") or "").strip()
                if not content and msg.get("reasoning_content"):
                    content = str(msg["reasoning_content"]).strip()
                return content
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.cfg.max_retries:
                    time.sleep(1.2 * (attempt + 1))
        raise RuntimeError(f"LLM request failed after {self.cfg.max_retries + 1} attempts: {last_err}")

    def _score_one_chunk(self, chunk: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        lines = []
        is_sec_mode = bool(self.cfg.sec_filing_mode)
        default_summary_limit = 160 if self.cfg.compact_output else 220
        for idx, art in enumerate(chunk):
            raw_summary = (art.get("summary") or "").strip()
            if is_sec_mode or "正文摘要：" in raw_summary:
                summary_limit = max(default_summary_limit, self.EDGAR_PROMPT_CHAR_LIMIT)
                summary = clean_sec_filing_summary(raw_summary, max_chars=summary_limit)
            else:
                summary = raw_summary[:default_summary_limit]
            s_part = f" | 摘要: {summary}" if summary else ""
            lines.append(f"[{idx}] 股票:{art['ticker']} | 标题: {art['title']}{s_part}")
        user_prompt = "请按 JSON 数组返回以下新闻的情绪与重度事件打分：\n" + "\n".join(lines)

        if is_sec_mode and self.cfg.compact_output:
            system_prompt = self.SEC_COMPACT_BATCH_SYSTEM_PROMPT
        elif self.cfg.compact_output:
            system_prompt = self.COMPACT_BATCH_SYSTEM_PROMPT
        else:
            system_prompt = self.BATCH_SYSTEM_PROMPT
        tokens_per_item = 48 if self.cfg.compact_output else 110
        raw = self.chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max(400, tokens_per_item * len(chunk)),
            temperature=0.1,
        )
        parsed = _extract_json_payload(raw)
        if isinstance(parsed, dict):
            parsed = parsed.get("items") or parsed.get("results") or [parsed]
        if not isinstance(parsed, list):
            raise ValueError(f"Unexpected LLM JSON output: {raw[:240]}")

        by_idx: Dict[int, Dict[str, Any]] = {}
        for pos, item in enumerate(parsed):
            if not isinstance(item, dict):
                continue
            i = item.get("idx", item.get("i", pos))
            try:
                i = int(i)
            except (TypeError, ValueError):
                i = pos
            by_idx[i] = item

        results: List[Dict[str, Any]] = []
        for idx, art in enumerate(chunk):
            it = by_idx.get(idx, {})
            raw_score = next((it[k] for k in ("score", "sentiment_score", "s") if k in it and it[k] is not None), 0.0)
            raw_conf = next((it[k] for k in ("conf", "confidence", "c") if k in it and it[k] is not None), 0.6)
            raw_sev_neg = next((it[k] for k in ("sev_neg", "severe_negative", "n") if k in it and it[k] is not None), False)
            raw_sev_pos = next((it[k] for k in ("sev_pos", "severe_positive", "p") if k in it and it[k] is not None), False)
            score = _parse_float_value(raw_score, default_value=0.0)
            conf = _parse_float_value(raw_conf, default_value=0.6)
            sev_neg = _parse_bool_flag(raw_sev_neg, default_value=False)
            sev_pos = _parse_bool_flag(raw_sev_pos, default_value=False)
            event_tag = str(it.get("tag", it.get("t", "general")) or "general")
            reason_zh = str(it.get("reason", it.get("r", "")) or "")
            score, conf, sev_neg, sev_pos, event_tag = apply_macro_headline_guard(
                art.get("title", ""),
                score,
                sev_neg,
                sev_pos,
                event_tag,
                confidence=conf,
                source="sec_edgar_8k" if self.cfg.sec_filing_mode else str(art.get("source", "")),
            )
            results.append(
                {
                    "article_id": art["article_id"],
                    "sentiment_score": float(np.clip(score, -1.0, 1.0)),
                    "confidence": float(np.clip(conf, 0.0, 1.0)),
                    "severe_negative": sev_neg,
                    "severe_positive": sev_pos,
                    "event_tag": event_tag,
                    "reason_zh": reason_zh,
                }
            )
        return results

    def score_cached_unscored(
        self,
        cache: NewsSentimentCache,
        tickers: Optional[Sequence[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: Optional[int] = None,
        source: Optional[str] = None,
        page_size: int = 4000,
        max_per_ticker_day: Optional[int] = None,
    ) -> int:
        """Stream-batch score unscored articles in SQLite with bounded memory and immediate persistence."""
        total_pending = cache.count_unscored(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            source=source,
            max_per_ticker_day=max_per_ticker_day,
        )
        if limit is not None:
            total_pending = min(total_pending, int(limit))
        if total_pending <= 0:
            return 0

        bs = max(1, int(self.cfg.batch_size))
        workers = max(1, int(self.cfg.max_workers))
        max_inflight = max(workers * 2, 2)
        total_scored = 0
        total_chunks_done = 0
        failed_ids: set[str] = set()
        wait_rounds = 0
        t0 = time.time()

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            while total_scored < total_pending:
                remaining_budget = total_pending - total_scored
                fetch_n = min(max(page_size, bs * workers * 4), remaining_budget + len(failed_ids))
                rows = cache.get_unscored(
                    tickers=tickers,
                    start_date=start_date,
                    end_date=end_date,
                    limit=fetch_n,
                    source=source,
                    max_per_ticker_day=max_per_ticker_day,
                )
                rows = [r for r in rows if r["article_id"] not in failed_ids]
                if not rows:
                    if not failed_ids:
                        break
                    # 端点长时间不可用时候选页会被 deferred 名单占满：指数退避等待后清空名单重试，
                    # 避免主循环提前退出（端点恢复后再也无行可取）。
                    wait_seconds = min(300, 30 * (2 ** min(wait_rounds, 4)))
                    logger.warning(
                        "All fetched rows are deferred failures (%d ids); sleeping %ds before retrying",
                        len(failed_ids),
                        wait_seconds,
                    )
                    print(
                        f"[{self.cfg.model}] endpoint unavailable; retrying {len(failed_ids):,} deferred articles after {wait_seconds}s backoff",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
                    failed_ids.clear()
                    wait_rounds += 1
                    continue
                rows = rows[:remaining_budget]
                chunks = [rows[i : i + bs] for i in range(0, len(rows), bs)]
                chunk_iter = iter(chunks)
                inflight: Dict[concurrent.futures.Future, List[Dict[str, Any]]] = {}

                # Prime bounded worker queue
                for _ in range(min(max_inflight, len(chunks))):
                    ch = next(chunk_iter, None)
                    if ch is None:
                        break
                    inflight[pool.submit(self._score_one_chunk, ch)] = ch

                while inflight:
                    done_set, _ = concurrent.futures.wait(
                        inflight.keys(),
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done_set:
                        ch = inflight.pop(fut)
                        total_chunks_done += 1
                        try:
                            scored = fut.result()
                            total_scored += cache.update_scores(scored, self.cfg.model)
                            wait_rounds = 0
                        except Exception as exc:  # noqa: BLE001
                            if _is_transient_endpoint_error(exc):
                                # 端点超时/断连时不做逐条串行重试（20 条 × 3 次 × 120 秒会空转数小时），
                                # 统一进延迟重试名单，等本轮主循环结束后再补打一次。
                                logger.warning(
                                    "Chunk scoring deferred (%d articles), endpoint transient error: %s",
                                    len(ch),
                                    exc,
                                )
                                failed_ids.update(article["article_id"] for article in ch)
                            else:
                                logger.warning("Chunk scoring failed (%d articles), retrying individually: %s", len(ch), exc)
                                endpoint_down = False
                                for pos, single in enumerate(ch):
                                    if endpoint_down:
                                        failed_ids.add(single["article_id"])
                                        continue
                                    try:
                                        scored_1 = self._score_one_chunk([single])
                                        total_scored += cache.update_scores(scored_1, self.cfg.model)
                                    except Exception as exc2:  # noqa: BLE001
                                        failed_ids.add(single["article_id"])
                                        if _is_transient_endpoint_error(exc2):
                                            endpoint_down = True
                                            logger.warning(
                                                "Endpoint unavailable during individual retry, deferring remaining %d articles",
                                                len(ch) - pos - 1,
                                            )
                                        else:
                                            logger.error("Single article score failed (%s): %s", single.get("title", "")[:60], exc2)

                        if total_chunks_done % 5 == 0 or total_scored >= total_pending:
                            elapsed = max(time.time() - t0, 1e-3)
                            rate = total_scored / elapsed
                            eta_hours = ((total_pending - total_scored) / max(rate, 1e-6)) / 3600.0
                            latest_eff = ch[-1].get("effective_date", "")
                            print(
                                f"[{self.cfg.model}] scored {total_scored:,}/{total_pending:,} articles "
                                f"({total_scored / max(total_pending, 1) * 100:.2f}%, {rate:.2f} art/s, "
                                f"ETA {eta_hours:.1f}h, date~{latest_eff})",
                                flush=True,
                            )

                        nxt = next(chunk_iter, None)
                        if nxt is not None:
                            inflight[pool.submit(self._score_one_chunk, nxt)] = nxt

        # 延迟重试阶段：给端点抖动期间失败的批次一次补打机会；连续失败则提前放弃，留待下次运行。
        if failed_ids:
            retry_rows = cache.get_unscored_by_ids(sorted(failed_ids))
            retry_scored = 0
            consecutive_failures = 0
            for start in range(0, len(retry_rows), bs):
                ch = retry_rows[start : start + bs]
                try:
                    scored = self._score_one_chunk(ch)
                    retry_scored += cache.update_scores(scored, self.cfg.model)
                    consecutive_failures = 0
                except Exception as exc:  # noqa: BLE001
                    consecutive_failures += 1
                    logger.warning("Deferred retry failed (%d articles): %s", len(ch), exc)
                    if consecutive_failures >= 3:
                        logger.warning(
                            "Deferred retry aborted after %d consecutive failures; %d articles remain unscored for next run",
                            consecutive_failures,
                            len(retry_rows) - start,
                        )
                        break
            if retry_scored:
                total_scored += retry_scored
                print(
                    f"[{self.cfg.model}] deferred retry recovered {retry_scored:,}/{len(retry_rows):,} articles "
                    f"(total scored {total_scored:,})",
                    flush=True,
                )
            elif retry_rows:
                logger.warning("Deferred retry pass recovered 0/%d articles", len(retry_rows))

        return total_scored
