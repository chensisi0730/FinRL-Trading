"""Ported & GPU-vectorized sentiment factors from chensisi0730/daily_stock_analysis (DSA).

Integrates four core sentiment / market-emotion pillars from ``daily_stock_analysis``:
1. Market Light / Market Temperature (``MarketAnalyzer._build_market_light_scores``):
   - ``dsa_mkt_breadth`` (45%): advancing vs declining ratio (0..100)
   - ``dsa_mkt_index``   (35%): ``clip(50 + mkt_ret_pct * 12, 0, 100)``
   - ``dsa_mkt_extreme`` (20%): US equity adaptation of limit-up/limit-down ratio
                                (stocks >= +4% vs <= -4% daily move, 0..100)
   - ``dsa_mkt_light``        : weighted 0..100 Market Light score -> green (>=60), yellow (40..59), red (<40)
2. Stock-level Price/Volume/Chip Emotion Factors (``StockAnalyzer`` & ``ChipStructure``):
   - ``dsa_bias_ma5``      : ``(Close - MA5) / MA5`` anti-chasing overheat factor (>5% = overheat warning)
   - ``dsa_ma_alignment``  : continuous MA5/MA10/MA20 bull-bear alignment & expansion score
   - ``dsa_vol_sentiment`` : volume-price emotion regime (shrink-pullback accumulation vs panic dump)
   - ``dsa_profit_chip60`` : 60-day volume-weighted profit-chip ratio proxy (``ChipStructure.profit_ratio``)
3. Social Sentiment Intelligence (``SocialSentimentService`` — Reddit / X / Polymarket via ``api.adanos.org``
   when ``SOCIAL_SENTIMENT_API_KEY`` is set, plus fail-open public Reddit / MarketWatch / NewsNow intel).
4. DSA Decision Dashboard Rubric (``sentiment_score`` 0..100, ``IntelAgent`` risk checklist, and
   4-way ``SignalAttribution`` normalized to 100%).
"""

from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F

from .llm_sentiment import make_article_id, norm_ticker, parse_timestamp_utc, yahoo_ticker

logger = logging.getLogger(__name__)

DSA_STOCK_FEATURES: List[str] = [
    "dsa_bias_ma5",
    "dsa_ma_alignment",
    "dsa_vol_sentiment",
    "dsa_profit_chip60",
]

DSA_MARKET_FEATURES: List[str] = [
    "dsa_mkt_light",
    "dsa_mkt_breadth",
    "dsa_mkt_extreme",
]


# ---------------------------------------------------------------------------
# 1. Market Light (大盘红绿灯 / 市场温度计) — ported from DSA MarketAnalyzer
# ---------------------------------------------------------------------------
def compute_dsa_market_light_series(
    ret_1d: np.ndarray,
    eligible: np.ndarray,
    extreme_thresh: float = 0.04,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Compute daily DSA Market Light [D, 3] scores and structured snapshots.

    Args:
        ret_1d: ``[D, N]`` daily simple or log return matrix.
        eligible: ``[D, N]`` boolean universe mask.
        extreme_thresh: Daily move threshold (default 4%) substituting A-share 10% limit-up/down.

    Returns:
        market_feats: ``[D, 3]`` float32 array of ``(dsa_mkt_light, dsa_mkt_breadth, dsa_mkt_extreme)``
                      scaled to ``[-2.5, +2.5]`` around neutral 50.
        snapshots: list of daily dicts with ``score`` (0..100), ``status`` (green/yellow/red),
                   ``temperature_label`` (强势/偏暖/震荡/偏弱).
    """
    r = np.where(eligible & np.isfinite(ret_1d), ret_1d, np.nan)
    up = np.nansum(r > 1e-6, axis=1)
    dn = np.nansum(r < -1e-6, axis=1)
    part = up + dn
    breadth_score = np.where(part > 0, (up / np.maximum(part, 1)) * 100.0, 50.0)

    has_row = np.isfinite(r).any(axis=1)
    avg_pct = np.zeros(r.shape[0], dtype=np.float32)
    if has_row.any():
        avg_pct[has_row] = np.nanmean(r[has_row], axis=1) * 100.0
    index_score = np.clip(50.0 + avg_pct * 12.0, 0.0, 100.0)

    ext_up = np.nansum(r >= extreme_thresh, axis=1)
    ext_dn = np.nansum(r <= -extreme_thresh, axis=1)
    ext_tot = ext_up + ext_dn
    extreme_score = np.where(ext_tot > 0, (ext_up / np.maximum(ext_tot, 1)) * 100.0, 50.0)

    light_score = np.rint(0.45 * breadth_score + 0.35 * index_score + 0.20 * extreme_score).astype(np.int32)

    snapshots: List[Dict[str, Any]] = []
    for i in range(len(light_score)):
        sc = int(light_score[i])
        status = "green" if sc >= 60 else ("yellow" if sc >= 40 else "red")
        if sc >= 70:
            temp = "强势"
        elif sc >= 55:
            temp = "偏暖"
        elif sc >= 40:
            temp = "震荡"
        else:
            temp = "偏弱"
        snapshots.append(
            {
                "score": sc,
                "status": status,
                "temperature_label": temp,
                "breadth_score": int(round(float(breadth_score[i]))),
                "index_score": int(round(float(index_score[i]))),
                "extreme_score": int(round(float(extreme_score[i]))),
                "up_count": int(up[i]),
                "down_count": int(dn[i]),
                "extreme_up_count": int(ext_up[i]),
                "extreme_down_count": int(ext_dn[i]),
            }
        )

    # Normalise 0..100 -> centred [-2.5, +2.5]
    market_feats = np.stack(
        [
            (light_score.astype(np.float32) - 50.0) / 20.0,
            (breadth_score.astype(np.float32) - 50.0) / 20.0,
            (extreme_score.astype(np.float32) - 50.0) / 20.0,
        ],
        axis=1,
    )
    return market_feats, snapshots


# ---------------------------------------------------------------------------
# 2. GPU Stock-Level Price/Volume/Chip Sentiment Factors — from DSA StockAnalyzer
# ---------------------------------------------------------------------------
def _rolling_mean_gpu_2d(x: torch.Tensor, window: int) -> torch.Tensor:
    """Causal rolling mean on GPU for ``[D, N]`` tensor."""
    D, N = x.shape
    xt = x.transpose(0, 1).unsqueeze(0)
    pad_xt = F.pad(xt, (window - 1, 0), mode="replicate")
    kernel = torch.full((N, 1, window), 1.0 / window, dtype=x.dtype, device=x.device)
    return F.conv1d(pad_xt, kernel, groups=N).squeeze(0).transpose(0, 1)


def compute_dsa_gpu_stock_factors(
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    device: str = "cuda",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    """Compute the 4 DSA technical/chip sentiment factors across ``[D, N]`` on RTX 5090.

    Returns:
        raw_factors: dict mapping each ``DSA_STOCK_FEATURES`` name to a ``[D, N]`` float32 array
                     (ready for cross-sectional z-scoring).
        latest_metrics: dict ``{ticker: {"bias_ma5_pct": ..., "ma_alignment": ..., "profit_chip60": ...}}``
                        at the final trading day ``D - 1`` for pre-trade anti-chasing checks.
    """
    use_cuda = device == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    px_np = np.array(close_df.ffill().bfill().to_numpy(dtype=np.float32), copy=True)
    vl_np = np.maximum(np.array(vol_df.fillna(0.0).to_numpy(dtype=np.float32), copy=True), 0.0)
    D, N = px_np.shape

    with torch.no_grad():
        px = torch.from_numpy(px_np).to(dev)
        vl = torch.from_numpy(vl_np).to(dev)

        ma5 = _rolling_mean_gpu_2d(px, 5)
        ma10 = _rolling_mean_gpu_2d(px, 10)
        ma20 = _rolling_mean_gpu_2d(px, 20)
        vol5 = _rolling_mean_gpu_2d(vl, 5)
        vol20 = _rolling_mean_gpu_2d(vl, 20)

        # (1) DSA Bias MA5: (Close - MA5) / MA5  (>5% is overheat chasing zone in DSA)
        bias_ma5 = (px - ma5) / (ma5 + 1e-8)

        # (2) DSA MA Alignment & Expansion Score (STRONG_BULL -> STRONG_BEAR continuous score)
        s1 = torch.sign(ma5 - ma10)
        s2 = torch.sign(ma10 - ma20)
        spread = torch.clamp((ma5 - ma20) / (ma20 + 1e-8) * 10.0, -2.0, 2.0)
        ma_align = 0.35 * s1 + 0.35 * s2 + 0.30 * spread

        # (3) DSA Volume-Price Emotion Regime:
        #     - Shrink-volume pullback (ret < 0 & vol_ratio < 0.85): constructive accumulation (+)
        #     - Heavy-volume breakout (ret > 0 & vol_ratio > 1.2): strong momentum (+)
        #     - Heavy-volume dump (ret < 0 & vol_ratio > 1.3): panic distribution (-)
        #     - Shrink-volume rally (ret > 0 & vol_ratio < 0.75): weak divergence (-)
        ret1 = torch.zeros_like(px)
        ret1[1:] = (px[1:] - px[:-1]) / (px[:-1] + 1e-8)
        vol_ratio = vl / (vol5 + 1e-6)
        vol_rel20 = vl / (vol20 + 1e-6)

        shrink_pullback = ((ret1 < 0) & (ret1 > -0.035) & (vol_ratio < 0.85)).to(torch.float32) * 0.6
        heavy_breakout = ((ret1 > 0.005) & (vol_rel20 > 1.20)).to(torch.float32) * torch.clamp(ret1 * 20.0, 0.0, 1.5)
        panic_dump = ((ret1 < -0.01) & (vol_rel20 > 1.30)).to(torch.float32) * torch.clamp(ret1 * 25.0, -2.0, 0.0)
        weak_rally = ((ret1 > 0.01) & (vol_ratio < 0.75)).to(torch.float32) * (-0.4)
        vol_sentiment = shrink_pullback + heavy_breakout + panic_dump + weak_rally

        # (4) DSA 60-day Volume-Weighted Profit-Chip Ratio Proxy (ChipStructure.profit_ratio):
        #     Fraction of past 60 days' traded volume whose daily close <= current price px[t]
        win = 60
        px_t = px.transpose(0, 1).unsqueeze(1)  # [N, 1, D]
        vl_t = vl.transpose(0, 1).unsqueeze(1)  # [N, 1, D]
        px_pad = F.pad(px_t, (win - 1, 0), mode="replicate").unfold(dimension=2, size=win, step=1)  # [N, 1, D, win]
        vl_pad = F.pad(vl_t, (win - 1, 0), mode="replicate").unfold(dimension=2, size=win, step=1)  # [N, 1, D, win]
        cur_px = px_t.unsqueeze(-1)  # [N, 1, D, 1]
        in_profit = (px_pad <= cur_px).to(torch.float32)
        profit_chip60 = ((in_profit * vl_pad).sum(dim=-1) / (vl_pad.sum(dim=-1) + 1e-6)).squeeze(1).transpose(0, 1)

        if use_cuda:
            torch.cuda.synchronize()

        raw_factors = {
            "dsa_bias_ma5": bias_ma5.cpu().numpy(),
            "dsa_ma_alignment": ma_align.cpu().numpy(),
            "dsa_vol_sentiment": vol_sentiment.cpu().numpy(),
            "dsa_profit_chip60": profit_chip60.cpu().numpy(),
        }

    tickers = [yahoo_ticker(str(c)) for c in close_df.columns]
    latest_metrics: Dict[str, Dict[str, float]] = {}
    last = D - 1
    for j, sym in enumerate(tickers):
        latest_metrics[sym] = {
            "bias_ma5_pct": round(float(raw_factors["dsa_bias_ma5"][last, j]) * 100.0, 2),
            "ma_alignment": round(float(raw_factors["dsa_ma_alignment"][last, j]), 3),
            "vol_sentiment": round(float(raw_factors["dsa_vol_sentiment"][last, j]), 3),
            "profit_chip60_pct": round(float(raw_factors["dsa_profit_chip60"][last, j]) * 100.0, 1),
        }
    return raw_factors, latest_metrics


def load_latest_dsa_stock_snapshot(
    raw_csv: str | Path = "data/top500_20y_daily/top500_combined_20y_daily.csv",
    symbols: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, Dict[str, float]], Optional[Dict[str, Any]]]:
    """Quickly compute latest DSA technical emotion & Market Light snapshot from recent daily bars."""
    csv_path = Path(raw_csv)
    if not csv_path.exists():
        return {}, None
    raw = pd.read_csv(csv_path, usecols=["date", "ticker", "adj_close", "volume"], parse_dates=["date"])
    max_dt = raw["date"].max()
    recent = raw[raw["date"] >= max_dt - pd.Timedelta(days=130)].copy()
    recent["ticker"] = recent["ticker"].map(norm_ticker)
    recent = recent.drop_duplicates(["date", "ticker"])
    piv_c = recent.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    piv_v = recent.pivot(index="date", columns="ticker", values="volume").sort_index().reindex(piv_c.index)
    keep = piv_c.notna().sum(axis=1) >= max(30, int(0.3 * piv_c.notna().sum(axis=1).max()))
    piv_c = piv_c[keep]
    piv_v = piv_v.reindex(piv_c.index)

    ret1 = piv_c.pct_change().to_numpy(dtype=np.float32)
    elig = piv_c.notna().to_numpy()
    _, snaps = compute_dsa_market_light_series(ret1, elig)
    latest_light = snaps[-1] if snaps else None
    if latest_light is not None:
        latest_light["trade_date"] = str(piv_c.index[-1].date())

    if symbols:
        want = {norm_ticker(s) for s in symbols}
        cols = [c for c in piv_c.columns if c in want]
        if cols:
            piv_c = piv_c[cols]
            piv_v = piv_v[cols]

    _, latest_metrics = compute_dsa_gpu_stock_factors(piv_c, piv_v, device="cuda")
    return latest_metrics, latest_light


# ---------------------------------------------------------------------------
# 3. Social Sentiment & Multi-Source Intelligence Adapter (from DSA services)
# ---------------------------------------------------------------------------
class DSASocialAndIntelAdapter:
    """Port of DSA ``SocialSentimentService`` (Reddit/X/Polymarket) + fail-open public Reddit/MarketWatch."""

    USER_AGENT = "FinRLTradingDSA/1.0 (Quantitative Research)"

    def __init__(
        self,
        adanos_api_key: Optional[str] = None,
        adanos_api_url: Optional[str] = None,
        newsnow_base_url: Optional[str] = None,
        timeout: int = 7,
    ):
        self.adanos_key = (adanos_api_key or os.getenv("SOCIAL_SENTIMENT_API_KEY", "")).strip() or None
        self.adanos_url = (adanos_api_url or os.getenv("SOCIAL_SENTIMENT_API_URL", "https://api.adanos.org")).rstrip("/")
        self.newsnow_url = (newsnow_base_url or os.getenv("NEWSNOW_BASE_URL", "")).rstrip("/")
        self.timeout = timeout
        self._trending_cache: Dict[str, Any] = {}

    def fetch_adanos_social(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Query api.adanos.org (Reddit / X / Polymarket) identically to DSA SocialSentimentService."""
        if not self.adanos_key:
            return None
        sym = yahoo_ticker(ticker)
        headers = {"X-API-Key": self.adanos_key, "Accept": "application/json"}
        out: Dict[str, Any] = {}
        try:
            r = requests.get(f"{self.adanos_url}/reddit/stocks/v1/report/{sym}", headers=headers, timeout=self.timeout)
            if r.status_code == 200:
                rep = r.json().get("report", r.json())
                out["reddit_buzz"] = rep.get("buzz_score", rep.get("buzz"))
                out["reddit_sentiment"] = rep.get("sentiment_score", rep.get("sentiment"))
                out["reddit_mentions"] = rep.get("total_mentions", rep.get("mentions"))
                out["top_mentions"] = [
                    (m.get("text") or m.get("title") or "")[:140] for m in (rep.get("top_mentions") or [])[:3]
                ]
        except Exception as exc:  # noqa: BLE001
            logger.debug("Adanos Reddit report failed for %s: %s", sym, exc)

        for platform in ("x", "polymarket"):
            if platform not in self._trending_cache:
                try:
                    r = requests.get(
                        f"{self.adanos_url}/{platform}/stocks/v1/trending",
                        headers=headers,
                        timeout=self.timeout,
                    )
                    if r.status_code == 200:
                        js = r.json()
                        self._trending_cache[platform] = js.get("trending", js.get("data", [])) if isinstance(js, dict) else js
                    else:
                        self._trending_cache[platform] = []
                except Exception:  # noqa: BLE001
                    self._trending_cache[platform] = []
            for entry in self._trending_cache.get(platform) or []:
                code = str(entry.get("ticker") or entry.get("symbol") or "").upper()
                if code == sym:
                    out[f"{platform}_buzz"] = entry.get("buzz_score", entry.get("buzz"))
                    out[f"{platform}_sentiment"] = entry.get("sentiment_score", entry.get("sentiment"))
                    break
        return out or None

    def fetch_public_reddit_posts(self, ticker: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Zero-key fallback: fetch recent Reddit stock community discussions via RSS index."""
        import urllib.parse
        from .llm_sentiment import normalize_headline

        sym = yahoo_ticker(ticker)
        q = urllib.parse.quote(
            f'"{sym}" (site:reddit.com/r/stocks OR site:reddit.com/r/wallstreetbets OR site:reddit.com/r/investing) when:7d'
        )
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        out: List[Dict[str, Any]] = []
        seen = set()
        try:
            r = requests.get(url, headers={"User-Agent": self.USER_AGENT}, timeout=self.timeout)
            if r.status_code != 200:
                return out
            root = ET.fromstring(r.text)
            for it in root.findall("./channel/item")[: int(limit)]:
                title = str(it.findtext("title") or "").strip()
                pub = parse_timestamp_utc(it.findtext("pubDate"))
                canon = normalize_headline(title)
                if not title or pub is None or canon in seen:
                    continue
                seen.add(canon)
                out.append(
                    {
                        "article_id": make_article_id(sym, title, pub),
                        "ticker": norm_ticker(sym),
                        "published_utc": pub.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "effective_date": pub.strftime("%Y-%m-%d"),
                        "source": "dsa_reddit_rss",
                        "publisher": "Reddit",
                        "title": title[:280],
                        "summary": "",
                        "url": str(it.findtext("link") or "")[:450],
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Public Reddit RSS fallback skipped for %s: %s", sym, exc)
        return out

    def fetch_marketwatch_macro_headlines(self, limit: int = 8) -> List[str]:
        """Port of DSA IntelligenceService 'global-marketwatch' built-in market template."""
        url = "https://feeds.content.dowjones.io/public/rss/mw_topstories"
        headlines: List[str] = []
        try:
            r = requests.get(url, headers={"User-Agent": self.USER_AGENT}, timeout=self.timeout)
            if r.status_code == 200:
                root = ET.fromstring(r.text)
                for it in root.findall("./channel/item")[:limit]:
                    t = (it.findtext("title") or "").strip()
                    if t:
                        headlines.append(t)
        except Exception as exc:  # noqa: BLE001
            logger.debug("MarketWatch RSS skipped: %s", exc)
        return headlines


def compute_dsa_signal_attribution(
    tech_metric: Optional[Dict[str, float]],
    news_count: int,
    sentiment: float,
    risk_score: int,
    market_light: Optional[Dict[str, Any]],
) -> Dict[str, int]:
    """Compute DSA ``SignalAttribution`` 4-pillar percentage weights normalized to 100%."""
    tech_w = 35.0 + (15.0 if tech_metric and abs(tech_metric.get("ma_alignment", 0.0)) > 0.5 else 0.0)
    news_w = 10.0 + min(35.0, news_count * 4.0 + abs(sentiment) * 20.0)
    fund_w = 15.0 + (25.0 if risk_score >= 6 else 5.0)
    mkt_sc = float(market_light["score"]) if market_light else 50.0
    mkt_w = 15.0 + min(20.0, abs(mkt_sc - 50.0) * 0.5)

    tot = tech_w + news_w + fund_w + mkt_w
    vals = {
        "technical_indicators": int(round(tech_w * 100.0 / tot)),
        "news_sentiment": int(round(news_w * 100.0 / tot)),
        "fundamentals": int(round(fund_w * 100.0 / tot)),
        "market_conditions": int(round(mkt_w * 100.0 / tot)),
    }
    diff = 100 - sum(vals.values())
    if diff != 0:
        vals["technical_indicators"] += diff
    return vals
