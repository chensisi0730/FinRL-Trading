"""Data acquisition (Yahoo chart API) and feature engineering.

Why not yfinance: its curl_cffi transport mis-parses the local HTTP proxy
("proxy 127.0.0.1" without port) and always fails. The raw chart endpoint
works fine through a plain requests session.
"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests

from .config import FEATURE_NAMES, RLConfig

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"}
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"


# ---------------------------------------------------------------- proxy utils
def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def resolve_proxy(explicit: Optional[str] = None) -> Optional[Dict[str, str]]:
    """Pick a working local proxy; None means direct connection."""
    if explicit == "none":
        return None
    if explicit:
        return {"http": explicit, "https": explicit}
    import os
    for env in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(env)
        if val and _port_open("127.0.0.1", int(val.rsplit(":", 1)[-1].rstrip("/"))):
            return {"http": val, "https": val}
    for port in (7890, 7897, 1080):
        if _port_open("127.0.0.1", port):
            return {"http": f"http://127.0.0.1:{port}", "https": f"http://127.0.0.1:{port}"}
    return None


# ------------------------------------------------------------------- download
def fetch_ticker(ticker: str, start: str, end: Optional[str], proxies) -> pd.DataFrame:
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(pd.Timestamp(end or "now").timestamp()) if end else int(time.time())
    params = {
        "period1": p1,
        "period2": p2,
        "interval": "1d",
        "includeAdjustedClose": "true",
        "events": "div,splits",
    }
    url = CHART_URL.format(ticker=ticker)
    last_err: Optional[Exception] = None
    sess = requests.Session()
    sess.trust_env = False
    sess.headers.update(UA)
    sess.proxies = proxies or {}

    for attempt in range(3):
        try:
            r = sess.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return _parse_chart(r.json(), ticker)
            if r.status_code == 429:
                last_err = RuntimeError("HTTP 429 (rate limited)")
                time.sleep(min(10, 2 ** attempt))
                continue
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(min(10, 2 ** attempt))

    # Direct Yahoo blocked/rate-limited -> fetch through r.jina.ai reader proxy
    print(f"    {ticker}: direct Yahoo failed ({last_err}); trying r.jina.ai ...")
    try:
        return _fetch_via_jina(url, params, proxies, ticker)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"{ticker}: download failed (direct + jina): {exc}") from exc


def _fetch_via_jina(url: str, params: dict, proxies, ticker: str) -> pd.DataFrame:
    qs = "&".join(f"{k}={v}" for k, v in params.items())
    wrapped = "https://r.jina.ai/" + url + "?" + qs
    sess = requests.Session()
    sess.trust_env = False
    sess.headers.update(UA)
    sess.proxies = proxies or {}
    for attempt in range(4):
        r = sess.get(wrapped, timeout=90)
        if r.status_code == 200:
            body = r.text
            i = body.find('{"chart"')
            if i < 0:
                raise RuntimeError("jina response has no chart JSON")
            return _parse_chart(json.loads(body[i:]), ticker)
        time.sleep(min(20, 3 * 2 ** attempt))
    raise RuntimeError(f"jina HTTP {r.status_code}")


def _parse_chart(payload, ticker: str) -> pd.DataFrame:
    result = payload["chart"]["result"]
    if not result:
        raise RuntimeError(f"{ticker}: empty chart response")
    j = result[0]
    ts = j.get("timestamp") or []
    quote = (j.get("indicators", {}).get("quote") or [{}])[0]
    adj = (j.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose")
    if not ts or adj is None:
        raise RuntimeError(f"{ticker}: missing timestamps/adjclose")

    dates = (
        pd.to_datetime(ts, unit="s", utc=True)
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None)
    )
    df = pd.DataFrame(
        {
            "date": dates,
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
            "adj_close": adj,
        }
    )
    df["ticker"] = ticker
    return df.dropna(subset=["adj_close"]).drop_duplicates(subset=["date"], keep="last")


def download(cfg: RLConfig, proxies=None, sleep_s: float = 0.8) -> Path:
    data_dir = Path(cfg.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, t in enumerate(cfg.universe, 1):
        df = fetch_ticker(t, cfg.start, cfg.end or None, proxies)
        frames.append(df)
        print(f"  [{i:>2}/{len(cfg.universe)}] {t:<6} {len(df):>5} bars  {df['date'].min().date()} -> {df['date'].max().date()}")
        time.sleep(sleep_s)
    allp = pd.concat(frames, ignore_index=True)
    out = data_dir / "prices.parquet"
    allp.to_parquet(out, index=False)
    print(f"Saved {len(allp):,} rows -> {out}")
    return out


# -------------------------------------------------------------------- load
def load_prices(cfg: RLConfig):
    """Return (adj_close wide, volume wide) aligned on SPY trading days."""
    df = pd.read_parquet(Path(cfg.data_dir) / "prices.parquet")
    close = df.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    vol = df.pivot(index="date", columns="ticker", values="volume").sort_index()
    missing = [t for t in cfg.universe if t not in close.columns]
    if missing:
        raise RuntimeError(f"prices.parquet missing tickers: {missing}; re-run download")
    close = close[cfg.universe]
    vol = vol[cfg.universe]
    if "SPY" in close:
        close = close.reindex(close.index.union(close["SPY"].dropna().index))
        close = close.dropna(subset=["SPY"])
        vol = vol.reindex(close.index)
    close = close.ffill(limit=3).dropna()
    vol = vol.reindex(close.index).ffill(limit=3).fillna(0.0)
    return close, vol


# ----------------------------------------------------------------- features
def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(n, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).rolling(n, min_periods=n).mean()
    rs = gain / (loss + 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def build_features(close: pd.DataFrame, volume: pd.DataFrame):
    """Return (per-asset features [D,N,K], market-state features [D,M])."""
    rets = close.pct_change().fillna(0.0)
    spy_ret = rets["SPY"] if "SPY" in rets else rets.mean(axis=1)
    n = len(close)
    n_assets = close.shape[1]
    feats = np.zeros((n, n_assets, len(FEATURE_NAMES)), dtype=np.float32)

    for j, t in enumerate(close.columns):
        c = close[t]
        r = rets[t]
        ma20 = c.rolling(20, min_periods=5).mean()
        ma63 = c.rolling(63, min_periods=10).mean()
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        beta = r.rolling(60, min_periods=20).cov(spy_ret) / (spy_ret.rolling(60, min_periods=20).var() + 1e-12)
        corr = r.rolling(60, min_periods=20).corr(spy_ret)
        vz = (volume[t] - volume[t].rolling(20, min_periods=5).mean()) / (
            volume[t].rolling(20, min_periods=5).std() + 1e-12
        )
        cols = [
            r, c.pct_change(5), c.pct_change(21), c.pct_change(63), c.pct_change(126),
            r.rolling(21, min_periods=10).std() * np.sqrt(252),
            r.rolling(63, min_periods=20).std() * np.sqrt(252),
            _rsi(c),
            macd / c,
            c / ma20 - 1.0,
            c / ma63 - 1.0,
            c / c.rolling(63, min_periods=10).max() - 1.0,
            vz, beta, corr,
            c.pct_change(252),
            c.pct_change(252),
        ]
        for k, s in enumerate(cols):
            feats[:, j, k] = s.replace([np.inf, -np.inf], np.nan).to_numpy()

    # cross-sectional z-score per date & feature (no lookahead: same-day only)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(feats, axis=1, keepdims=True)
            sd = np.nanstd(feats, axis=1, keepdims=True)
    feats = (feats - mu) / (sd + 1e-8)
    feats = np.clip(feats, -3.0, 3.0)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # ranking feature: un-clipped cross-sectional z-score of raw 12M momentum
    raw252 = close.pct_change(252).to_numpy(dtype=np.float32)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m252 = np.nanmean(raw252, axis=1, keepdims=True)
            s252 = np.nanstd(raw252, axis=1, keepdims=True)
    feats[:, :, -1] = np.nan_to_num((raw252 - m252) / (s252 + 1e-8), nan=0.0,
                                    posinf=0.0, neginf=0.0)

    # market-state features (absolute, not cross-sectional): used by the exposure gate
    spy = close["SPY"]
    qqq = close["QQQ"] if "QQQ" in close else spy
    spy_ret = rets["SPY"]
    market = np.column_stack([
        spy / spy.rolling(200, min_periods=50).mean() - 1.0,
        qqq / qqq.rolling(200, min_periods=50).mean() - 1.0,
        spy.pct_change(21),
        spy.pct_change(63),
        spy_ret.rolling(21, min_periods=10).std() * np.sqrt(252),
        (close > close.rolling(50, min_periods=20).mean()).mean(axis=1),
    ])
    market = np.clip(np.nan_to_num(market, nan=0.0, posinf=0.0, neginf=0.0), -2.0, 2.0)
    return feats.astype(np.float32), market.astype(np.float32)


def prepare(cfg: RLConfig):
    """Load cached prices and build features/returns/market state."""
    close, volume = load_prices(cfg)
    feats, market = build_features(close, volume)
    rets = close.pct_change().fillna(0.0).to_numpy(dtype=np.float32)
    dates = close.index.to_numpy()
    return feats, market, rets, dates, list(close.columns)


def ensure_data(cfg: RLConfig, proxies) -> None:
    path = Path(cfg.data_dir) / "prices.parquet"
    if path.exists():
        print(f"Using cached data: {path}")
        return
    print(f"No cache found, downloading {len(cfg.universe)} tickers...")
    download(cfg, proxies)
