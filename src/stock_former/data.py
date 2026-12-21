"""Panel construction: raw daily OHLCV for ~500 stocks -> GPU-ready tensors.

Output (cached to ``{data_dir}/panel.npz``):
    feats   [D, N, F] float16  cross-sectionally z-scored daily features
    market  [D, M]    float32  market-wide context (not cross-sectionally normalised)
    y_main  [D, N]    float32  rank-gaussianised forward return t+1 -> t+1+H  (NaN if unknown)
    y_aux   [D, N]    float32  same for 5-day horizon
    eligible[D, N]    bool     usable as an input/target at date t
    ret_next[D, N]    float32  simple return t+1 -> t+2 (what a signal at close t earns, 1-day delay)
    spy     [D]       float32  SPY adj close (NaN if missing)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from .config import SFConfig

FEATURES = [
    "r1", "r5", "r21", "r63", "r126", "r252", "mom12_1",
    "vol21", "vol63", "r1_norm", "hl21", "dollar_vol", "vol_z",
    "ma50_gap", "ma200_gap", "hi252_gap", "beta60", "corr60", "rsi14", "maxret21",
]
MARKET = ["mkt_r21", "mkt_r63", "mkt_vol21", "spy_ma200", "breadth_ma200", "disp21"]


def _norm_ticker(t: str) -> str:
    return str(t).upper().replace("-", ".").replace("/", ".")


def _xs_zscore(a: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Cross-sectional (per date, axis=1) robust z-score, NaN-safe (zero-warning on warmup rows)."""
    valid_row = np.isfinite(a).any(axis=1)
    z = np.zeros_like(a, dtype=np.float64)
    if not valid_row.any():
        return z
    sub = a[valid_row]
    med = np.nanmedian(sub, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(sub - med), axis=1, keepdims=True) * 1.4826 + 1e-8
    z[valid_row] = np.clip((sub - med) / mad, -clip, clip)
    return z


def _rank_gauss(a: np.ndarray) -> np.ndarray:
    """Per-row rank -> centred uniform scaled to unit variance; NaN preserved."""
    out = np.full_like(a, np.nan, dtype=np.float32)
    df = pd.DataFrame(a)
    r = df.rank(axis=1, pct=True)
    cnt = df.notna().sum(axis=1).to_numpy()[:, None]
    # map (0,1] -> centred, scale by sqrt(12)
    u = (r.to_numpy() - 0.5 / np.maximum(cnt, 1)) - 0.5
    out[:] = (u * np.sqrt(12.0)).astype(np.float32)
    return out


def _rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / (dn + 1e-12))


def _membership(cfg: SFConfig, dates: pd.DatetimeIndex, tickers) -> np.ndarray:
    m = pd.read_csv(cfg.membership_csv)
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values("date")
    col = {t: j for j, t in enumerate(tickers)}
    rows = np.zeros((len(m), len(tickers)), dtype=bool)
    for i, s in enumerate(m["tickers"].astype(str)):
        for t in s.split(","):
            j = col.get(_norm_ticker(t))
            if j is not None:
                rows[i, j] = True
    mem = pd.DataFrame(rows, index=m["date"]).reindex(dates, method="ffill").fillna(False)
    return mem.to_numpy(dtype=bool)


def build_panel(cfg: SFConfig) -> Path:
    t0 = time.time()
    raw = pd.read_csv(cfg.raw_csv, usecols=["date", "ticker", "high", "low", "close", "adj_close", "volume"],
                      parse_dates=["date"])
    raw = raw[raw["date"] >= pd.Timestamp(cfg.start) - pd.Timedelta(days=400)]
    raw["ticker"] = raw["ticker"].map(_norm_ticker)
    raw = raw.drop_duplicates(["date", "ticker"])
    piv = {c: raw.pivot(index="date", columns="ticker", values=c).sort_index()
           for c in ["high", "low", "close", "adj_close", "volume"]}
    adj = piv["adj_close"]
    # trading calendar = days where most names traded
    keep = adj.notna().sum(axis=1) >= max(50, int(0.3 * adj.notna().sum(axis=1).max()))
    adj = adj[keep]
    for k in piv:
        piv[k] = piv[k].reindex(adj.index)
    tickers = list(adj.columns)
    dates = adj.index
    print(f"[panel] raw pivot {adj.shape} in {time.time() - t0:.1f}s")

    px = adj.where(adj > 0)
    logp = np.log(px)
    r1 = logp.diff()
    mkt = r1.mean(axis=1)                       # equal-weight market log return

    def lag(n):
        return logp - logp.shift(n)

    f: Dict[str, pd.DataFrame] = {}
    f["r1"] = r1
    f["r5"] = lag(5)
    f["r21"] = lag(21)
    f["r63"] = lag(63)
    f["r126"] = lag(126)
    f["r252"] = lag(252)
    f["mom12_1"] = f["r252"] - f["r21"]
    f["vol21"] = r1.rolling(21, min_periods=15).std()
    f["vol63"] = r1.rolling(63, min_periods=40).std()
    f["r1_norm"] = r1 / (f["vol63"] + 1e-6)
    hl = (piv["high"] - piv["low"]) / piv["close"]
    f["hl21"] = hl.rolling(21, min_periods=15).mean()
    dv = np.log1p(piv["close"] * piv["volume"])
    f["dollar_vol"] = dv.rolling(21, min_periods=15).mean()
    lv = np.log1p(piv["volume"])
    f["vol_z"] = lv - lv.rolling(63, min_periods=40).mean()
    f["ma50_gap"] = px / px.rolling(50, min_periods=40).mean() - 1
    f["ma200_gap"] = px / px.rolling(200, min_periods=150).mean() - 1
    f["hi252_gap"] = px / px.rolling(252, min_periods=200).max() - 1
    mvar = mkt.rolling(60, min_periods=40).var()
    cov = r1.rolling(60, min_periods=40).cov(mkt)
    f["beta60"] = cov.div(mvar, axis=0)
    f["corr60"] = r1.rolling(60, min_periods=40).corr(mkt)
    f["rsi14"] = _rsi(px) / 100.0
    f["maxret21"] = r1.rolling(21, min_periods=15).max()
    print(f"[panel] features in {time.time() - t0:.1f}s")

    D, N = adj.shape
    feats = np.zeros((D, N, len(FEATURES)), dtype=np.float16)
    for k, name in enumerate(FEATURES):
        z = _xs_zscore(f[name].to_numpy(dtype=np.float64))
        feats[:, :, k] = np.nan_to_num(z, nan=0.0).astype(np.float16)

    # eligibility: priced today, enough history, (optionally) index member
    hist = px.notna().rolling(cfg.min_history, min_periods=1).sum().to_numpy() >= cfg.min_history
    eligible = px.notna().to_numpy() & hist & np.isfinite(f["vol63"].to_numpy())
    if cfg.use_membership:
        mem = _membership(cfg, dates, tickers)
        print(f"[panel] membership: avg {mem.sum(1).mean():.0f} of {N} tickers in S&P 500 per day")
        eligible &= mem

    # labels: signal at close t, enter at close t+1 (1-day delay)
    H = cfg.horizon
    fwd = (px.shift(-(1 + H)) / px.shift(-1) - 1).to_numpy()
    fwd5 = (px.shift(-6) / px.shift(-1) - 1).to_numpy()
    fwd = np.where(eligible, fwd, np.nan)
    fwd5 = np.where(eligible, fwd5, np.nan)
    y_main = _rank_gauss(fwd)
    y_aux = _rank_gauss(fwd5)
    ret_next = (px.shift(-2) / px.shift(-1) - 1).to_numpy()
    ret_next = np.nan_to_num(np.clip(ret_next, -0.9, 3.0), nan=0.0).astype(np.float32)

    # market context
    spy = pd.Series(np.nan, index=dates)
    try:
        sp = pd.read_parquet(cfg.spy_parquet)
        sp = sp[sp["ticker"] == "SPY"].set_index("date")["adj_close"]
        sp.index = pd.to_datetime(sp.index)
        spy = sp.reindex(dates).ffill(limit=3)
    except Exception as exc:  # noqa: BLE001
        print(f"[panel] SPY unavailable ({exc}); trend gate disabled")
    mc = np.exp(mkt.fillna(0).cumsum())
    elig_px = px.where(eligible)
    market = pd.DataFrame({
        "mkt_r21": np.log(mc / mc.shift(21)),
        "mkt_r63": np.log(mc / mc.shift(63)),
        "mkt_vol21": mkt.rolling(21).std() * np.sqrt(252),
        "spy_ma200": spy / spy.rolling(200, min_periods=150).mean() - 1,
        "breadth_ma200": (elig_px > px.rolling(200, min_periods=150).mean()).sum(1) / np.maximum(eligible.sum(1), 1),
        "disp21": f["r21"].where(eligible).std(axis=1),
    }, index=dates)
    market = market.fillna(0.0)
    market = (market - market.expanding(252).mean()) / (market.expanding(252).std() + 1e-8)
    market = market.fillna(0.0).clip(-5, 5).to_numpy(dtype=np.float32)

    start_mask = dates >= pd.Timestamp(cfg.start)
    sl = np.argmax(start_mask)
    out = Path(cfg.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "panel.npz"
    np.savez(
        path,
        feats=feats[sl:], market=market[sl:], y_main=y_main[sl:], y_aux=y_aux[sl:],
        eligible=eligible[sl:], ret_next=ret_next[sl:], spy=spy.to_numpy(dtype=np.float32)[sl:],
        dates=np.array([str(d.date()) for d in dates[sl:]]), tickers=np.array(tickers),
        feature_names=np.array(FEATURES), market_names=np.array(MARKET),
    )
    print(f"[panel] saved {path}  D={D - sl} N={N} F={len(FEATURES)}  "
          f"avg eligible/day={eligible[sl:].sum(1).mean():.0f}  ({time.time() - t0:.1f}s)")
    # Build & cache the 18 DSA multi-strategy screening & quant factors alongside panel.npz
    from .dsa_screening_factors import (
        compute_dsa_screening_factor_dict,
        normalize_dsa_screening_tensor,
        save_dsa_screening_cache,
    )
    adjustment_ratio = (px / piv["close"].replace(0.0, np.nan)).fillna(1.0).clip(0.01, 100.0)
    screening_raw_dict = compute_dsa_screening_factor_dict(
        high_price_frame=piv["high"] * adjustment_ratio,
        low_price_frame=piv["low"] * adjustment_ratio,
        close_price_frame=px,
        trading_volume_frame=piv["volume"],
        bars_per_year=252,
    )
    screening_tensor = normalize_dsa_screening_tensor(screening_raw_dict)
    save_dsa_screening_cache(
        cache_path=out / "dsa_screening_features.npz",
        feature_tensor=screening_tensor[sl:],
        timestamps=[str(d.date()) for d in dates[sl:]],
        tickers=tickers,
    )
    print(f"[panel] cached dsa_screening_features.npz ({screening_tensor.shape[2]} factors)")
    from .sec_event_features import build_sec_event_cache_for_panel
    build_sec_event_cache_for_panel(
        panel_dates=[str(d.date()) for d in dates[sl:]],
        panel_tickers=tickers,
        cache_path=out / "sec_event_features.npz",
        sqlite_path=out / "news_sentiment_cache.sqlite",
    )
    from .earnings_surprise_features import DEFAULT_EARNINGS_CSV, build_earnings_surprise_cache_for_panel
    if DEFAULT_EARNINGS_CSV.exists():
        build_earnings_surprise_cache_for_panel(
            panel_dates=[str(d.date()) for d in dates[sl:]],
            panel_tickers=tickers,
            cache_path=out / "earnings_surprise_features.npz",
            earnings_csv_path=DEFAULT_EARNINGS_CSV,
        )
    from .us_macro_features import build_us_macro_cache_for_panel
    if Path(cfg.us_macro_dir).exists():
        build_us_macro_cache_for_panel(
            panel_dates=[str(d.date()) for d in dates[sl:]],
            cache_path=out / "us_macro_features.npz",
            macro_dir=Path(cfg.us_macro_dir),
            vix_hourly_csv_path=Path(cfg.vix_hourly_csv),
        )
    from .futures_macro_features import build_futures_macro_cache_for_panel
    if Path(cfg.futures_daily_csv).exists():
        build_futures_macro_cache_for_panel(
            panel_dates=[str(d.date()) for d in dates[sl:]],
            cache_path=out / "futures_macro_features.npz",
            futures_daily_csv_path=Path(cfg.futures_daily_csv),
        )
    mode = cfg.effective_sentiment_mode()
    if mode != "off":
        news_npz = out / "news_features.npz"
        if news_npz.exists():
            from .news_features import merge_news_into_panel
            merge_news_into_panel(path, news_npz, dsa_only=(mode == "dsa"))
        else:
            print(f"[panel] warning: {news_npz} not found; run scripts/build_news_sentiment_features.py first")
    return path


def apply_sentiment_switch(panel: Dict[str, np.ndarray], cfg: SFConfig) -> Dict[str, np.ndarray]:
    """Filter or attach sentiment/news features in-memory according to ``cfg.effective_sentiment_mode()``.

    Enables instant ablation studies (``off`` vs ``dsa`` vs ``news`` vs ``all``) without rebuilding ``panel.npz``.
    """
    from .dsa_sentiment import DSA_MARKET_FEATURES, DSA_STOCK_FEATURES
    from .news_features import LLM_NEWS_FEATURES, NEWS_FEATURES

    mode = cfg.effective_sentiment_mode()
    f_names = [str(x) for x in panel["feature_names"]]
    m_names = [str(x) for x in panel["market_names"]]

    base_f_idx = [i for i, nm in enumerate(f_names) if nm not in NEWS_FEATURES]
    base_m_idx = [i for i, nm in enumerate(m_names) if nm not in DSA_MARKET_FEATURES]

    if mode == "off":
        panel["feats"] = panel["feats"][:, :, base_f_idx]
        panel["feature_names"] = np.asarray([f_names[i] for i in base_f_idx])
        panel["market"] = panel["market"][:, base_m_idx]
        panel["market_names"] = np.asarray([m_names[i] for i in base_m_idx])
        return panel

    want_stock = (
        list(DSA_STOCK_FEATURES) if mode == "dsa"
        else (list(LLM_NEWS_FEATURES) if mode == "news" else list(NEWS_FEATURES))
    )
    want_mkt = list(DSA_MARKET_FEATURES) if mode in {"dsa", "all"} else []

    # Check if all requested channels already exist in panel; otherwise load missing ones from news_features.npz
    missing_stock = [nm for nm in want_stock if nm not in f_names]
    missing_mkt = [nm for nm in want_mkt if nm not in m_names]

    news_data = None
    if missing_stock or missing_mkt:
        news_npz = Path(cfg.data_dir) / "news_features.npz"
        if news_npz.exists():
            news_data = {k: v for k, v in np.load(news_npz, allow_pickle=False).items()}
        else:
            print(
                f"[panel] warning: {news_npz} not found for sentiment_mode={mode!r}; "
                "using available channels only (run scripts/build_news_sentiment_features.py first)"
            )

    base_feats = panel["feats"][:, :, base_f_idx]
    base_f_names = [f_names[i] for i in base_f_idx]
    base_mkt = panel["market"][:, base_m_idx]
    base_m_names = [m_names[i] for i in base_m_idx]

    p_dates = [str(d)[:10] for d in panel["dates"]]
    p_tickers = [_norm_ticker(t) for t in panel["tickers"]]

    extra_f_list = []
    added_f_names = []
    if want_stock:
        if news_data is not None:
            n_dates = [str(d)[:10] for d in news_data["dates"]]
            n_tickers = [_norm_ticker(t) for t in news_data["tickers"]]
            n_f_names = [str(x) for x in news_data["feature_names"]]
            d_map = {d: i for i, d in enumerate(n_dates)}
            t_map = {t: j for j, t in enumerate(n_tickers)}
            p_di = [i for i, d in enumerate(p_dates) if d in d_map]
            n_di = [d_map[p_dates[i]] for i in p_di]
            p_tj = [j for j, t in enumerate(p_tickers) if t in t_map]
            n_tj = [t_map[p_tickers[j]] for j in p_tj]
        for nm in want_stock:
            if nm in f_names:
                j = f_names.index(nm)
                extra_f_list.append(panel["feats"][:, :, j : j + 1])
                added_f_names.append(nm)
            elif news_data is not None and nm in n_f_names:
                k = n_f_names.index(nm)
                arr = np.zeros((len(p_dates), len(p_tickers), 1), dtype=np.float16)
                if p_di and p_tj:
                    arr[np.ix_(p_di, p_tj, [0])] = news_data["feats"][np.ix_(n_di, n_tj, [k])]
                extra_f_list.append(arr)
                added_f_names.append(nm)

    if extra_f_list:
        panel["feats"] = np.concatenate([base_feats] + extra_f_list, axis=2)
        panel["feature_names"] = np.asarray(base_f_names + added_f_names)
    else:
        panel["feats"] = base_feats
        panel["feature_names"] = np.asarray(base_f_names)

    extra_m_list = []
    added_m_names = []
    if want_mkt:
        if news_data is not None and "market" in news_data:
            n_dates = [str(d)[:10] for d in news_data["dates"]]
            n_m_names = [str(x) for x in news_data["market_names"]]
            d_map = {d: i for i, d in enumerate(n_dates)}
            p_di = [i for i, d in enumerate(p_dates) if d in d_map]
            n_di = [d_map[p_dates[i]] for i in p_di]
        for nm in want_mkt:
            if nm in m_names:
                j = m_names.index(nm)
                extra_m_list.append(panel["market"][:, j : j + 1])
                added_m_names.append(nm)
            elif news_data is not None and "market" in news_data and nm in n_m_names:
                k = n_m_names.index(nm)
                arr = np.zeros((len(p_dates), 1), dtype=np.float32)
                if p_di:
                    arr[p_di, 0] = news_data["market"][n_di, k]
                extra_m_list.append(arr)
                added_m_names.append(nm)

    if extra_m_list:
        panel["market"] = np.concatenate([base_mkt] + extra_m_list, axis=1)
        panel["market_names"] = np.asarray(base_m_names + added_m_names)
    else:
        panel["market"] = base_mkt
        panel["market_names"] = np.asarray(base_m_names)

    return panel


def load_panel(cfg: SFConfig, rebuild: bool = False) -> Dict[str, np.ndarray]:
    path = Path(cfg.data_dir) / "panel.npz"
    if rebuild or not path.exists():
        build_panel(cfg)
    z = np.load(path, allow_pickle=False)
    panel = {k: z[k] for k in z.files}
    panel = apply_sentiment_switch(panel, cfg)
    from .dsa_screening_factors import attach_dsa_screening_features, build_daily_dsa_screening_cache

    screening_cache_path = Path(cfg.data_dir) / "dsa_screening_features.npz"
    panel = attach_dsa_screening_features(
        panel=panel,
        cache_path=screening_cache_path,
        enabled=bool(getattr(cfg, "use_dsa_screening_factors", False)),
        auto_build_fn=lambda: build_daily_dsa_screening_cache(
            raw_csv_path=cfg.raw_csv,
            start_date=cfg.start,
            cache_path=screening_cache_path,
        ),
    )
    from .sec_event_features import attach_sec_event_features, build_sec_event_cache_for_panel

    sec_cache_path = Path(cfg.data_dir) / "sec_event_features.npz"
    panel = attach_sec_event_features(
        panel=panel,
        cache_path=sec_cache_path,
        enabled=bool(getattr(cfg, "use_sec_event_factors", False)),
        auto_build_fn=lambda: build_sec_event_cache_for_panel(
            panel_dates=panel["dates"],
            panel_tickers=panel["tickers"],
            cache_path=sec_cache_path,
            sqlite_path=Path(cfg.data_dir) / "news_sentiment_cache.sqlite",
        ),
    )
    from .earnings_surprise_features import (
        DEFAULT_EARNINGS_CSV,
        attach_earnings_surprise_features,
        build_earnings_surprise_cache_for_panel,
    )

    earnings_cache_path = Path(cfg.data_dir) / "earnings_surprise_features.npz"
    panel = attach_earnings_surprise_features(
        panel=panel,
        cache_path=earnings_cache_path,
        enabled=bool(getattr(cfg, "use_earnings_surprise_factors", False)),
        auto_build_fn=lambda: build_earnings_surprise_cache_for_panel(
            panel_dates=panel["dates"],
            panel_tickers=panel["tickers"],
            cache_path=earnings_cache_path,
            earnings_csv_path=DEFAULT_EARNINGS_CSV,
        ),
    )
    from .us_macro_features import attach_us_macro_features, build_us_macro_cache_for_panel

    us_macro_cache_path = Path(cfg.data_dir) / "us_macro_features.npz"
    panel = attach_us_macro_features(
        panel=panel,
        cache_path=us_macro_cache_path,
        enabled=bool(getattr(cfg, "use_us_macro_factors", False)),
        auto_build_fn=lambda: build_us_macro_cache_for_panel(
            panel_dates=panel["dates"],
            cache_path=us_macro_cache_path,
            macro_dir=Path(cfg.us_macro_dir),
            vix_hourly_csv_path=Path(cfg.vix_hourly_csv),
        ),
    )
    from .futures_macro_features import attach_futures_macro_features, build_futures_macro_cache_for_panel

    futures_macro_cache_path = Path(cfg.data_dir) / "futures_macro_features.npz"
    panel = attach_futures_macro_features(
        panel=panel,
        cache_path=futures_macro_cache_path,
        enabled=bool(getattr(cfg, "use_futures_macro_factors", False)),
        auto_build_fn=lambda: build_futures_macro_cache_for_panel(
            panel_dates=panel["dates"],
            cache_path=futures_macro_cache_path,
            futures_daily_csv_path=Path(cfg.futures_daily_csv),
        ),
    )
    from .macro_regime_weighting import (
        MacroRegimeWeightConfig,
        apply_vix_buffett_feature_emphasis,
        build_macro_regime_date_weights,
    )

    macro_weight_cfg = MacroRegimeWeightConfig(
        vix_feature_weight=float(getattr(cfg, "vix_feature_weight", 1.0)),
        buffett_feature_weight=float(getattr(cfg, "buffett_feature_weight", 1.0)),
        use_macro_regime_loss_weights=bool(getattr(cfg, "use_macro_regime_loss_weights", False)),
        vix_loss_weight=float(getattr(cfg, "vix_loss_weight", 0.0)),
        buffett_loss_weight=float(getattr(cfg, "buffett_loss_weight", 0.0)),
        macro_loss_max_weight=float(getattr(cfg, "macro_loss_max_weight", 3.5)),
    )
    macro_date_weights = build_macro_regime_date_weights(panel=panel, weight_config=macro_weight_cfg)
    if macro_date_weights is not None:
        panel["macro_regime_weights"] = macro_date_weights
    panel = apply_vix_buffett_feature_emphasis(panel=panel, weight_config=macro_weight_cfg)
    if bool(getattr(cfg, "use_event_weighted_loss", False)):
        from .event_weighted_loss import EventLossWeightConfig, build_event_loss_weight_matrix

        weight_cfg = EventLossWeightConfig(
            enabled=True,
            strength=float(getattr(cfg, "event_loss_strength", 1.0)),
            max_weight=float(getattr(cfg, "event_loss_max_weight", 4.0)),
            bottom_tail_ratio=float(getattr(cfg, "event_loss_bottom_tail_ratio", 0.30)),
        )
        event_weights = build_event_loss_weight_matrix(
            panel=panel,
            sec_cache_path=sec_cache_path,
            weight_config=weight_cfg,
            auto_build_fn=lambda: build_sec_event_cache_for_panel(
                panel_dates=panel["dates"],
                panel_tickers=panel["tickers"],
                cache_path=sec_cache_path,
                sqlite_path=Path(cfg.data_dir) / "news_sentiment_cache.sqlite",
            ),
        )
        if event_weights is not None:
            panel["event_loss_weights"] = event_weights
    if str(getattr(cfg, "conditioning_mode", "none")).strip().lower() != "none":
        from .conditioning import build_condition_context_tensor

        cond_tensor, cond_names = build_condition_context_tensor(
            panel=panel,
            sec_cache_path=sec_cache_path,
            auto_build_sec_fn=lambda: build_sec_event_cache_for_panel(
                panel_dates=panel["dates"],
                panel_tickers=panel["tickers"],
                cache_path=sec_cache_path,
                sqlite_path=Path(cfg.data_dir) / "news_sentiment_cache.sqlite",
            ),
        )
        panel["cond"] = cond_tensor
        panel["cond_names"] = np.asarray(cond_names)
    return panel
