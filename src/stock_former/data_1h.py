"""Modular 1-hour (1h) US equity RTH panel builder for StockFormer.

Decoupled from daily ``data.py`` while outputting the exact same ``panel.npz`` tensor contract:
- Supports reading either ``{raw_1h_dir}/tickers/*_1h.csv`` (concurrently, skipping macOS ``._*``
  files and tolerating partial/in-progress downloads) or ``{raw_1h_dir}/top500_combined_1h_20y.csv``.
- Unifies IB Gateway RTH timestamps (``14:30, 15:00..20:00 UTC``) and Yahoo Finance 1h timestamps
  (``14:30, 15:30..20:30 UTC``) across EST/EDT into 7 canonical ``America/New_York`` RTH slots per
  trading day (``09:30, 10:30, 11:30, 12:30, 13:30, 14:30, 15:30 ET``).
- Supports in-memory ``--sentiment off|dsa`` ablation toggling with hourly DSA emotion & Market Light
  channels computed on GPU.
"""

from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import SFConfig
from .data import _membership, _norm_ticker, _rank_gauss, _rsi, _xs_zscore
from .dsa_sentiment import (
    DSA_MARKET_FEATURES,
    DSA_STOCK_FEATURES,
    compute_dsa_gpu_stock_factors,
    compute_dsa_market_light_series,
)

NY_TZ = ZoneInfo("America/New_York")
BARS_PER_DAY_1H = 7
BARS_PER_YEAR_1H = 252 * BARS_PER_DAY_1H  # 1764 RTH hourly bars per year

FEATURES_1H: List[str] = [
    "r1h",
    "r3h",
    "r7h",
    "r35h",
    "r147h",
    "r441h",
    "mom_21d_1d",
    "intraday_ret",
    "overnight_gap",
    "vol14h",
    "vol49h",
    "r1h_norm",
    "hl14h",
    "dollar_vol14h",
    "vol_z49h",
    "ma35h_gap",
    "ma140h_gap",
    "hi147h_gap",
    "rsi14h",
    "close_loc",
]

MARKET_1H: List[str] = [
    "mkt_r1h",
    "mkt_r7h",
    "mkt_r35h",
    "mkt_vol14h",
    "breadth_ma140h",
    "disp14h",
    "hour_sin",
    "hour_cos",
]


def _read_single_ticker_1h(csv_path: Path, min_dt_utc: pd.Timestamp) -> Optional[pd.DataFrame]:
    """Read one ``{TICKER}_1h.csv`` and map UTC timestamps to canonical NY RTH slots."""
    try:
        if csv_path.name.startswith("._") or csv_path.stat().st_size < 256:
            return None
        df = pd.read_csv(
            csv_path,
            usecols=["datetime", "ticker", "open", "high", "low", "close", "adj_close", "volume"],
        )
        if df.empty:
            return None
        dt_utc = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
        valid = dt_utc.notna() & (dt_utc >= min_dt_utc)
        if not valid.any():
            return None
        df = df.loc[valid].copy()
        dt_ny = dt_utc.loc[valid].dt.tz_convert(NY_TZ)

        # Filter regular US trading hours: Mon-Fri, Eastern hour in 9..15
        # (09:30..09:59 -> hour 9, 10:00..10:59 -> hour 10, ..., 15:00..15:59 -> hour 15)
        hr = dt_ny.dt.hour
        mn = dt_ny.dt.minute
        rth = (dt_ny.dt.dayofweek < 5) & (hr >= 9) & (hr <= 15) & ~((hr == 9) & (mn < 30))
        if not rth.any():
            return None

        df = df.loc[rth].copy()
        dt_ny = dt_ny.loc[rth]
        # Canonicalize slot timestamp to 'YYYY-MM-DD HH:30' Eastern naive Timestamp
        slot_dt = dt_ny.dt.tz_localize(None).dt.floor("h") + pd.Timedelta(minutes=30)
        df["slot"] = slot_dt
        df["ticker"] = _norm_ticker(str(df["ticker"].iloc[0]))
        # Use adj_close if valid, else close
        px_c = pd.to_numeric(df["close"], errors="coerce")
        px_a = pd.to_numeric(df["adj_close"], errors="coerce").fillna(px_c)
        df["open"] = pd.to_numeric(df["open"], errors="coerce")
        df["high"] = pd.to_numeric(df["high"], errors="coerce")
        df["low"] = pd.to_numeric(df["low"], errors="coerce")
        df["close"] = px_c
        df["adj_close"] = px_a
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)

        # Deduplicate overlapping IB (:00) and Yahoo (:30) bars within the same NY hour slot
        df = df.sort_values("datetime").drop_duplicates(subset=["slot"], keep="last")
        return df[["slot", "ticker", "open", "high", "low", "close", "adj_close", "volume"]]
    except Exception:  # noqa: BLE001
        return None


def _load_raw_1h_frames(cfg: SFConfig) -> pd.DataFrame:
    """Load 1h bars from ``tickers/*_1h.csv`` (preferred for live/partial syncs) or combined CSV."""
    base = Path(cfg.raw_1h_dir)
    tickers_dir = base / "tickers"
    combined_csv = base / "top500_combined_1h_20y.csv"
    min_dt_utc = (pd.Timestamp(cfg.start) - pd.Timedelta(days=120)).tz_localize("UTC")

    if tickers_dir.exists():
        files = sorted(p for p in tickers_dir.glob("*_1h.csv") if not p.name.startswith("._"))
        if files:
            frames: List[pd.DataFrame] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                for res in pool.map(lambda p: _read_single_ticker_1h(p, min_dt_utc), files):
                    if res is not None and not res.empty:
                        frames.append(res)
            if frames:
                return pd.concat(frames, ignore_index=True)

    if combined_csv.exists():
        df = pd.read_csv(
            combined_csv,
            usecols=["datetime", "ticker", "open", "high", "low", "close", "adj_close", "volume"],
        )
        dt_utc = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
        valid = dt_utc.notna() & (dt_utc >= min_dt_utc)
        df = df.loc[valid].copy()
        dt_ny = dt_utc.loc[valid].dt.tz_convert(NY_TZ)
        hr, mn = dt_ny.dt.hour, dt_ny.dt.minute
        rth = (dt_ny.dt.dayofweek < 5) & (hr >= 9) & (hr <= 15) & ~((hr == 9) & (mn < 30))
        df = df.loc[rth].copy()
        dt_ny = dt_ny.loc[rth]
        df["slot"] = dt_ny.dt.tz_localize(None).dt.floor("h") + pd.Timedelta(minutes=30)
        df["ticker"] = df["ticker"].map(_norm_ticker)
        df = df.drop_duplicates(subset=["slot", "ticker"], keep="last")
        return df[["slot", "ticker", "open", "high", "low", "close", "adj_close", "volume"]]

    raise FileNotFoundError(
        f"No 1h data found under {tickers_dir} or {combined_csv}. "
        "Copy downloaded *_1h.csv files into data/top500_20y_1h/tickers/ first."
    )


def build_panel_1h(cfg: SFConfig) -> Path:
    """Construct GPU-ready 1-hour ``panel.npz`` with 20 hourly features + 4 DSA emotion channels."""
    t0 = time.time()
    raw = _load_raw_1h_frames(cfg)
    print(f"[panel-1h] loaded {len(raw):,} clean RTH hourly rows in {time.time() - t0:.1f}s", flush=True)

    piv = {
        c: raw.pivot(index="slot", columns="ticker", values=c).sort_index()
        for c in ["open", "high", "low", "close", "adj_close", "volume"]
    }
    adj = piv["adj_close"]
    max_active = int(adj.notna().sum(axis=1).max())
    keep = adj.notna().sum(axis=1) >= max(30, int(0.25 * max_active))
    adj = adj[keep]
    for k in piv:
        piv[k] = piv[k].reindex(adj.index)

    slots = adj.index
    tickers = list(adj.columns)
    D, N = adj.shape
    print(f"[panel-1h] aligned pivot ({D} hourly bars x {N} stocks) [{slots[0]} .. {slots[-1]}]", flush=True)

    px = adj.where(adj > 0)
    logp = np.log(px)
    # Clip extreme unadjusted single-bar corporate-action jumps (>60% in 1 hour)
    r1h = logp.diff().clip(-0.5, 0.5)
    clean_logp = r1h.fillna(0.0).cumsum()
    mkt = r1h.mean(axis=1)

    def lag(n: int) -> pd.DataFrame:
        return clean_logp - clean_logp.shift(n)

    # Intraday return from day's first RTH bar (09:30 ET) & overnight gap vs previous day's close
    day_key = slots.normalize()
    first_px_of_day = px.groupby(day_key).transform("first")
    prev_day_last = px.groupby(day_key).last().shift(1).reindex(day_key).set_axis(slots)

    f: Dict[str, pd.DataFrame] = {}
    f["r1h"] = r1h
    f["r3h"] = lag(3)
    f["r7h"] = lag(7)
    f["r35h"] = lag(35)
    f["r147h"] = lag(147)
    f["r441h"] = lag(min(441, max(70, D // 4)))
    f["mom_21d_1d"] = f["r147h"] - f["r7h"]
    f["intraday_ret"] = np.log((px / (first_px_of_day + 1e-8)).clip(0.2, 5.0))
    f["overnight_gap"] = np.log(((first_px_of_day + 1e-8) / (prev_day_last + 1e-8)).clip(0.2, 5.0))
    f["vol14h"] = r1h.rolling(14, min_periods=7).std()
    f["vol49h"] = r1h.rolling(49, min_periods=21).std()
    f["r1h_norm"] = r1h / (f["vol49h"] + 1e-6)
    hl = ((piv["high"] - piv["low"]) / (piv["close"] + 1e-8)).clip(0.0, 0.5)
    f["hl14h"] = hl.rolling(14, min_periods=7).mean()
    dv = np.log1p((piv["close"] * piv["volume"]).clip(lower=0.0))
    f["dollar_vol14h"] = dv.rolling(14, min_periods=7).mean()
    lv = np.log1p(piv["volume"].clip(lower=0.0))
    # Compare volume against same-time-of-day rolling 49h (~7 trading days) baseline
    f["vol_z49h"] = lv - lv.rolling(49, min_periods=21).mean()
    f["ma35h_gap"] = px / (px.rolling(35, min_periods=21).mean() + 1e-8) - 1.0
    f["ma140h_gap"] = px / (px.rolling(140, min_periods=70).mean() + 1e-8) - 1.0
    f["hi147h_gap"] = px / (px.rolling(147, min_periods=70).max() + 1e-8) - 1.0
    f["rsi14h"] = _rsi(px, n=14) / 100.0
    f["close_loc"] = ((piv["close"] - piv["low"]) / ((piv["high"] - piv["low"]).clip(lower=0.0) + 1e-6)).clip(0.0, 1.0)

    # Compute DSA hourly stock emotion (4 channels) & Market Light (3 channels) on GPU
    dsa_raw_dict, _ = compute_dsa_gpu_stock_factors(px, piv["volume"], device=cfg.device)
    all_feat_names = list(FEATURES_1H) + list(DSA_STOCK_FEATURES)

    feats = np.zeros((D, N, len(all_feat_names)), dtype=np.float16)
    for k, name in enumerate(FEATURES_1H):
        z = _xs_zscore(f[name].to_numpy(dtype=np.float64))
        feats[:, :, k] = np.nan_to_num(z, nan=0.0).astype(np.float16)
    for offset, name in enumerate(DSA_STOCK_FEATURES):
        z = _xs_zscore(dsa_raw_dict[name].astype(np.float64))
        feats[:, :, len(FEATURES_1H) + offset] = np.nan_to_num(z, nan=0.0).astype(np.float16)

    # Eligibility: priced at this bar, enough hourly history, optional S&P 500 historical constituent
    min_hist = min(cfg.min_history, max(70, D // 6))
    hist = px.notna().rolling(min_hist, min_periods=1).sum().to_numpy() >= min_hist
    eligible = px.notna().to_numpy() & hist & np.isfinite(f["vol49h"].to_numpy())
    if cfg.use_membership and Path(cfg.membership_csv).exists():
        mem_daily = _membership(cfg, pd.DatetimeIndex(day_key.unique()), tickers)
        mem_df = pd.DataFrame(mem_daily, index=pd.DatetimeIndex(day_key.unique()))
        mem_1h = mem_df.reindex(day_key).to_numpy(dtype=bool)
        # Keep fallback if membership table has 0 overlap on very recent tickers
        if mem_1h.sum(1).mean() >= 20:
            eligible &= mem_1h

    # Labels: signal at bar t close -> enter at bar t+1 close (1-bar execution delay)
    H = int(cfg.horizon)
    H_aux = int(getattr(cfg, "aux_horizon", 7))
    exp_p = np.exp(clean_logp)
    fwd = (exp_p.shift(-(1 + H)) / exp_p.shift(-1) - 1.0).to_numpy()
    fwd_aux = (exp_p.shift(-(1 + H_aux)) / exp_p.shift(-1) - 1.0).to_numpy()
    fwd = np.where(eligible, fwd, np.nan)
    fwd_aux = np.where(eligible, fwd_aux, np.nan)
    y_main = _rank_gauss(fwd)
    y_aux = _rank_gauss(fwd_aux)
    ret_next = (exp_p.shift(-2) / exp_p.shift(-1) - 1.0).to_numpy()
    ret_next = np.nan_to_num(np.clip(ret_next, -0.5, 1.0), nan=0.0).astype(np.float32)

    # Intraday market context + cyclical time-of-day + DSA Market Light
    mc = np.exp(mkt.fillna(0.0).cumsum())
    elig_px = px.where(eligible)
    # Map NY hour 9..15 -> 0..6 phase
    slot_idx = np.clip((slots.hour - 9).to_numpy(dtype=np.float32), 0.0, 6.0)
    angle = 2.0 * np.pi * slot_idx / float(BARS_PER_DAY_1H)

    base_mkt_df = pd.DataFrame(
        {
            "mkt_r1h": mkt,
            "mkt_r7h": np.log(mc / mc.shift(7)),
            "mkt_r35h": np.log(mc / mc.shift(35)),
            "mkt_vol14h": mkt.rolling(14, min_periods=7).std() * np.sqrt(BARS_PER_YEAR_1H),
            "breadth_ma140h": (elig_px > px.rolling(140, min_periods=70).mean()).sum(1)
            / np.maximum(eligible.sum(1), 1),
            "disp14h": f["r7h"].where(eligible).std(axis=1),
        },
        index=slots,
    ).fillna(0.0)
    norm_mkt = (base_mkt_df - base_mkt_df.expanding(140).mean()) / (base_mkt_df.expanding(140).std() + 1e-8)
    norm_mkt = norm_mkt.fillna(0.0).clip(-5.0, 5.0).to_numpy(dtype=np.float32)
    clock_feats = np.stack([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)

    dsa_mkt_np, _ = compute_dsa_market_light_series(r1h.to_numpy(dtype=np.float32), eligible, extreme_thresh=0.02)
    market_all = np.concatenate([norm_mkt, clock_feats, dsa_mkt_np], axis=1).astype(np.float32)
    all_mkt_names = list(MARKET_1H) + list(DSA_MARKET_FEATURES)

    # Equal-weight cumulative proxy for SPY trend gate if hourly SPY isn't separate
    spy_col = tickers.index("SPY") if "SPY" in tickers else None
    spy_1h = px.iloc[:, spy_col].ffill().to_numpy(dtype=np.float32) if spy_col is not None else mc.to_numpy(dtype=np.float32) * 100.0

    start_mask = slots >= pd.Timestamp(cfg.start)
    sl = int(np.argmax(start_mask)) if start_mask.any() else 0

    out = Path(cfg.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "panel_1h.npz"
    np.savez(
        path,
        feats=feats[sl:],
        market=market_all[sl:],
        y_main=y_main[sl:],
        y_aux=y_aux[sl:],
        eligible=eligible[sl:],
        ret_next=ret_next[sl:],
        spy=spy_1h[sl:],
        dates=np.array([s.strftime("%Y-%m-%d %H:%M") for s in slots[sl:]]),
        tickers=np.array(tickers),
        feature_names=np.array(all_feat_names),
        market_names=np.array(all_mkt_names),
        bars_per_year=np.array(BARS_PER_YEAR_1H, dtype=np.int32),
    )
    print(
        f"[panel-1h] saved {path}  D={D - sl} bars  N={N}  F={len(all_feat_names)} (20 base + 4 DSA)  "
        f"M={len(all_mkt_names)}  avg_elig={eligible[sl:].sum(1).mean():.0f}  ({time.time() - t0:.1f}s)",
        flush=True,
    )
    from .dsa_screening_factors import (
        compute_dsa_screening_factor_dict,
        normalize_dsa_screening_tensor,
        save_dsa_screening_cache,
    )
    adjustment_ratio_1h = (px / piv["close"].replace(0.0, np.nan)).fillna(1.0).clip(0.01, 100.0)
    screening_raw_1h = compute_dsa_screening_factor_dict(
        high_price_frame=piv["high"] * adjustment_ratio_1h,
        low_price_frame=piv["low"] * adjustment_ratio_1h,
        close_price_frame=px,
        trading_volume_frame=piv["volume"],
        bars_per_year=BARS_PER_YEAR_1H,
    )
    screening_tensor_1h = normalize_dsa_screening_tensor(screening_raw_1h)
    save_dsa_screening_cache(
        cache_path=out / "dsa_screening_features_1h.npz",
        feature_tensor=screening_tensor_1h[sl:],
        timestamps=[s.strftime("%Y-%m-%d %H:%M") for s in slots[sl:]],
        tickers=tickers,
    )
    print(f"[panel-1h] cached dsa_screening_features_1h.npz ({screening_tensor_1h.shape[2]} factors)", flush=True)
    from .sec_event_features import build_sec_event_cache_for_panel
    build_sec_event_cache_for_panel(
        panel_dates=[s.strftime("%Y-%m-%d %H:%M") for s in slots[sl:]],
        panel_tickers=tickers,
        cache_path=out / "sec_event_features_1h.npz",
        sqlite_path=Path("data/stock_former/news_sentiment_cache.sqlite"),
    )
    from .earnings_surprise_features import DEFAULT_EARNINGS_CSV, build_earnings_surprise_cache_for_panel
    if DEFAULT_EARNINGS_CSV.exists():
        build_earnings_surprise_cache_for_panel(
            panel_dates=[s.strftime("%Y-%m-%d %H:%M") for s in slots[sl:]],
            panel_tickers=tickers,
            cache_path=out / "earnings_surprise_features_1h.npz",
            earnings_csv_path=DEFAULT_EARNINGS_CSV,
        )
    from .us_macro_features import build_us_macro_cache_for_panel
    if Path(cfg.us_macro_dir).exists() or Path(cfg.vix_hourly_csv).exists():
        build_us_macro_cache_for_panel(
            panel_dates=[s.strftime("%Y-%m-%d %H:%M") for s in slots[sl:]],
            cache_path=out / "us_macro_features_1h.npz",
            macro_dir=Path(cfg.us_macro_dir),
            vix_hourly_csv_path=Path(cfg.vix_hourly_csv),
        )
    from .futures_macro_features import build_futures_macro_cache_for_panel
    if Path(cfg.futures_daily_csv).exists():
        build_futures_macro_cache_for_panel(
            panel_dates=[s.strftime("%Y-%m-%d %H:%M") for s in slots[sl:]],
            cache_path=out / "futures_macro_features_1h.npz",
            futures_daily_csv_path=Path(cfg.futures_daily_csv),
        )
    return path


def load_panel_1h(cfg: SFConfig, rebuild: bool = False) -> Dict[str, np.ndarray]:
    """Load ``panel_1h.npz`` and apply ``cfg.effective_sentiment_mode()`` in-memory ablation slicing."""
    path = Path(cfg.data_dir) / "panel_1h.npz"
    if rebuild or not path.exists():
        build_panel_1h(cfg)
    z = np.load(path, allow_pickle=False)
    panel = {k: z[k] for k in z.files}

    mode = cfg.effective_sentiment_mode()
    f_names = [str(x) for x in panel["feature_names"]]
    m_names = [str(x) for x in panel["market_names"]]
    if mode == "off":
        f_idx = [i for i, nm in enumerate(f_names) if nm not in DSA_STOCK_FEATURES]
        m_idx = [i for i, nm in enumerate(m_names) if nm not in DSA_MARKET_FEATURES]
        panel["feats"] = panel["feats"][:, :, f_idx]
        panel["feature_names"] = np.asarray([f_names[i] for i in f_idx])
        panel["market"] = panel["market"][:, m_idx]
        panel["market_names"] = np.asarray([m_names[i] for i in m_idx])

    from .dsa_screening_factors import attach_dsa_screening_features

    screening_cache_1h = Path(cfg.data_dir) / "dsa_screening_features_1h.npz"
    panel = attach_dsa_screening_features(
        panel=panel,
        cache_path=screening_cache_1h,
        enabled=bool(getattr(cfg, "use_dsa_screening_factors", False)),
        auto_build_fn=lambda: build_panel_1h(cfg),
    )
    from .sec_event_features import attach_sec_event_features, build_sec_event_cache_for_panel

    sec_cache_1h = Path(cfg.data_dir) / "sec_event_features_1h.npz"
    panel = attach_sec_event_features(
        panel=panel,
        cache_path=sec_cache_1h,
        enabled=bool(getattr(cfg, "use_sec_event_factors", False)),
        auto_build_fn=lambda: build_sec_event_cache_for_panel(
            panel_dates=panel["dates"],
            panel_tickers=panel["tickers"],
            cache_path=sec_cache_1h,
            sqlite_path=Path("data/stock_former/news_sentiment_cache.sqlite"),
        ),
    )
    from .earnings_surprise_features import (
        DEFAULT_EARNINGS_CSV,
        attach_earnings_surprise_features,
        build_earnings_surprise_cache_for_panel,
    )

    earnings_cache_1h = Path(cfg.data_dir) / "earnings_surprise_features_1h.npz"
    panel = attach_earnings_surprise_features(
        panel=panel,
        cache_path=earnings_cache_1h,
        enabled=bool(getattr(cfg, "use_earnings_surprise_factors", False)),
        auto_build_fn=lambda: build_earnings_surprise_cache_for_panel(
            panel_dates=panel["dates"],
            panel_tickers=panel["tickers"],
            cache_path=earnings_cache_1h,
            earnings_csv_path=DEFAULT_EARNINGS_CSV,
        ),
    )
    from .us_macro_features import attach_us_macro_features, build_us_macro_cache_for_panel

    us_macro_cache_1h = Path(cfg.data_dir) / "us_macro_features_1h.npz"
    panel = attach_us_macro_features(
        panel=panel,
        cache_path=us_macro_cache_1h,
        enabled=bool(getattr(cfg, "use_us_macro_factors", False)),
        auto_build_fn=lambda: build_us_macro_cache_for_panel(
            panel_dates=panel["dates"],
            cache_path=us_macro_cache_1h,
            macro_dir=Path(cfg.us_macro_dir),
            vix_hourly_csv_path=Path(cfg.vix_hourly_csv),
        ),
    )
    from .futures_macro_features import attach_futures_macro_features, build_futures_macro_cache_for_panel

    futures_macro_cache_1h = Path(cfg.data_dir) / "futures_macro_features_1h.npz"
    panel = attach_futures_macro_features(
        panel=panel,
        cache_path=futures_macro_cache_1h,
        enabled=bool(getattr(cfg, "use_futures_macro_factors", False)),
        auto_build_fn=lambda: build_futures_macro_cache_for_panel(
            panel_dates=panel["dates"],
            cache_path=futures_macro_cache_1h,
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
    macro_date_weights_1h = build_macro_regime_date_weights(panel=panel, weight_config=macro_weight_cfg)
    if macro_date_weights_1h is not None:
        panel["macro_regime_weights"] = macro_date_weights_1h
    panel = apply_vix_buffett_feature_emphasis(panel=panel, weight_config=macro_weight_cfg)
    if bool(getattr(cfg, "use_event_weighted_loss", False)):
        from .event_weighted_loss import EventLossWeightConfig, build_event_loss_weight_matrix

        weight_cfg = EventLossWeightConfig(
            enabled=True,
            strength=float(getattr(cfg, "event_loss_strength", 1.0)),
            max_weight=float(getattr(cfg, "event_loss_max_weight", 4.0)),
            bottom_tail_ratio=float(getattr(cfg, "event_loss_bottom_tail_ratio", 0.30)),
        )
        event_weights_1h = build_event_loss_weight_matrix(
            panel=panel,
            sec_cache_path=sec_cache_1h,
            weight_config=weight_cfg,
            auto_build_fn=lambda: build_sec_event_cache_for_panel(
                panel_dates=panel["dates"],
                panel_tickers=panel["tickers"],
                cache_path=sec_cache_1h,
                sqlite_path=Path("data/stock_former/news_sentiment_cache.sqlite"),
            ),
        )
        if event_weights_1h is not None:
            panel["event_loss_weights"] = event_weights_1h
    if str(getattr(cfg, "conditioning_mode", "none")).strip().lower() != "none":
        from .conditioning import build_condition_context_tensor

        cond_tensor_1h, cond_names_1h = build_condition_context_tensor(
            panel=panel,
            sec_cache_path=sec_cache_1h,
            auto_build_sec_fn=lambda: build_sec_event_cache_for_panel(
                panel_dates=panel["dates"],
                panel_tickers=panel["tickers"],
                cache_path=sec_cache_1h,
                sqlite_path=Path("data/stock_former/news_sentiment_cache.sqlite"),
            ),
        )
        panel["cond"] = cond_tensor_1h
        panel["cond_names"] = np.asarray(cond_names_1h)
    return panel
