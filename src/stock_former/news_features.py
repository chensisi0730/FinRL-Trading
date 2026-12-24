"""GPU-accelerated daily news sentiment feature tensor builder on RTX 5090.

Transforms cached ``qwen3.8`` article-level sentiment scores into a ``[D, N, 5]`` ``float16``
cross-sectionally normalised feature tensor aligned with ``data/stock_former/panel.npz``:
    0. news_sent_ema5   5-day EWMA of confidence-weighted daily net sentiment
    1. news_sent_mom    sentiment expectation gap / momentum (EMA3 - EMA20)
    2. news_vol_z       news volume anomaly (log1p(count) 20-day rolling z-score)
    3. news_tail_neg5   5-day decaying severe-negative shock intensity
    4. news_coverage20  20-day news presence ratio (separates 'no news' from 'neutral news')
"""

from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .dsa_sentiment import (
    DSA_MARKET_FEATURES,
    DSA_STOCK_FEATURES,
    DSASocialAndIntelAdapter,
    compute_dsa_gpu_stock_factors,
    compute_dsa_market_light_series,
)
from .llm_sentiment import (
    LLMConfig,
    MACRO_CONFIDENCE_CAP,
    MACRO_SCORE_ABS_CAP,
    NewsCollector,
    NewsSentimentCache,
    QwenSentimentClient,
    is_macro_roundup_headline,
    norm_ticker,
)

LLM_NEWS_FEATURES: List[str] = [
    "news_sent_ema5",
    "news_sent_mom",
    "news_vol_z",
    "news_tail_neg5",
    "news_coverage20",
]

NEWS_FEATURES: List[str] = LLM_NEWS_FEATURES + DSA_STOCK_FEATURES


def collect_and_cache_news(
    cache: NewsSentimentCache,
    tickers: Sequence[str],
    start_date: str,
    end_date: str,
    trading_dates: Optional[Sequence[str]] = None,
    recent_hours: Optional[int] = None,
    window_days: int = 60,
    fetch_workers: int = 8,
) -> int:
    """Concurrently fetch multi-source news for ``tickers`` and insert into SQLite cache."""
    collector = NewsCollector(trading_dates=trading_dates)
    normed = [norm_ticker(t) for t in tickers]
    t0 = time.time()
    inserted_total = 0

    def _fetch_one(tk: str) -> List[Dict]:
        if recent_hours is not None and recent_hours > 0:
            rows = collector.fetch_recent_for_ticker(tk, lookback_hours=recent_hours)
            rows.extend(social_adapter.fetch_public_reddit_posts(tk, limit=4))
            return rows
        return collector.fetch_history_for_ticker(tk, start_date=start_date, end_date=end_date, window_days=window_days)

    social_adapter = DSASocialAndIntelAdapter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, fetch_workers)) as pool:
        futs = {pool.submit(_fetch_one, tk): tk for tk in normed}
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            tk = futs[fut]
            try:
                rows = fut.result()
                if rows:
                    inserted_total += cache.upsert_raw_articles(rows)
            except Exception as exc:  # noqa: BLE001
                print(f"[news-fetch] warning {tk}: {exc}", flush=True)
            if idx % 25 == 0 or idx == len(normed):
                print(
                    f"[news-fetch] {idx}/{len(normed)} tickers scanned, "
                    f"+{inserted_total} new unique articles ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    return inserted_total


def _ewma_gpu(x: torch.Tensor, span: int) -> torch.Tensor:
    """Vectorized causal EWMA along time dimension 0 on GPU for shape ``[D, N]``."""
    alpha = 2.0 / (span + 1.0)
    decay = 1.0 - alpha
    D, N = x.shape
    out = torch.empty_like(x)
    cur = torch.zeros(N, dtype=x.dtype, device=x.device)
    for t in range(D):
        cur = alpha * x[t] + decay * cur
        out[t] = cur
    return out


def _rolling_mean_std_gpu(x: torch.Tensor, window: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Causal rolling mean and std along dim 0 on GPU via 1D depthwise conv for shape ``[D, N]``."""
    # x: [D, N] -> [1, N, D]
    D, N = x.shape
    xt = x.transpose(0, 1).unsqueeze(0)
    pad_xt = F.pad(xt, (window - 1, 0), mode="replicate")
    kernel = torch.full((N, 1, window), 1.0 / window, dtype=x.dtype, device=x.device)
    mean = F.conv1d(pad_xt, kernel, groups=N)
    mean_sq = F.conv1d(pad_xt * pad_xt, kernel, groups=N)
    var = torch.clamp(mean_sq - mean * mean, min=0.0)
    std = torch.sqrt(var + 1e-8)
    return mean.squeeze(0).transpose(0, 1), std.squeeze(0).transpose(0, 1)


def _gpu_xs_zscore(a: torch.Tensor, active_mask: Optional[torch.Tensor] = None, clip: float = 5.0) -> torch.Tensor:
    """Cross-sectional (per date, dim=1) robust median/MAD z-score on GPU for ``[D, N]``."""
    if active_mask is not None:
        # Compute cross-sectional stats across stocks, falling back to 0 on dates without news
        has_any = active_mask.sum(dim=1, keepdim=True) >= 3
    else:
        has_any = torch.ones((a.shape[0], 1), dtype=torch.bool, device=a.device)

    med = torch.median(a, dim=1, keepdim=True).values
    mad = torch.median(torch.abs(a - med), dim=1, keepdim=True).values * 1.4826
    # When >50% of universe has 0 news on a day, MAD can be 0; fall back to cross-sectional std
    std = a.std(dim=1, keepdim=True) + 1e-6
    scale = torch.where(mad > 1e-5, mad, std)
    z = torch.clamp((a - med) / scale, -clip, clip)
    z = torch.where(has_any, z, torch.zeros_like(z))
    return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def compute_gpu_news_features(
    scored_df: pd.DataFrame,
    dates: Sequence[str],
    tickers: Sequence[str],
    device: str = "cuda",
    raw_csv: str | Path = "data/top500_20y_daily/top500_combined_20y_daily.csv",
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Aggregate scored articles + DSA GPU emotion factors into ``[D, N, 9]`` & ``[D, 3]`` tensors."""
    t0 = time.time()
    use_cuda = device == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    dates_list = [str(d)[:10] for d in dates]
    tickers_list = [norm_ticker(t) for t in tickers]
    D, N = len(dates_list), len(tickers_list)
    date_to_i = {d: i for i, d in enumerate(dates_list)}
    tk_to_j = {t: j for j, t in enumerate(tickers_list)}

    daily_w_sent = np.zeros((D, N), dtype=np.float32)
    daily_conf_sum = np.zeros((D, N), dtype=np.float32)
    daily_count = np.zeros((D, N), dtype=np.float32)
    daily_sev_neg = np.zeros((D, N), dtype=np.float32)

    if not scored_df.empty:
        df = scored_df.copy()
        df["ticker"] = df["ticker"].map(norm_ticker)
        df["effective_date"] = df["effective_date"].astype(str).str.slice(0, 10)
        df["di"] = df["effective_date"].map(date_to_i)
        df["tj"] = df["ticker"].map(tk_to_j)
        df = df.dropna(subset=["di", "tj"])
        if not df.empty:
            di = df["di"].astype(np.int64).to_numpy()
            tj = df["tj"].astype(np.int64).to_numpy()
            sc = df["sentiment_score"].astype(np.float32).to_numpy()
            cf = np.clip(df["confidence"].fillna(0.6).astype(np.float32).to_numpy(), 0.05, 1.0)
            sn = df["severe_negative"].fillna(0).astype(np.float32).to_numpy()

            # Feature-side macro roundup guard: clamp market/sector roundup headlines to ±0.2,
            # cap confidence at 0.25, and clear severe_negative (applies to historical rows too).
            if "title" in df.columns:
                titles_arr = df["title"].fillna("").astype(str).tolist()
                if "source" in df.columns:
                    sources_arr = df["source"].fillna("").astype(str).str.lower().tolist()
                else:
                    sources_arr = [""] * len(titles_arr)
                macro_mask = np.array(
                    [
                        (src != "sec_edgar_8k") and is_macro_roundup_headline(title_text)
                        for src, title_text in zip(sources_arr, titles_arr)
                    ],
                    dtype=bool,
                )
                if np.any(macro_mask):
                    sc = sc.copy()
                    cf = cf.copy()
                    sn = sn.copy()
                    sc[macro_mask] = np.clip(sc[macro_mask], -MACRO_SCORE_ABS_CAP, MACRO_SCORE_ABS_CAP)
                    cf[macro_mask] = np.minimum(cf[macro_mask], MACRO_CONFIDENCE_CAP)
                    sn[macro_mask] = 0.0

            sev_mag = sn * np.maximum(np.abs(np.minimum(sc, -0.3)), 0.5)

            np.add.at(daily_w_sent, (di, tj), sc * cf)
            np.add.at(daily_conf_sum, (di, tj), cf)
            np.add.at(daily_count, (di, tj), 1.0)
            np.add.at(daily_sev_neg, (di, tj), sev_mag)

    net_sent_np = np.divide(
        daily_w_sent,
        daily_conf_sum,
        out=np.zeros_like(daily_w_sent),
        where=daily_conf_sum > 1e-6,
    )

    with torch.no_grad():
        sent_t = torch.from_numpy(net_sent_np).to(dev, non_blocking=True)
        cnt_t = torch.from_numpy(daily_count).to(dev, non_blocking=True)
        sev_t = torch.from_numpy(daily_sev_neg).to(dev, non_blocking=True)
        has_t = (cnt_t > 0).to(torch.float32)

        # 1. 5-day EWMA of confidence-weighted net sentiment
        ema3 = _ewma_gpu(sent_t, span=3)
        ema5 = _ewma_gpu(sent_t, span=5)
        ema20 = _ewma_gpu(sent_t, span=20)

        # 2. Sentiment momentum / expectation gap (short-term shift vs 20d baseline)
        sent_mom = ema3 - ema20

        # 3. News buzz / attention anomaly (20-day causal rolling z-score of log1p(count))
        log_cnt = torch.log1p(cnt_t)
        cnt_mean20, cnt_std20 = _rolling_mean_std_gpu(log_cnt, window=20)
        vol_z = torch.clamp((log_cnt - cnt_mean20) / (cnt_std20 + 1e-3), -5.0, 5.0)

        # 4. 5-day decaying severe-negative tail shock
        tail_neg5 = _ewma_gpu(sev_t, span=5)

        # 5. 20-day news coverage density
        cov20, _ = _rolling_mean_std_gpu(has_t, window=20)

        active20 = cov20 > 0
        raw_channels = [ema5, sent_mom, vol_z, tail_neg5, cov20]
        norm_channels = [_gpu_xs_zscore(ch, active_mask=active20) for ch in raw_channels]

        # Append the 4 full-history DSA price/volume/chip emotion factors on GPU
        dsa_stock_tensors: List[torch.Tensor] = []
        dsa_mkt_np = np.zeros((D, len(DSA_MARKET_FEATURES)), dtype=np.float32)
        csv_p = Path(raw_csv)
        if csv_p.exists():
            raw_px = pd.read_csv(csv_p, usecols=["date", "ticker", "adj_close", "volume"], parse_dates=["date"])
            min_dt = pd.Timestamp(dates_list[0]) - pd.Timedelta(days=120)
            raw_px = raw_px[raw_px["date"] >= min_dt]
            raw_px["ticker"] = raw_px["ticker"].map(norm_ticker)
            raw_px = raw_px.drop_duplicates(["date", "ticker"])
            piv_c = raw_px.pivot(index="date", columns="ticker", values="adj_close").sort_index()
            piv_v = raw_px.pivot(index="date", columns="ticker", values="volume").sort_index()
            dt_idx = pd.to_datetime(dates_list)
            piv_c = piv_c.reindex(index=dt_idx, columns=tickers_list)
            piv_v = piv_v.reindex(index=dt_idx, columns=tickers_list)

            dsa_raw_dict, _ = compute_dsa_gpu_stock_factors(piv_c, piv_v, device=device)
            for fname in DSA_STOCK_FEATURES:
                ch_t = torch.from_numpy(dsa_raw_dict[fname]).to(dev)
                dsa_stock_tensors.append(_gpu_xs_zscore(ch_t))

            ret1_np = piv_c.pct_change().to_numpy(dtype=np.float32)
            elig_np = piv_c.notna().to_numpy()
            dsa_mkt_np, _ = compute_dsa_market_light_series(ret1_np, elig_np)
        else:
            for _ in DSA_STOCK_FEATURES:
                dsa_stock_tensors.append(torch.zeros((D, N), dtype=torch.float32, device=dev))

        feats_gpu = torch.stack(norm_channels + dsa_stock_tensors, dim=-1).to(torch.float16)

        if use_cuda:
            torch.cuda.synchronize()
        feats_np = feats_gpu.cpu().numpy()

        # Build compact non-zero daily table for inspection / downstream strategies
        ema5_cpu = ema5.cpu().numpy()
        mom_cpu = sent_mom.cpu().numpy()
        volz_cpu = vol_z.cpu().numpy()
        tail_cpu = tail_neg5.cpu().numpy()
        cov_cpu = cov20.cpu().numpy()
        dsa_b5_cpu = dsa_stock_tensors[0].cpu().numpy()

    nz_d, nz_j = np.where((daily_count > 0) | (np.abs(ema5_cpu) > 1e-4))
    summary_df = pd.DataFrame(
        {
            "date": [dates_list[i] for i in nz_d],
            "ticker": [tickers_list[j] for j in nz_j],
            "article_count": daily_count[nz_d, nz_j].astype(np.int32),
            "daily_net_sentiment": np.round(net_sent_np[nz_d, nz_j], 4),
            "severe_neg_shock": np.round(daily_sev_neg[nz_d, nz_j], 4),
            "news_sent_ema5": np.round(ema5_cpu[nz_d, nz_j], 4),
            "news_sent_mom": np.round(mom_cpu[nz_d, nz_j], 4),
            "news_vol_z": np.round(volz_cpu[nz_d, nz_j], 4),
            "news_tail_neg5": np.round(tail_cpu[nz_d, nz_j], 4),
            "news_coverage20": np.round(cov_cpu[nz_d, nz_j], 4),
            "dsa_bias_ma5_z": np.round(dsa_b5_cpu[nz_d, nz_j], 4),
        }
    )
    dev_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(
        f"[news+dsa-gpu] built stock tensor {feats_np.shape} float16 + market light {dsa_mkt_np.shape} "
        f"on {dev_label} ({len(summary_df)} news-active stock-days) in {time.time() - t0:.2f}s",
        flush=True,
    )
    return feats_np, dsa_mkt_np, summary_df


def save_news_features(
    data_dir: str | Path,
    feats: np.ndarray,
    market_feats: np.ndarray,
    dates: Sequence[str],
    tickers: Sequence[str],
    summary_df: pd.DataFrame,
) -> Path:
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "news_features.npz"
    np.savez(
        npz_path,
        feats=feats,
        market=market_feats,
        dates=np.asarray([str(d)[:10] for d in dates]),
        tickers=np.asarray([norm_ticker(t) for t in tickers]),
        feature_names=np.asarray(NEWS_FEATURES),
        market_names=np.asarray(DSA_MARKET_FEATURES),
    )
    pq_path = out_dir / "news_daily_features.parquet"
    summary_df.to_parquet(pq_path, index=False)
    print(f"[news+dsa-gpu] saved {npz_path} and {pq_path}", flush=True)
    return npz_path


def merge_news_into_panel(panel_path: str | Path, news_npz_path: str | Path, dsa_only: bool = False) -> Path:
    """Idempotently merge news+DSA (or DSA-only full-coverage) stock & Market Light features."""
    p_path = Path(panel_path)
    n_path = Path(news_npz_path)
    if not p_path.exists():
        raise FileNotFoundError(f"Base panel not found: {p_path}")
    if not n_path.exists():
        raise FileNotFoundError(f"News feature tensor not found: {n_path}")

    p = {k: v for k, v in np.load(p_path, allow_pickle=False).items()}
    n = {k: v for k, v in np.load(n_path, allow_pickle=False).items()}

    p_dates = [str(d)[:10] for d in p["dates"]]
    p_tickers = [norm_ticker(t) for t in p["tickers"]]
    n_dates = [str(d)[:10] for d in n["dates"]]
    n_tickers = [norm_ticker(t) for t in n["tickers"]]

    # Strip previous news/DSA channels if re-merging
    existing_names = [str(x) for x in p["feature_names"]]
    keep_idx = [i for i, nm in enumerate(existing_names) if nm not in NEWS_FEATURES]
    base_feats = p["feats"][:, :, keep_idx]
    base_names = [existing_names[i] for i in keep_idx]

    all_n_names = [str(x) for x in n["feature_names"]]
    if dsa_only:
        sel_idx = [i for i, nm in enumerate(all_n_names) if nm in DSA_STOCK_FEATURES]
    else:
        sel_idx = list(range(len(all_n_names)))
    n_feat_names = [all_n_names[i] for i in sel_idx]

    aligned_news = np.zeros((len(p_dates), len(p_tickers), len(n_feat_names)), dtype=np.float16)
    d_map = {d: i for i, d in enumerate(n_dates)}
    t_map = {t: j for j, t in enumerate(n_tickers)}

    p_di = [i for i, d in enumerate(p_dates) if d in d_map]
    n_di = [d_map[p_dates[i]] for i in p_di]
    p_tj = [j for j, t in enumerate(p_tickers) if t in t_map]
    n_tj = [t_map[p_tickers[j]] for j in p_tj]

    if p_di and p_tj and sel_idx:
        sub = n["feats"][:, :, sel_idx]
        aligned_news[np.ix_(p_di, p_tj)] = sub[np.ix_(n_di, n_tj)]

    p["feats"] = np.concatenate([base_feats, aligned_news], axis=2)
    p["feature_names"] = np.asarray(base_names + n_feat_names)

    if "market" in n and "market_names" in p:
        existing_mnames = [str(x) for x in p["market_names"]]
        n_mnames = [str(x) for x in n["market_names"]]
        m_keep = [i for i, nm in enumerate(existing_mnames) if nm not in n_mnames]
        base_mkt = p["market"][:, m_keep]
        base_mnames = [existing_mnames[i] for i in m_keep]
        aligned_mkt = np.zeros((len(p_dates), len(n_mnames)), dtype=np.float32)
        if p_di:
            aligned_mkt[p_di] = n["market"][n_di]
        p["market"] = np.concatenate([base_mkt, aligned_mkt], axis=1)
        p["market_names"] = np.asarray(base_mnames + n_mnames)

    np.savez(p_path, **p)
    print(
        f"[panel-merge] updated {p_path} -> feats={p['feats'].shape}, market={p['market'].shape}",
        flush=True,
    )
    return p_path


def run_news_feature_pipeline(
    data_dir: str = "data/stock_former",
    tickers: Optional[Sequence[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    recent_hours: Optional[int] = None,
    window_days: int = 60,
    fetch_workers: int = 8,
    skip_fetch: bool = False,
    skip_score: bool = False,
    merge_panel: bool = False,
    dsa_only: bool = False,
    device: str = "cuda",
    llm_cfg: Optional[LLMConfig] = None,
    score_limit: Optional[int] = None,
) -> Dict[str, object]:
    """End-to-end orchestrator: collect news -> qwen3.8 batch score -> RTX 5090 feature tensor."""
    d_dir = Path(data_dir)
    panel_path = d_dir / "panel.npz"
    if panel_path.exists():
        z = np.load(panel_path, allow_pickle=False)
        panel_dates = [str(d)[:10] for d in z["dates"]]
        panel_tickers = [norm_ticker(t) for t in z["tickers"]]
    else:
        if not tickers:
            raise FileNotFoundError(f"{panel_path} not found and no --tickers specified")
        end_ts = pd.Timestamp(end_date) if end_date else pd.Timestamp.today().normalize()
        start_ts = pd.Timestamp(start_date) if start_date else (end_ts - pd.Timedelta(days=365))
        panel_dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start_ts, end_ts)]
        panel_tickers = [norm_ticker(t) for t in tickers]

    target_tickers = [norm_ticker(t) for t in tickers] if tickers else panel_tickers
    eff_end = end_date or panel_dates[-1]
    eff_start = start_date or (pd.Timestamp(eff_end) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")

    cache = NewsSentimentCache(d_dir / "news_sentiment_cache.sqlite")
    inserted = 0
    if not skip_fetch:
        inserted = collect_and_cache_news(
            cache=cache,
            tickers=target_tickers,
            start_date=eff_start,
            end_date=eff_end,
            trading_dates=panel_dates,
            recent_hours=recent_hours,
            window_days=window_days,
            fetch_workers=fetch_workers,
        )

    scored_cnt = 0
    if not skip_score:
        client = QwenSentimentClient(llm_cfg or LLMConfig())
        scored_cnt = client.score_cached_unscored(
            cache=cache,
            tickers=target_tickers,
            start_date=eff_start if recent_hours is None else None,
            end_date=None,
            limit=score_limit,
        )

    scored_df = cache.load_scored_df()
    feats, market_feats, summary_df = compute_gpu_news_features(
        scored_df=scored_df,
        dates=panel_dates,
        tickers=panel_tickers,
        device=device,
    )
    npz_path = save_news_features(d_dir, feats, market_feats, panel_dates, panel_tickers, summary_df)
    if merge_panel and panel_path.exists():
        merge_news_into_panel(panel_path, npz_path, dsa_only=dsa_only)

    return {
        "inserted_articles": inserted,
        "newly_scored": scored_cnt,
        "total_scored_cached": len(scored_df),
        "stock_tensor_shape": feats.shape,
        "market_light_shape": market_feats.shape,
        "feature_names": NEWS_FEATURES,
        "market_names": DSA_MARKET_FEATURES,
        "news_active_stock_days": len(summary_df),
        "news_npz": str(npz_path),
    }


def build_news_features_for_panel(
    config: Any,
    db_path: str | Path | None = None,
    merge_panel: bool = False,
    device: str = "cuda",
) -> Dict[str, object]:
    """从现有 SQLite 打分缓存重建 ``news_features.npz``（不联网、不调用 LLM）。

    供 ``score_edgar_text.py`` / ``score_fnspid_news.py`` 的 ``--rebuild-features``
    开关调用：只做「读缓存 → GPU 聚合特征 → 落盘」三步，与 ``run_news_feature_pipeline``
    的 ``skip_fetch=True, skip_score=True`` 等价，但支持自定义 ``db_path``。
    """
    data_dir = Path(getattr(config, "data_dir", "data/stock_former"))
    panel_path = data_dir / "panel.npz"
    if not panel_path.exists():
        raise FileNotFoundError(f"Base panel not found: {panel_path}")
    with np.load(panel_path, allow_pickle=False) as panel:
        panel_dates = [str(d)[:10] for d in panel["dates"]]
        panel_tickers = [norm_ticker(t) for t in panel["tickers"]]
    cache_path = Path(db_path) if db_path else data_dir / "news_sentiment_cache.sqlite"
    scored_df = NewsSentimentCache(cache_path).load_scored_df()
    feats, market_feats, summary_df = compute_gpu_news_features(
        scored_df=scored_df,
        dates=panel_dates,
        tickers=panel_tickers,
        device=device,
    )
    npz_path = save_news_features(data_dir, feats, market_feats, panel_dates, panel_tickers, summary_df)
    if merge_panel:
        merge_news_into_panel(panel_path, npz_path)
    return {
        "total_scored_cached": len(scored_df),
        "stock_tensor_shape": feats.shape,
        "market_light_shape": market_feats.shape,
        "news_active_stock_days": len(summary_df),
        "news_npz": str(npz_path),
    }
