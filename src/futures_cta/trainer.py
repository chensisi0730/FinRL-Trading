"""15-year expanding-window walk-forward trainer & backtester for 26-year daily futures CTA."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.futures_intraday.model import IntradayFuturesTransformer, compute_intraday_futures_loss

from .config import CTA_TIERED_COST_BPS, FuturesCTAConfig


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GPUDailyPanel:
    """Keep the 26-year daily futures panel resident on GPU."""

    def __init__(self, panel: Dict[str, np.ndarray], device: torch.device, use_bf16: bool) -> None:
        self.device = device
        dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
        self.features = torch.from_numpy(panel["features"]).to(device=device, dtype=dtype)
        self.y_scaled = torch.from_numpy(panel["y_scaled"]).to(device=device, dtype=torch.float32)
        self.y_valid = torch.from_numpy(panel["y_valid"]).to(device=device, dtype=torch.bool)
        self.y_aux_scaled = torch.from_numpy(panel["y_aux_scaled"]).to(device=device, dtype=torch.float32)
        self.y_aux_valid = torch.from_numpy(panel["y_aux_valid"]).to(device=device, dtype=torch.bool)
        self.num_days, self.num_assets, self.num_features = self.features.shape

    def gather_windows(self, day_indices: torch.Tensor, lookback: int) -> torch.Tensor:
        offsets = torch.arange(-lookback + 1, 1, device=self.device)
        idx_grid = day_indices.unsqueeze(1) + offsets.unsqueeze(0)
        return self.features[idx_grid].permute(0, 2, 1, 3).contiguous()


@torch.no_grad()
def predict_daily_scores(
    model: IntradayFuturesTransformer,
    gpu_panel: GPUDailyPanel,
    day_indices: np.ndarray,
    config: FuturesCTAConfig,
) -> np.ndarray:
    model.eval()
    out = np.zeros((len(day_indices), gpu_panel.num_assets), dtype=np.float32)
    bs = max(128, int(config.batch_size) * 2)
    use_amp = config.use_bf16 and gpu_panel.device.type == "cuda"
    for start in range(0, len(day_indices), bs):
        chunk = day_indices[start : start + bs]
        idx_t = torch.from_numpy(chunk).to(device=gpu_panel.device, dtype=torch.long)
        win = gpu_panel.gather_windows(idx_t, config.lookback_bars)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            scores, _ = model(win)
        out[start : start + len(chunk)] = scores.float().cpu().numpy()
    return out


def _eval_ic(
    model: IntradayFuturesTransformer,
    gpu_panel: GPUDailyPanel,
    indices: np.ndarray,
    panel: Dict[str, np.ndarray],
    config: FuturesCTAConfig,
) -> float:
    preds = predict_daily_scores(model, gpu_panel, indices, config)
    mask = panel["y_valid"][indices]
    p_flat = preds[mask]
    t_flat = panel["y_scaled"][indices][mask]
    if len(p_flat) < 20 or np.std(p_flat) < 1e-8 or np.std(t_flat) < 1e-8:
        return 0.0
    return float(np.corrcoef(p_flat, t_flat)[0, 1])


def train_one_cta_seed(
    config: FuturesCTAConfig,
    gpu_panel: GPUDailyPanel,
    panel: Dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
) -> Tuple[IntradayFuturesTransformer, float]:
    _seed_all(seed)
    model = IntradayFuturesTransformer(
        num_assets=gpu_panel.num_assets,
        num_features=gpu_panel.num_features,
        config=config,  # duck-typed: lookback_bars, patch_size, d_model, temporal_layers, cross_asset_layers, num_heads, dropout
    ).to(gpu_panel.device)

    opt = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    bs = min(int(config.batch_size), max(32, len(train_idx)))
    steps = max(1, len(train_idx) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, config.epochs * steps), eta_min=config.learning_rate * 0.05)

    tr_t = torch.from_numpy(train_idx).to(device=gpu_panel.device, dtype=torch.long)
    use_amp = config.use_bf16 and gpu_panel.device.type == "cuda"

    best_ic = -1e9
    best_state = None
    stale = 0

    for ep in range(config.epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=gpu_panel.device)]
        for st in range(steps):
            batch_d = perm[st * bs : (st + 1) * bs]
            win = gpu_panel.gather_windows(batch_d, config.lookback_bars)
            if config.feature_noise_std > 0:
                win = win + config.feature_noise_std * torch.randn_like(win)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                s_main, s_aux = model(win)
            loss = compute_intraday_futures_loss(
                main_scores=s_main.float(),
                aux_scores=s_aux.float(),
                main_targets=gpu_panel.y_scaled[batch_d],
                aux_targets=gpu_panel.y_aux_scaled[batch_d],
                main_mask=gpu_panel.y_valid[batch_d],
                aux_mask=gpu_panel.y_aux_valid[batch_d],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            opt.step()
            sched.step()

        vic = _eval_ic(model, gpu_panel, val_idx, panel, config)
        if vic > best_ic + 1e-4:
            best_ic = vic
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ic


def _blend_nn_with_tsmom_prior(
    nn_scores: np.ndarray,
    tsmom_prior: Optional[np.ndarray],
    valid_mask: np.ndarray,
    blend_weight: float,
) -> np.ndarray:
    """Standardize NN ensemble scores per day and blend with causal TSMOM trend prior."""
    w_prior = min(max(0.0, float(blend_weight)), 1.0)
    if tsmom_prior is None or w_prior <= 1e-6:
        return nn_scores.astype(np.float64, copy=True)

    blended = np.zeros_like(nn_scores, dtype=np.float64)
    for d in range(nn_scores.shape[0]):
        m = valid_mask[d] & np.isfinite(nn_scores[d]) & np.isfinite(tsmom_prior[d])
        if m.sum() < 2:
            continue
        nn_v = nn_scores[d, m].astype(np.float64)
        pr_v = tsmom_prior[d, m].astype(np.float64)
        nn_sd = max(float(np.std(nn_v)), 1e-4)
        pr_sd = max(float(np.std(pr_v)), 1e-4)
        # Preserve directional level while aligning scale across NN & TSMOM
        nn_norm = nn_v / nn_sd
        pr_norm = pr_v / pr_sd
        blended[d, m] = (1.0 - w_prior) * nn_norm + w_prior * pr_norm
    return blended


def compute_cta_target_weights(
    scores_row: np.ndarray,
    vol_row: np.ndarray,
    valid_row: np.ndarray,
    config: FuturesCTAConfig,
    previous_weights: Optional[np.ndarray] = None,
    vol_scale_multiplier: float = 1.0,
) -> np.ndarray:
    """Floored inverse-volatility risk-balanced CTA weights with hold buffer & 30% hard short cap."""
    n = len(scores_row)
    weights = np.zeros(n, dtype=np.float64)
    valid = valid_row & np.isfinite(scores_row) & np.isfinite(vol_row)
    if not np.any(valid):
        return weights

    # Floor volatility at 55% of cross-sectional median so ultra-low-vol ZT/ZF don't monopolize notional
    med_vol = float(np.median(vol_row[valid]))
    vol_floor = max(med_vol * 0.55, 2e-3)
    inv_vol = np.where(valid, 1.0 / np.maximum(vol_row, vol_floor), 0.0)

    entry_thr = float(config.signal_threshold)
    exit_thr = min(float(config.exit_threshold), entry_thr)
    effective_gross = min(float(config.max_gross_leverage), max(0.35, float(vol_scale_multiplier)))
    short_cap = min(max(0.0, float(config.max_short_ratio)), 0.30) * effective_gross
    long_cap = max(0.0, effective_gross - short_cap)

    prev_long = (previous_weights > 1e-6) if previous_weights is not None else np.zeros(n, dtype=bool)
    prev_short = (previous_weights < -1e-6) if previous_weights is not None else np.zeros(n, dtype=bool)

    long_idx = np.where(valid & ((scores_row >= entry_thr) | (prev_long & (scores_row >= exit_thr))))[0]
    if len(long_idx) > 0 and config.top_long_count > 0 and long_cap > 0.0:
        priority = scores_row[long_idx] + np.where(prev_long[long_idx], 0.10, 0.0)
        order = long_idx[np.argsort(-priority)][: int(config.top_long_count)]
        raw_l = np.maximum(scores_row[order], 0.05) * inv_vol[order]
        if raw_l.sum() > 1e-12:
            weights[order] = (raw_l / raw_l.sum()) * long_cap

    short_idx = np.where(valid & ((scores_row <= -entry_thr) | (prev_short & (scores_row <= -exit_thr))))[0]
    if len(short_idx) > 0 and config.top_short_count > 0 and short_cap > 0.0:
        priority = -scores_row[short_idx] + np.where(prev_short[short_idx], 0.10, 0.0)
        order = short_idx[np.argsort(-priority)][: int(config.top_short_count)]
        raw_s = np.maximum(-scores_row[order], 0.05) * inv_vol[order]
        if raw_s.sum() > 1e-12:
            weights[order] = -(raw_s / raw_s.sum()) * short_cap

    short_sum = float(np.sum(np.abs(weights[weights < 0.0])))
    if short_sum > short_cap + 1e-9:
        weights[weights < 0.0] *= short_cap / short_sum
    gross_sum = float(np.sum(np.abs(weights)))
    if gross_sum > effective_gross + 1e-9:
        weights *= effective_gross / gross_sum
    return weights


def run_cta_backtest(
    panel: Dict[str, np.ndarray],
    oos_scores: np.ndarray,
    oos_valid_days: np.ndarray,
    config: FuturesCTAConfig,
) -> Dict[str, object]:
    """Multi-year daily CTA swing backtest with tiered IBKR costs, 30% short cap, and yearly breakdown."""
    dates = panel["dates"]
    years = panel["years"]
    symbols = [str(s) for s in panel["symbols"]]
    realized_vol = panel["realized_vol"]
    valid_price = panel["valid_price"]
    next_ret = panel["next_day_ret"]
    next_valid = panel["next_day_valid"]

    n_assets = len(symbols)
    if config.use_tiered_cost:
        cost_vec = np.array([CTA_TIERED_COST_BPS.get(s, float(config.transaction_cost_bps)) / 10000.0 for s in symbols])
    else:
        cost_vec = np.full(n_assets, float(config.transaction_cost_bps) / 10000.0)
    avg_cost_bps = float(np.mean(cost_vec)) * 10000.0

    oos_idx = np.where(oos_valid_days)[0]
    reb_step = max(1, int(config.rebalance_every_days))
    combined_scores = _blend_nn_with_tsmom_prior(
        nn_scores=oos_scores,
        tsmom_prior=panel.get("tsmom_prior"),
        valid_mask=valid_price,
        blend_weight=float(getattr(config, "tsmom_blend_weight", 0.0)),
    )

    cur_w = np.zeros(n_assets, dtype=np.float64)
    net_rets: List[float] = []
    gross_rets: List[float] = []
    bench_rets: List[float] = []
    turnovers: List[float] = []
    short_exps: List[float] = []
    short_ratios: List[float] = []
    gross_exps: List[float] = []
    per_asset_net = np.zeros(n_assets, dtype=np.float64)
    yearly_rets: Dict[int, List[float]] = {}
    target_vol = float(getattr(config, "target_ann_vol", 0.0))

    for step_i, d in enumerate(oos_idx):
        if step_i % reb_step == 0:
            # Causal portfolio volatility targeting using strictly past realized portfolio returns
            if target_vol > 0.0 and len(net_rets) >= 20:
                past_20_vol = float(np.std(net_rets[-20:], ddof=1)) * np.sqrt(252.0)
                past_gross = max(float(np.mean(gross_exps[-20:])), 0.35)
                unit_vol = max(past_20_vol / past_gross, 0.04)
                vol_mult = min(float(config.max_gross_leverage), max(0.50, target_vol / unit_vol))
            else:
                vol_mult = min(float(config.max_gross_leverage), 1.0)
            tgt_w = compute_cta_target_weights(
                scores_row=combined_scores[d],
                vol_row=realized_vol[d],
                valid_row=valid_price[d] & next_valid[d],
                config=config,
                previous_weights=cur_w,
                vol_scale_multiplier=vol_mult,
            )
        else:
            tgt_w = cur_w.copy()

        dw = np.abs(tgt_w - cur_w)
        turn = float(np.sum(dw))
        asset_cost = dw * cost_vec
        cur_w = tgt_w

        r_vec = np.where(next_valid[d], next_ret[d], 0.0)
        a_pnl = cur_w * r_vec
        g_ret = float(np.sum(a_pnl))
        n_ret = g_ret - float(np.sum(asset_cost))

        # Equal-weight inverse-vol long-only benchmark across active futures
        active_m = valid_price[d] & next_valid[d]
        if np.any(active_m):
            iv = 1.0 / np.maximum(realized_vol[d, active_m], 1e-3)
            b_ret = float(np.sum((iv / iv.sum()) * r_vec[active_m]))
        else:
            b_ret = 0.0

        gross_e = float(np.sum(np.abs(cur_w)))
        short_e = float(np.sum(np.abs(cur_w[cur_w < 0.0])))
        net_rets.append(n_ret)
        gross_rets.append(g_ret)
        bench_rets.append(b_ret)
        turnovers.append(turn)
        gross_exps.append(gross_e)
        short_exps.append(short_e)
        short_ratios.append(short_e / max(gross_e, 1e-9) if gross_e > 1e-6 else 0.0)
        per_asset_net += a_pnl - asset_cost
        yearly_rets.setdefault(int(years[d]), []).append(n_ret)

    r_arr = np.asarray(net_rets, dtype=np.float64)
    g_arr = np.asarray(gross_rets, dtype=np.float64)
    b_arr = np.asarray(bench_rets, dtype=np.float64)
    n_days = len(r_arr)

    def _stats(arr: np.ndarray) -> Tuple[float, float, float, float, float]:
        eq = np.cumprod(1.0 + arr)
        tot = float(eq[-1] - 1.0)
        yrs = max(len(arr) / 252.0, 1e-6)
        cagr = float(eq[-1] ** (1.0 / yrs) - 1.0) if eq[-1] > 0 else -1.0
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        vol = sd * np.sqrt(252.0)
        sh = float((np.mean(arr) / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0
        pk = np.maximum.accumulate(eq)
        mdd = float(np.min(eq / np.maximum(pk, 1e-12) - 1.0))
        return tot, cagr, vol, sh, mdd

    net_tot, net_cagr, net_vol, net_sh, net_mdd = _stats(r_arr)
    g_tot, g_cagr, _, g_sh, _ = _stats(g_arr)
    b_tot, b_cagr, b_vol, b_sh, b_mdd = _stats(b_arr)

    down = r_arr[r_arr < 0.0]
    d_sd = float(np.std(down, ddof=1)) if len(down) > 1 else 0.0
    sortino = float((np.mean(r_arr) / d_sd) * np.sqrt(252.0)) if d_sd > 1e-12 else 0.0
    calmar = float(net_cagr / abs(net_mdd)) if abs(net_mdd) > 1e-9 else 0.0

    # OOS IC (both combined & pure NN)
    eval_m = panel["y_valid"][oos_idx] & np.isfinite(combined_scores[oos_idx])
    p_f = combined_scores[oos_idx][eval_m]
    t_f = panel["y_scaled"][oos_idx][eval_m]
    oos_ic = float(np.corrcoef(p_f, t_f)[0, 1]) if (len(p_f) > 20 and np.std(p_f) > 1e-8) else 0.0

    yearly_table = {}
    for yr in sorted(yearly_rets.keys()):
        ya = np.asarray(yearly_rets[yr], dtype=np.float64)
        ytot, _, _, ysh, ymdd = _stats(ya)
        yearly_table[str(yr)] = {
            "return_pct": round(ytot * 100.0, 2),
            "sharpe": round(ysh, 2),
            "max_dd_pct": round(ymdd * 100.0, 2),
        }

    return {
        "oos_start_date": str(dates[oos_idx[0]]),
        "oos_end_date": str(dates[oos_idx[-1]]),
        "trading_days": n_days,
        "oos_global_ic": round(oos_ic, 5),
        "net_total_return_pct": round(net_tot * 100.0, 2),
        "net_cagr_pct": round(net_cagr * 100.0, 2),
        "net_ann_vol_pct": round(net_vol * 100.0, 2),
        "net_sharpe": round(net_sh, 3),
        "net_sortino": round(sortino, 3),
        "max_drawdown_pct": round(net_mdd * 100.0, 2),
        "calmar_ratio": round(calmar, 3),
        "daily_win_rate_pct": round(float((r_arr > 0).mean()) * 100.0, 2),
        "gross_total_return_pct": round(g_tot * 100.0, 2),
        "gross_cagr_pct": round(g_cagr * 100.0, 2),
        "gross_sharpe": round(g_sh, 3),
        "benchmark_invvol_cagr_pct": round(b_cagr * 100.0, 2),
        "benchmark_invvol_sharpe": round(b_sh, 3),
        "benchmark_invvol_maxdd_pct": round(b_mdd * 100.0, 2),
        "avg_daily_turnover": round(float(np.mean(turnovers)), 3),
        "avg_gross_exposure": round(float(np.mean(gross_exps)), 3),
        "max_short_exposure": round(float(np.max(short_ratios)), 3),
        "transaction_cost_bps": round(avg_cost_bps, 2),
        "yearly_performance": yearly_table,
        "per_asset_net_pnl_pct": {
            s: round(float(v) * 100.0, 2)
            for s, v in sorted(zip(symbols, per_asset_net), key=lambda x: x[1], reverse=True)
        },
    }


def run_cta_walk_forward_and_train_final(
    panel: Dict[str, np.ndarray],
    config: FuturesCTAConfig,
) -> Dict[str, object]:
    """Run expanding-window yearly purged walk-forward (2012..2026) and train final ensemble."""
    t0 = time.time()
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(config.device if (config.device == "cuda" and torch.cuda.is_available()) else "cpu")
    gpu_panel = GPUDailyPanel(panel=panel, device=device, use_bf16=config.use_bf16)

    years = panel["years"]
    all_valid_days = np.where(panel["y_valid"].any(axis=1))[0]
    min_day = max(int(config.lookback_bars) + 10, 140)
    all_valid_days = all_valid_days[all_valid_days >= min_day]

    oos_years = sorted({int(y) for y in years[all_valid_days] if int(y) >= int(config.oos_start_year)})
    print(
        f"[futures-cta] device={device} | OOS years={oos_years[0]}..{oos_years[-1]} ({len(oos_years)} folds) | "
        f"seeds={config.ensemble_seeds} | N={gpu_panel.num_assets} | F={gpu_panel.num_features}",
        flush=True,
    )

    oos_scores = np.zeros((gpu_panel.num_days, gpu_panel.num_assets), dtype=np.float32)
    oos_valid_days = np.zeros(gpu_panel.num_days, dtype=bool)
    fold_summaries: List[Dict[str, object]] = []
    purge = int(config.purge_gap_days)

    for test_year in oos_years:
        test_idx = all_valid_days[years[all_valid_days] == test_year]
        if len(test_idx) < 10:
            continue
        first_test = int(test_idx[0])
        val_mask = (years[all_valid_days] >= test_year - int(config.val_years)) & (all_valid_days <= first_test - purge)
        val_idx = all_valid_days[val_mask]
        if len(val_idx) < 40:
            continue
        first_val = int(val_idx[0])
        train_idx = all_valid_days[all_valid_days <= first_val - purge]
        if len(train_idx) < 400:
            continue

        pred_accum = np.zeros((len(test_idx), gpu_panel.num_assets), dtype=np.float64)
        vics: List[float] = []
        for s_i in range(config.ensemble_seeds):
            seed = config.base_seed + test_year * 10 + s_i
            model, vic = train_one_cta_seed(config, gpu_panel, panel, train_idx, val_idx, seed)
            vics.append(vic)
            pred_accum += predict_daily_scores(model, gpu_panel, test_idx, config)

        fold_pred = (pred_accum / max(config.ensemble_seeds, 1)).astype(np.float32)
        oos_scores[test_idx] = fold_pred
        oos_valid_days[test_idx] = True

        fm = panel["y_valid"][test_idx]
        pf = fold_pred[fm]
        tf = panel["y_scaled"][test_idx][fm]
        tic = float(np.corrcoef(pf, tf)[0, 1]) if (len(pf) > 20 and np.std(pf) > 1e-8) else 0.0
        print(
            f"  [year {test_year}] train={len(train_idx):,} val={len(val_idx):,} test={len(test_idx):,} | "
            f"val_ic={float(np.mean(vics)):+.4f} | test_ic={tic:+.4f}",
            flush=True,
        )
        fold_summaries.append(
            {"year": test_year, "mean_val_ic": round(float(np.mean(vics)), 5), "test_ic": round(tic, 5)}
        )

    metrics = run_cta_backtest(panel=panel, oos_scores=oos_scores, oos_valid_days=oos_valid_days, config=config)
    np.save(out_dir / "oos_scores.npy", oos_scores)
    np.save(out_dir / "oos_valid_days.npy", oos_valid_days)

    # Train final production ensemble on full 26-year history
    print("\n[futures-cta] training final 26-year production ensemble...", flush=True)
    final_val_idx = all_valid_days[-252:]
    final_train_idx = all_valid_days[all_valid_days <= int(final_val_idx[0]) - purge]
    final_states = []
    final_vics = []
    for s_i in range(config.ensemble_seeds):
        seed = config.base_seed + 9000 + s_i
        model, vic = train_one_cta_seed(config, gpu_panel, panel, final_train_idx, final_val_idx, seed)
        final_states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
        final_vics.append(vic)

    ckpt_path = out_dir / "final_model.pt"
    torch.save(
        {
            "config": asdict(config),
            "symbols": [str(s) for s in panel["symbols"]],
            "feature_names": [str(f) for f in panel["feature_names"]],
            "num_assets": gpu_panel.num_assets,
            "num_features": gpu_panel.num_features,
            "ensemble_states": final_states,
            "final_val_ics": final_vics,
        },
        ckpt_path,
    )

    # Latest swing signal
    last_d = gpu_panel.num_days - 1
    sc_acc = np.zeros((1, gpu_panel.num_assets), dtype=np.float64)
    for st in final_states:
        m = IntradayFuturesTransformer(gpu_panel.num_assets, gpu_panel.num_features, config).to(device)
        m.load_state_dict(st)
        sc_acc += predict_daily_scores(m, gpu_panel, np.array([last_d], dtype=np.int64), config)
    latest_sc = sc_acc[0] / max(len(final_states), 1)
    latest_w = compute_cta_target_weights(latest_sc, panel["realized_vol"][last_d], panel["valid_price"][last_d], config)
    symbols = [str(s) for s in panel["symbols"]]
    latest_sig = {
        "date": str(panel["dates"][last_d]),
        "scores": {s: round(float(v), 4) for s, v in zip(symbols, latest_sc)},
        "target_weights": {s: round(float(w), 4) for s, w in zip(symbols, latest_w) if abs(float(w)) > 1e-6},
    }
    (out_dir / "latest_signal.json").write_text(json.dumps(latest_sig, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "config": asdict(config),
        "folds": fold_summaries,
        "backtest": metrics,
        "final_val_ics": [round(v, 5) for v in final_vics],
        "latest_signal": latest_sig,
    }
    (out_dir / "backtest_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[futures-cta] saved checkpoint & summary -> {out_dir}", flush=True)
    return report
