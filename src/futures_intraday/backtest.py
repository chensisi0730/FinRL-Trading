"""Strictly zero-overnight intraday futures portfolio backtester (30% max short cap)."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .config import FuturesIntradayConfig, TIERED_COST_BPS_BY_SYMBOL


def compute_target_intraday_weights(
    scores_row: np.ndarray,
    realized_vol_row: np.ndarray,
    valid_mask_row: np.ndarray,
    config: FuturesIntradayConfig,
    previous_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Map model scores at one intraday bar to volatility-balanced long/short weights with hold buffer.

    Guarantees:
    - Sum of long weights + sum of |short weights| <= ``config.max_gross_leverage``
    - Sum of |short weights| <= ``min(config.max_short_ratio, 0.30) * config.max_gross_leverage``
    - Existing positions remain eligible as long as score stays beyond ``exit_threshold`` (cuts turnover).
    """
    num_assets = len(scores_row)
    weights = np.zeros(num_assets, dtype=np.float64)

    valid = valid_mask_row & np.isfinite(scores_row) & np.isfinite(realized_vol_row)
    if not np.any(valid):
        return weights

    inv_vol = np.where(valid, 1.0 / np.maximum(realized_vol_row, 2e-4), 0.0)
    entry_thr = float(config.signal_threshold)
    exit_thr = min(float(config.exit_threshold), entry_thr)
    max_gross = float(config.max_gross_leverage)
    short_cap = min(max(0.0, float(config.max_short_ratio)), 0.30) * max_gross
    long_cap = max(0.0, max_gross - short_cap)

    prev_long = (previous_weights > 1e-6) if previous_weights is not None else np.zeros(num_assets, dtype=bool)
    prev_short = (previous_weights < -1e-6) if previous_weights is not None else np.zeros(num_assets, dtype=bool)

    # Long candidates: new entries >= entry_thr OR existing longs staying >= exit_thr
    long_eligible = valid & ((scores_row >= entry_thr) | (prev_long & (scores_row >= exit_thr)))
    long_idx = np.where(long_eligible)[0]
    if len(long_idx) > 0 and config.top_long_count > 0 and long_cap > 0.0:
        # Slight hysteresis bonus (+0.08) for existing holdings to prevent flip-flopping
        priority = scores_row[long_idx] + np.where(prev_long[long_idx], 0.08, 0.0)
        order = long_idx[np.argsort(-priority)][: int(config.top_long_count)]
        raw_long = np.maximum(scores_row[order], 0.05) * inv_vol[order]
        if raw_long.sum() > 1e-12:
            conviction = min(1.0, float(np.mean(np.maximum(scores_row[order], 0.0))) / max(entry_thr * 1.8, 0.35))
            weights[order] = (raw_long / raw_long.sum()) * (long_cap * max(0.45, conviction))

    # Short candidates: new entries <= -entry_thr OR existing shorts staying <= -exit_thr (hard 30% cap)
    short_eligible = valid & ((scores_row <= -entry_thr) | (prev_short & (scores_row <= -exit_thr)))
    short_idx = np.where(short_eligible)[0]
    if len(short_idx) > 0 and config.top_short_count > 0 and short_cap > 0.0:
        priority = -scores_row[short_idx] + np.where(prev_short[short_idx], 0.08, 0.0)
        order = short_idx[np.argsort(-priority)][: int(config.top_short_count)]
        raw_short = np.maximum(-scores_row[order], 0.05) * inv_vol[order]
        if raw_short.sum() > 1e-12:
            conviction = min(1.0, float(np.mean(np.maximum(-scores_row[order], 0.0))) / max(entry_thr * 1.8, 0.35))
            weights[order] = -(raw_short / raw_short.sum()) * (short_cap * max(0.45, conviction))

    # Final safety guard on leverage and 30% short cap
    short_sum = float(np.sum(np.abs(weights[weights < 0.0])))
    if short_sum > short_cap + 1e-9:
        weights[weights < 0.0] *= short_cap / short_sum
    gross_sum = float(np.sum(np.abs(weights)))
    if gross_sum > max_gross + 1e-9:
        weights *= max_gross / gross_sum
    return weights


def run_intraday_backtest(
    panel: Dict[str, np.ndarray],
    oos_scores: np.ndarray,
    oos_valid_bars: np.ndarray,
    config: FuturesIntradayConfig,
) -> Dict[str, object]:
    """Simulate strictly zero-overnight intraday futures trading across OOS bars.

    Every trading day forces all positions flat ``flatten_bars_before_close`` bars before close.
    Overnight returns are NEVER applied and ``overnight_position_violations`` is strictly asserted 0.
    """
    num_bars, num_assets = oos_scores.shape
    session_ids = panel["session_ids"]
    session_dates = panel["session_dates"]
    bar_in_session = panel["bar_in_session"]
    bars_remaining = panel["bars_remaining_in_session"]
    realized_vol = panel["realized_vol"]
    valid_price = panel["valid_price"]
    next_bar_ret = panel["next_bar_ret"]
    next_bar_valid = panel["next_bar_valid"]
    symbols = [str(sym) for sym in panel["symbols"]]

    if config.use_tiered_cost:
        cost_rate_vec = np.array(
            [TIERED_COST_BPS_BY_SYMBOL.get(sym, float(config.transaction_cost_bps)) / 10000.0 for sym in symbols],
            dtype=np.float64,
        )
    else:
        cost_rate_vec = np.full(num_assets, float(config.transaction_cost_bps) / 10000.0, dtype=np.float64)
    effective_avg_cost_bps = float(np.mean(cost_rate_vec)) * 10000.0
    flatten_before = max(1, int(config.flatten_bars_before_close))
    min_open_bars = max(0, int(config.min_bars_after_open))
    rebalance_step = max(1, int(config.rebalance_every_bars))

    current_weights = np.zeros(num_assets, dtype=np.float64)
    bar_net_returns = np.zeros(num_bars, dtype=np.float64)
    bar_gross_returns = np.zeros(num_bars, dtype=np.float64)
    bar_turnover = np.zeros(num_bars, dtype=np.float64)
    bar_gross_exposure = np.zeros(num_bars, dtype=np.float64)
    bar_short_exposure = np.zeros(num_bars, dtype=np.float64)
    per_asset_pnl = np.zeros(num_assets, dtype=np.float64)
    per_asset_net_pnl = np.zeros(num_assets, dtype=np.float64)

    overnight_violations = 0
    active_sessions: List[str] = []
    daily_returns_map: Dict[str, float] = {}
    daily_turnover_map: Dict[str, float] = {}

    oos_indices = np.where(oos_valid_bars)[0]
    if len(oos_indices) == 0:
        return {"error": "No valid OOS bars to backtest."}

    allow_overnight = bool(config.allow_overnight)
    for step_counter, t in enumerate(oos_indices):
        if allow_overnight:
            if step_counter % rebalance_step == 0:
                target_weights = compute_target_intraday_weights(
                    scores_row=oos_scores[t],
                    realized_vol_row=realized_vol[t],
                    valid_mask_row=valid_price[t] & next_bar_valid[t],
                    config=config,
                    previous_weights=current_weights,
                )
            else:
                target_weights = current_weights.copy()
        else:
            # At session start, enforce flat starting state (zero overnight carryover)
            if bar_in_session[t] == 0:
                current_weights[:] = 0.0

            # Decide target weights
            if bars_remaining[t] <= flatten_before:
                # Mandatory end-of-day flatten: 100% flat before close
                target_weights = np.zeros(num_assets, dtype=np.float64)
            elif bar_in_session[t] < min_open_bars:
                target_weights = np.zeros(num_assets, dtype=np.float64)
            elif (bar_in_session[t] - min_open_bars) % rebalance_step == 0:
                target_weights = compute_target_intraday_weights(
                    scores_row=oos_scores[t],
                    realized_vol_row=realized_vol[t],
                    valid_mask_row=valid_price[t] & next_bar_valid[t],
                    config=config,
                    previous_weights=current_weights,
                )
            else:
                target_weights = current_weights.copy()

        delta_w = np.abs(target_weights - current_weights)
        turnover = float(np.sum(delta_w))
        asset_cost = delta_w * cost_rate_vec
        trade_cost = float(np.sum(asset_cost))
        current_weights = target_weights

        # Strictly verify zero overnight position at end-of-session bar when allow_overnight=False
        if (not allow_overnight) and bars_remaining[t] == 0 and float(np.sum(np.abs(current_weights))) > 1e-9:
            overnight_violations += 1

        # Realize strictly same-session next-bar return (overnight return is masked to 0)
        safe_next_ret = np.where(next_bar_valid[t], next_bar_ret[t], 0.0)
        asset_bar_pnl = current_weights * safe_next_ret
        gross_ret = float(np.sum(asset_bar_pnl))
        net_ret = gross_ret - trade_cost

        bar_gross_returns[t] = gross_ret
        bar_net_returns[t] = net_ret
        bar_turnover[t] = turnover
        bar_gross_exposure[t] = float(np.sum(np.abs(current_weights)))
        bar_short_exposure[t] = float(np.sum(np.abs(current_weights[current_weights < 0.0])))
        per_asset_pnl += asset_bar_pnl
        per_asset_net_pnl += asset_bar_pnl - asset_cost

        s_date = str(session_dates[t])
        if s_date not in daily_returns_map:
            daily_returns_map[s_date] = 0.0
            daily_turnover_map[s_date] = 0.0
            active_sessions.append(s_date)
        # Compound bar returns inside the same session
        daily_returns_map[s_date] = (1.0 + daily_returns_map[s_date]) * (1.0 + net_ret) - 1.0
        daily_turnover_map[s_date] += turnover

    if not allow_overnight:
        assert overnight_violations == 0, f"Zero-overnight invariant violated {overnight_violations} times!"

    daily_ret_arr = np.array([daily_returns_map[d] for d in active_sessions], dtype=np.float64)
    daily_turn_arr = np.array([daily_turnover_map[d] for d in active_sessions], dtype=np.float64)
    num_days = len(daily_ret_arr)

    equity_curve = np.cumprod(1.0 + daily_ret_arr)
    total_return = float(equity_curve[-1] - 1.0) if num_days > 0 else 0.0
    years = max(num_days / 252.0, 1e-6)
    cagr = float((equity_curve[-1] ** (1.0 / years)) - 1.0) if (num_days > 0 and equity_curve[-1] > 0) else -1.0

    daily_std = float(np.std(daily_ret_arr, ddof=1)) if num_days > 1 else 0.0
    ann_vol = daily_std * np.sqrt(252.0)
    sharpe = float((np.mean(daily_ret_arr) / daily_std) * np.sqrt(252.0)) if daily_std > 1e-12 else 0.0

    downside = daily_ret_arr[daily_ret_arr < 0.0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = float((np.mean(daily_ret_arr) / downside_std) * np.sqrt(252.0)) if downside_std > 1e-12 else 0.0

    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve / np.maximum(running_peak, 1e-12)) - 1.0
    max_drawdown = float(np.min(drawdowns)) if num_days > 0 else 0.0
    calmar = float(cagr / abs(max_drawdown)) if abs(max_drawdown) > 1e-9 else 0.0

    active_days = daily_ret_arr[np.abs(daily_ret_arr) > 1e-9]
    daily_win_rate = float((active_days > 0.0).mean()) if len(active_days) > 0 else 0.0

    # Gross (pre-cost) equity check for transparency
    gross_daily_map: Dict[str, float] = {}
    for t in oos_indices:
        d = str(session_dates[t])
        gross_daily_map[d] = (1.0 + gross_daily_map.get(d, 0.0)) * (1.0 + bar_gross_returns[t]) - 1.0
    gross_daily_arr = np.array([gross_daily_map[d] for d in active_sessions], dtype=np.float64)
    gross_total_return = float(np.prod(1.0 + gross_daily_arr) - 1.0) if num_days > 0 else 0.0
    gross_std = float(np.std(gross_daily_arr, ddof=1)) if num_days > 1 else 0.0
    gross_sharpe = float((np.mean(gross_daily_arr) / gross_std) * np.sqrt(252.0)) if gross_std > 1e-12 else 0.0

    # OOS IC & directional accuracy on valid same-session targets
    y_scaled = panel["y_scaled"]
    y_valid = panel["y_valid"]
    eval_mask = y_valid[oos_indices] & np.isfinite(oos_scores[oos_indices])
    pred_flat = oos_scores[oos_indices][eval_mask]
    targ_flat = y_scaled[oos_indices][eval_mask]
    if len(pred_flat) > 10 and np.std(pred_flat) > 1e-9 and np.std(targ_flat) > 1e-9:
        oos_global_ic = float(np.corrcoef(pred_flat, targ_flat)[0, 1])
        high_conf_mask = np.abs(pred_flat) >= float(config.signal_threshold)
        directional_acc = (
            float((np.sign(pred_flat[high_conf_mask]) == np.sign(targ_flat[high_conf_mask])).mean())
            if np.any(high_conf_mask)
            else 0.0
        )
    else:
        oos_global_ic = 0.0
        directional_acc = 0.0

    asset_attribution = {
        sym: round(float(pnl) * 100.0, 3)
        for sym, pnl in sorted(zip(symbols, per_asset_pnl), key=lambda x: x[1], reverse=True)
    }
    asset_net_attribution = {
        sym: round(float(pnl) * 100.0, 3)
        for sym, pnl in sorted(zip(symbols, per_asset_net_pnl), key=lambda x: x[1], reverse=True)
    }

    return {
        "oos_start_date": active_sessions[0],
        "oos_end_date": active_sessions[-1],
        "trading_days": num_days,
        "oos_bars": int(len(oos_indices)),
        "overnight_position_violations": overnight_violations,
        "oos_global_ic": round(oos_global_ic, 5),
        "high_conf_directional_accuracy": round(directional_acc, 4),
        "net_total_return_pct": round(total_return * 100.0, 2),
        "net_cagr_pct": round(cagr * 100.0, 2),
        "net_ann_vol_pct": round(ann_vol * 100.0, 2),
        "net_sharpe": round(sharpe, 3),
        "net_sortino": round(sortino, 3),
        "max_drawdown_pct": round(max_drawdown * 100.0, 2),
        "calmar_ratio": round(calmar, 3),
        "daily_win_rate_pct": round(daily_win_rate * 100.0, 2),
        "gross_total_return_pct": round(gross_total_return * 100.0, 2),
        "gross_sharpe": round(gross_sharpe, 3),
        "avg_daily_turnover": round(float(np.mean(daily_turn_arr)), 3),
        "avg_gross_exposure": round(float(np.mean(bar_gross_exposure[oos_indices])), 3),
        "max_short_exposure": round(float(np.max(bar_short_exposure[oos_indices])), 3),
        "transaction_cost_bps": round(effective_avg_cost_bps, 2),
        "use_tiered_cost": bool(config.use_tiered_cost),
        "per_asset_gross_pnl_pct": asset_attribution,
        "per_asset_net_pnl_pct": asset_net_attribution,
    }
