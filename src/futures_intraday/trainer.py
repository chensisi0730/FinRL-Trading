"""GPU-resident purged walk-forward trainer and live intraday signal generator for futures."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from .backtest import compute_target_intraday_weights, run_intraday_backtest
from .config import FuturesIntradayConfig
from .model import IntradayFuturesTransformer, compute_intraday_futures_loss


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GPUIntradayPanel:
    """Keep the entire intraday futures panel resident in GPU VRAM for zero-bottleneck training."""

    def __init__(self, panel: Dict[str, np.ndarray], device: torch.device, use_bf16: bool) -> None:
        self.device = device
        feat_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
        self.features = torch.from_numpy(panel["features"]).to(device=device, dtype=feat_dtype)  # [T, N, F]
        self.y_scaled = torch.from_numpy(panel["y_scaled"]).to(device=device, dtype=torch.float32)
        self.y_valid = torch.from_numpy(panel["y_valid"]).to(device=device, dtype=torch.bool)
        self.y_aux_scaled = torch.from_numpy(panel["y_aux_scaled"]).to(device=device, dtype=torch.float32)
        self.y_aux_valid = torch.from_numpy(panel["y_aux_valid"]).to(device=device, dtype=torch.bool)
        self.num_bars, self.num_assets, self.num_features = self.features.shape

    def gather_windows(self, bar_indices: torch.Tensor, lookback: int) -> torch.Tensor:
        """Gather causal lookback windows [B, N, L, F] directly on GPU."""
        offsets = torch.arange(-lookback + 1, 1, device=self.device)
        idx_grid = bar_indices.unsqueeze(1) + offsets.unsqueeze(0)  # [B, L]
        windows = self.features[idx_grid]  # [B, L, N, F]
        return windows.permute(0, 2, 1, 3).contiguous()


@torch.no_grad()
def predict_scores(
    model: IntradayFuturesTransformer,
    gpu_panel: GPUIntradayPanel,
    bar_indices: np.ndarray,
    config: FuturesIntradayConfig,
) -> np.ndarray:
    """Run batched GPU inference and return [len(bar_indices), N] float32 scores."""
    model.eval()
    output = np.zeros((len(bar_indices), gpu_panel.num_assets), dtype=np.float32)
    batch_size = max(128, int(config.batch_size) * 2)
    use_autocast = config.use_bf16 and gpu_panel.device.type == "cuda"

    for start in range(0, len(bar_indices), batch_size):
        chunk = bar_indices[start : start + batch_size]
        idx_t = torch.from_numpy(chunk).to(device=gpu_panel.device, dtype=torch.long)
        windows = gpu_panel.gather_windows(idx_t, config.lookback_bars)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
            main_scores, _ = model(windows)
        output[start : start + len(chunk)] = main_scores.float().cpu().numpy()
    return output


def _eval_validation_ic(
    model: IntradayFuturesTransformer,
    gpu_panel: GPUIntradayPanel,
    val_indices: np.ndarray,
    panel: Dict[str, np.ndarray],
    config: FuturesIntradayConfig,
) -> float:
    preds = predict_scores(model, gpu_panel, val_indices, config)
    targets = panel["y_scaled"][val_indices]
    valid = panel["y_valid"][val_indices]
    p_flat = preds[valid]
    t_flat = targets[valid]
    if len(p_flat) < 20 or np.std(p_flat) < 1e-8 or np.std(t_flat) < 1e-8:
        return 0.0
    return float(np.corrcoef(p_flat, t_flat)[0, 1])


def train_single_model(
    config: FuturesIntradayConfig,
    gpu_panel: GPUIntradayPanel,
    panel: Dict[str, np.ndarray],
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    seed: int,
    log_prefix: str = "",
) -> Tuple[IntradayFuturesTransformer, float]:
    """Train one IntradayFuturesTransformer seed with early stopping on purged validation IC."""
    _seed_everything(seed)
    model = IntradayFuturesTransformer(
        num_assets=gpu_panel.num_assets,
        num_features=gpu_panel.num_features,
        config=config,
    ).to(gpu_panel.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    batch_size = min(int(config.batch_size), max(32, len(train_indices)))
    steps_per_epoch = max(1, len(train_indices) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.epochs * steps_per_epoch),
        eta_min=config.learning_rate * 0.05,
    )

    train_t = torch.from_numpy(train_indices).to(device=gpu_panel.device, dtype=torch.long)
    use_autocast = config.use_bf16 and gpu_panel.device.type == "cuda"

    best_val_ic = -1e9
    best_state = None
    stale_epochs = 0

    for epoch in range(config.epochs):
        model.train()
        perm = train_t[torch.randperm(len(train_t), device=gpu_panel.device)]
        loss_accum = 0.0

        for step_idx in range(steps_per_epoch):
            batch_bars = perm[step_idx * batch_size : (step_idx + 1) * batch_size]
            windows = gpu_panel.gather_windows(batch_bars, config.lookback_bars)
            if config.feature_noise_std > 0.0:
                windows = windows + config.feature_noise_std * torch.randn_like(windows)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                main_scores, aux_scores = model(windows)
            loss = compute_intraday_futures_loss(
                main_scores=main_scores.float(),
                aux_scores=aux_scores.float(),
                main_targets=gpu_panel.y_scaled[batch_bars],
                aux_targets=gpu_panel.y_aux_scaled[batch_bars],
                main_mask=gpu_panel.y_valid[batch_bars],
                aux_mask=gpu_panel.y_aux_valid[batch_bars],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()
            loss_accum += float(loss.detach().item())

        val_ic = _eval_validation_ic(model, gpu_panel, val_indices, panel, config)
        if val_ic > best_val_ic + 1e-4:
            best_val_ic = val_ic
            stale_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"{log_prefix} seed={seed} best_val_ic={best_val_ic:+.4f} (ep={epoch + 1})", flush=True)
    return model, best_val_ic


def build_purged_walk_forward_folds(
    panel: Dict[str, np.ndarray],
    config: FuturesIntradayConfig,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Construct chronological expanding-window walk-forward folds with strict purge gaps."""
    num_bars = len(panel["timestamps"])
    valid_row_mask = panel["y_valid"].any(axis=1)
    # Require full lookback history and expanding z-score warmup (250 bars)
    start_bar = max(int(config.lookback_bars) + 10, 250)
    eligible_bars = np.where(valid_row_mask)[0]
    eligible_bars = eligible_bars[eligible_bars >= start_bar]

    total_eligible = len(eligible_bars)
    if total_eligible < 1000:
        raise RuntimeError(f"Insufficient eligible intraday bars ({total_eligible}) for walk-forward training.")

    min_train_pos = int(total_eligible * float(config.min_train_ratio))
    oos_span = total_eligible - min_train_pos
    num_folds = max(1, int(config.walk_forward_folds))
    fold_step = max(1, oos_span // num_folds)
    purge = int(config.purge_gap_bars)

    folds: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for fold_idx in range(num_folds):
        test_start_pos = min_train_pos + fold_idx * fold_step
        test_end_pos = total_eligible if (fold_idx == num_folds - 1) else min(total_eligible, test_start_pos + fold_step)
        if test_start_pos >= test_end_pos:
            continue

        test_indices = eligible_bars[test_start_pos:test_end_pos]
        test_first_bar = int(test_indices[0])

        # Train + Val strictly end at least `purge` bars before `test_first_bar`
        train_val_pool = eligible_bars[eligible_bars <= (test_first_bar - purge)]
        val_size = max(200, int(len(train_val_pool) * float(config.val_ratio_of_train)))
        val_indices = train_val_pool[-val_size:]
        val_first_bar = int(val_indices[0])
        train_indices = train_val_pool[train_val_pool <= (val_first_bar - purge)]

        if len(train_indices) >= 500 and len(val_indices) >= 100:
            folds.append((train_indices, val_indices, test_indices))
    return folds


def run_walk_forward_and_train_final(
    panel: Dict[str, np.ndarray],
    config: FuturesIntradayConfig,
) -> Dict[str, object]:
    """Run full purged walk-forward OOS evaluation, backtest, and train final ensemble model."""
    t0 = time.time()
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(config.device if (config.device == "cuda" and torch.cuda.is_available()) else "cpu")
    gpu_panel = GPUIntradayPanel(panel=panel, device=device, use_bf16=config.use_bf16)

    folds = build_purged_walk_forward_folds(panel, config)
    print(
        f"[futures-train] device={device} | folds={len(folds)} | seeds={config.ensemble_seeds} | "
        f"symbols={gpu_panel.num_assets} | features={gpu_panel.num_features} | "
        f"lookback={config.lookback_bars} horizon={config.prediction_horizon_bars}",
        flush=True,
    )

    num_bars, num_assets = gpu_panel.num_bars, gpu_panel.num_assets
    oos_scores = np.zeros((num_bars, num_assets), dtype=np.float32)
    oos_valid_bars = np.zeros(num_bars, dtype=bool)
    fold_summaries: List[Dict[str, object]] = []

    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(folds, 1):
        test_start_dt = str(panel["session_dates"][test_idx[0]])
        test_end_dt = str(panel["session_dates"][test_idx[-1]])
        print(
            f"\n[fold {fold_idx}/{len(folds)}] train={len(train_idx):,} val={len(val_idx):,} "
            f"test={len(test_idx):,} ({test_start_dt}..{test_end_dt})",
            flush=True,
        )

        fold_pred_accum = np.zeros((len(test_idx), num_assets), dtype=np.float64)
        val_ics: List[float] = []
        for s_idx in range(config.ensemble_seeds):
            seed = config.base_seed + fold_idx * 100 + s_idx
            model, vic = train_single_model(
                config=config,
                gpu_panel=gpu_panel,
                panel=panel,
                train_indices=train_idx,
                val_indices=val_idx,
                seed=seed,
                log_prefix=f"  [fold {fold_idx}]",
            )
            val_ics.append(vic)
            fold_pred_accum += predict_scores(model, gpu_panel, test_idx, config)

        fold_preds = (fold_pred_accum / max(config.ensemble_seeds, 1)).astype(np.float32)
        oos_scores[test_idx] = fold_preds
        oos_valid_bars[test_idx] = True

        # Compute fold OOS IC
        f_mask = panel["y_valid"][test_idx]
        p_f = fold_preds[f_mask]
        t_f = panel["y_scaled"][test_idx][f_mask]
        fold_test_ic = float(np.corrcoef(p_f, t_f)[0, 1]) if (len(p_f) > 20 and np.std(p_f) > 1e-8) else 0.0
        print(
            f"  [fold {fold_idx}] ensemble val_ic={float(np.mean(val_ics)):+.4f} | test_ic={fold_test_ic:+.4f}",
            flush=True,
        )
        fold_summaries.append(
            {
                "fold": fold_idx,
                "test_start": test_start_dt,
                "test_end": test_end_dt,
                "mean_val_ic": round(float(np.mean(val_ics)), 5),
                "test_ic": round(fold_test_ic, 5),
            }
        )

    # Run strictly zero-overnight OOS backtest
    backtest_metrics = run_intraday_backtest(
        panel=panel,
        oos_scores=oos_scores,
        oos_valid_bars=oos_valid_bars,
        config=config,
    )

    # Save OOS scores for instant parameter re-backtesting
    np.save(out_dir / "oos_scores.npy", oos_scores)
    np.save(out_dir / "oos_valid_bars.npy", oos_valid_bars)

    # Train final production ensemble on all eligible history
    print("\n[futures-train] training final production ensemble on full history...", flush=True)
    all_eligible = np.where(panel["y_valid"].any(axis=1))[0]
    all_eligible = all_eligible[all_eligible >= max(int(config.lookback_bars) + 10, 250)]
    final_val_size = max(300, int(len(all_eligible) * 0.12))
    final_val_idx = all_eligible[-final_val_size:]
    final_train_idx = all_eligible[all_eligible <= (int(final_val_idx[0]) - int(config.purge_gap_bars))]

    final_states = []
    final_val_ics = []
    for s_idx in range(config.ensemble_seeds):
        seed = config.base_seed + 900 + s_idx
        model, vic = train_single_model(
            config=config,
            gpu_panel=gpu_panel,
            panel=panel,
            train_indices=final_train_idx,
            val_indices=final_val_idx,
            seed=seed,
            log_prefix="  [final]",
        )
        final_states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
        final_val_ics.append(vic)

    checkpoint_path = out_dir / "final_model.pt"
    torch.save(
        {
            "config": asdict(config),
            "symbols": [str(s) for s in panel["symbols"]],
            "feature_names": [str(f) for f in panel["feature_names"]],
            "num_assets": gpu_panel.num_assets,
            "num_features": gpu_panel.num_features,
            "ensemble_states": final_states,
            "final_val_ics": final_val_ics,
        },
        checkpoint_path,
    )

    # Generate latest intraday signal from the saved ensemble
    latest_signal = generate_latest_signal(panel=panel, config=config, checkpoint_path=checkpoint_path)

    full_report = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "config": asdict(config),
        "folds": fold_summaries,
        "backtest": backtest_metrics,
        "final_val_ics": [round(v, 5) for v in final_val_ics],
        "latest_signal": latest_signal,
    }
    report_path = out_dir / "backtest_summary.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[futures-train] saved checkpoint -> {checkpoint_path}", flush=True)
    print(f"[futures-train] saved report     -> {report_path}", flush=True)
    return full_report


@torch.no_grad()
def generate_latest_signal(
    panel: Dict[str, np.ndarray],
    config: FuturesIntradayConfig,
    checkpoint_path: Path,
) -> Dict[str, object]:
    """Infer latest intraday target weights (enforcing end-of-day flat rule)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    device = torch.device(config.device if (config.device == "cuda" and torch.cuda.is_available()) else "cpu")
    gpu_panel = GPUIntradayPanel(panel=panel, device=device, use_bf16=config.use_bf16)

    last_bar = gpu_panel.num_bars - 1
    bar_idx_arr = np.array([last_bar], dtype=np.int64)
    score_accum = np.zeros((1, gpu_panel.num_assets), dtype=np.float64)

    for state_dict in ckpt["ensemble_states"]:
        model = IntradayFuturesTransformer(
            num_assets=int(ckpt["num_assets"]),
            num_features=int(ckpt["num_features"]),
            config=config,
        ).to(device)
        model.load_state_dict(state_dict)
        score_accum += predict_scores(model, gpu_panel, bar_idx_arr, config)

    latest_scores = (score_accum[0] / max(len(ckpt["ensemble_states"]), 1)).astype(np.float64)
    bars_rem = int(panel["bars_remaining_in_session"][last_bar])
    is_flatten_window = bars_rem <= int(config.flatten_bars_before_close)

    if is_flatten_window:
        target_weights = np.zeros(gpu_panel.num_assets, dtype=np.float64)
    else:
        target_weights = compute_target_intraday_weights(
            scores_row=latest_scores,
            realized_vol_row=panel["realized_vol"][last_bar],
            valid_mask_row=panel["valid_price"][last_bar],
            config=config,
        )

    symbols = [str(s) for s in panel["symbols"]]
    signal_payload = {
        "timestamp_ny": str(panel["timestamps"][last_bar]),
        "session_date": str(panel["session_dates"][last_bar]),
        "bars_remaining_in_session": bars_rem,
        "forced_flat_for_close": is_flatten_window,
        "scores": {sym: round(float(sc), 4) for sym, sc in zip(symbols, latest_scores)},
        "target_weights": {
            sym: round(float(w), 4) for sym, w in zip(symbols, target_weights) if abs(float(w)) > 1e-6
        },
    }
    out_path = Path(config.output_dir) / "latest_signal.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(signal_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return signal_payload
