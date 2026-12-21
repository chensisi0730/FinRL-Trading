"""Walk-forward training and out-of-sample evaluation."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from . import backtest
from .config import RLConfig
from .model import PortfolioNet, portfolio_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class WindowDataset(Dataset):
    """Sample i -> features [t-T+1 .. t], market state at t, next-day returns rets[t+1],
    and the per-asset eligibility mask at t (None in ETF mode)."""

    def __init__(self, feats, market, rets, eligible, indices, lookback: int):
        self.feats = feats
        self.market = market
        self.rets = rets
        self.eligible = eligible
        self.idx = indices
        self.T = lookback

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        t = int(self.idx[i])
        x = self.feats[t - self.T + 1 : t + 1]
        m = self.market[t]
        y = self.rets[t + 1]
        e = self.eligible[t] if self.eligible is not None else np.ones(self.rets.shape[1], dtype=bool)
        return torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(y), torch.from_numpy(e)


def valid_indices(dates: np.ndarray, mask: np.ndarray, lookback: int, n_dates: int) -> np.ndarray:
    idx = np.where(mask)[0]
    return idx[(idx >= lookback - 1) & (idx <= n_dates - 2)]


def _forward_weights(model, feats, market, eligible, idxs, lookback, device, batch=2048) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(idxs), batch):
            chunk = idxs[s : s + batch]
            xs = np.stack([feats[t - lookback + 1 : t + 1] for t in chunk])
            ms = market[chunk]
            x = torch.from_numpy(xs).to(device, non_blocking=True)
            m = torch.from_numpy(ms).to(device, non_blocking=True)
            if eligible is not None:
                e = torch.from_numpy(eligible[chunk]).to(device, non_blocking=True)
            else:
                e = None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                w, _ = model(x, m, e)
            outs.append(w.float().cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0, feats.shape[1] + 1))


def _realized(model, feats, market, rets, eligible, idxs, lookback, device, smooth: float = 0.0):
    w = _forward_weights(model, feats, market, eligible, idxs, lookback, device)
    if smooth and smooth < 1.0 and len(w) > 1:
        w_s = w.copy()
        for i in range(1, len(w_s)):
            w_s[i] = (1.0 - smooth) * w_s[i - 1] + smooth * w[i]
        w = w_s
    n = rets.shape[1]
    r = (w[:, :n] * rets[idxs + 1]).sum(axis=1)
    return r, w


def _sharpe(r: np.ndarray) -> float:
    if len(r) < 2 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * math.sqrt(252.0))


def _objective_score(r: np.ndarray, objective: str, risk_aversion: float = 2.0) -> float:
    if len(r) < 2:
        return -1e9
    if objective == "sharpe":
        return _sharpe(r)
    if objective == "utility":
        return float((r.mean() - risk_aversion * r.var()) * 252.0)
    return float(np.log1p(np.clip(r, -0.95, None)).mean() * 252.0)


def train_one(cfg: RLConfig, feats, market, rets, eligible, train_idx, val_idx, verbose=True):
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    ds = WindowDataset(feats, market, rets, eligible, train_idx, cfg.lookback)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=len(ds) > cfg.batch_size,
                    num_workers=0, pin_memory=(device.type == "cuda"))
    model = PortfolioNet(n_assets=feats.shape[1], n_features=feats.shape[2], hidden=cfg.hidden,
                         layers=cfg.layers, heads=cfg.heads, dropout=cfg.dropout, temp=cfg.temp,
                         n_market=market.shape[1], top_k=cfg.top_k,
                         gate_trend_weight=cfg.gate_trend_weight,
                         use_learned_gate=cfg.use_learned_gate).to(device)
    if cfg.compile:
        try:
            model = torch.compile(model)
        except Exception as exc:  # noqa: BLE001
            print(f"  torch.compile unavailable: {exc}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    best_score, best_state, bad = -1e9, None, 0

    for ep in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for x, m, y, e in dl:
            x = x.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            e = e.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                w, scores = model(x, m, e)
                loss, _, _ = portfolio_loss(
                    w, scores, y, cfg.objective, cfg.aux_weight,
                    cfg.concentration_penalty, cfg.risk_aversion,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()

        val_r, _ = _realized(model, feats, market, rets, eligible, val_idx, cfg.lookback, device, cfg.smooth)
        val_score = _objective_score(val_r, cfg.objective, cfg.risk_aversion)
        if verbose:
            print(f"  epoch {ep:>3}/{cfg.epochs}  loss {-np.mean(losses):+.4f}  "
                  f"val_{cfg.objective} {val_score:+.3f}")
        if val_score > best_score + 1e-4:
            best_score, bad = val_score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"  early stop at epoch {ep}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_score


def _weights_to_json(cfg: RLConfig, weights: np.ndarray, date: str) -> Dict:
    universe = list(cfg.universe)
    w = weights[: len(universe)].astype(float)
    entries = {t: round(float(v), 6) for t, v in zip(universe, w) if v >= 0.005}
    cash = float(1.0 - sum(entries.values()))
    return {"date": date, "universe": universe, "weights": entries, "cash": round(cash, 6),
            "model": "rl_portfolio_v2"}


def walk_forward(cfg: RLConfig, feats, market, rets, eligible, dates, tickers: List[str],
                 spy_ret: Optional[np.ndarray] = None, qqq_ret: Optional[np.ndarray] = None):
    dts = pd.to_datetime(dates)
    n_dates = len(dates)
    records = []
    spy = rets[:, tickers.index("SPY")] if "SPY" in tickers else (spy_ret if spy_ret is not None else rets.mean(axis=1))
    qqq = rets[:, tickers.index("QQQ")] if "QQQ" in tickers else (qqq_ret if qqq_ret is not None else spy)
    ew = rets.mean(axis=1)

    for year in cfg.test_years:
        set_seed(cfg.seed + year)
        t_train = dts < pd.Timestamp(f"{year - 1}-01-01")
        t_val = (dts >= pd.Timestamp(f"{year - 1}-01-01")) & (dts < pd.Timestamp(f"{year}-01-01"))
        t_test = (dts >= pd.Timestamp(f"{year}-01-01")) & (dts < pd.Timestamp(f"{year + 1}-01-01"))

        train_idx = valid_indices(dates, t_train, cfg.lookback, n_dates)
        val_idx = valid_indices(dates, t_val, cfg.lookback, n_dates)
        test_idx = valid_indices(dates, t_test, cfg.lookback, n_dates)
        if len(train_idx) < 500 or len(val_idx) < 60 or len(test_idx) < 20:
            print(f"  [fold {year}] insufficient data (train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}), skip")
            continue

        print(f"\n[fold {year}] train {len(train_idx)} | val {len(val_idx)} | test {len(test_idx)} samples")
        t0 = time.time()
        model, best_val = train_one(cfg, feats, market, rets, eligible, train_idx, val_idx)
        print(f"  fold {year} done in {time.time() - t0:.1f}s, best val {cfg.objective} {best_val:+.3f}")

        r, w = _realized(model, feats, market, rets, eligible, test_idx, cfg.lookback,
                         device=torch.device(cfg.device if torch.cuda.is_available() else "cpu"),
                         smooth=cfg.smooth)
        for i, t in enumerate(test_idx):
            records.append({
                "date": pd.Timestamp(dates[t + 1]),
                "ret": float(r[i]),
                "weights": w[i].tolist(),
                "year": year,
            })

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No OOS results produced — check date range/coverage")
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    rets_s = df.set_index("date")["ret"]

    W = np.stack(df["weights"].to_numpy())
    prev = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])
    turnover = pd.Series(np.abs(W - prev).sum(axis=1) / 2.0, index=rets_s.index)

    pos = pd.Series(np.arange(n_dates), index=pd.to_datetime(dates))
    bench_idx = pos.reindex(pd.to_datetime(df["date"])).to_numpy()
    bench = {
        "SPY": pd.Series(spy[bench_idx], index=rets_s.index),
        "QQQ": pd.Series(qqq[bench_idx], index=rets_s.index),
        "EW_Universe": pd.Series(ew[bench_idx], index=rets_s.index),
    }

    table = backtest.report(rets_s, bench, cfg.out_dir, cfg.cost_bps, turnover,
                            title="RL Portfolio (walk-forward OOS)")
    df.to_parquet(Path(cfg.out_dir) / "oos_records.parquet", index=False)
    return table, df


def train_final(cfg: RLConfig, feats, market, rets, eligible, dates):
    set_seed(cfg.seed)
    n_dates = len(dates)
    all_mask = np.ones(n_dates, dtype=bool)
    idx = valid_indices(dates, all_mask, cfg.lookback, n_dates)
    val_idx = idx[-252:]
    train_idx = idx[:-252]
    model, best_val = train_one(cfg, feats, market, rets, eligible, train_idx, val_idx)
    print(f"Final model trained, val {cfg.objective} {best_val:+.3f}")
    out = Path(cfg.out_dir) / "final_model.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__}, out)
    print(f"Saved model -> {out}")
    return model


def latest_signal(cfg: RLConfig, feats, market, rets, eligible, dates, model) -> Dict:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    t = len(dates) - 1
    x = torch.from_numpy(feats[t - cfg.lookback + 1 : t + 1]).unsqueeze(0).to(device)
    m = torch.from_numpy(market[t]).unsqueeze(0).to(device)
    if eligible is not None:
        e = torch.from_numpy(eligible[t]).unsqueeze(0).to(device)
    else:
        e = None
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        w, _ = model(x, m, e)
    w = w.float().cpu().numpy()[0]
    # blend with previous signal to avoid daily churn
    out = Path(cfg.data_dir) / "weights_latest.json"
    if cfg.smooth and 0 < cfg.smooth < 1 and out.exists():
        try:
            prev = json.loads(out.read_text())
            prev_w = np.zeros(len(cfg.universe) + 1)
            for i, sym in enumerate(cfg.universe):
                prev_w[i] = prev.get("weights", {}).get(sym, 0.0)
            prev_w[-1] = prev.get("cash", 0.0)
            w = (1.0 - cfg.smooth) * prev_w + cfg.smooth * w
        except Exception:  # noqa: BLE001
            pass
    signal = _weights_to_json(cfg, w, str(pd.Timestamp(dates[t]).date()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(signal, indent=2, ensure_ascii=False))
    print(f"Latest signal {signal['date']} -> {out}")
    for k, v in sorted(signal["weights"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:<6} {v:7.2%}")
    print(f"  CASH   {signal['cash']:7.2%}")
    return signal


def run_pipeline(cfg: RLConfig, feats, market, rets, eligible, dates, tickers: List[str],
                 spy_ret: Optional[np.ndarray] = None, qqq_ret: Optional[np.ndarray] = None):
    set_seed(cfg.seed)
    table, _ = walk_forward(cfg, feats, market, rets, eligible, dates, tickers, spy_ret, qqq_ret)
    model = train_final(cfg, feats, market, rets, eligible, dates)
    latest_signal(cfg, feats, market, rets, eligible, dates, model)
    return table
