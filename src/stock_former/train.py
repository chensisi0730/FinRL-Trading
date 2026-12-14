"""GPU-resident training, walk-forward OOS evaluation and signal generation for StockFormer."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import SFConfig
from .event_weighted_loss import compute_stockformer_training_loss
from .model import StockFormer


# ---------------------------------------------------------------- utilities
class GPUMonitor:
    """Samples nvidia-smi in a background thread to prove/diagnose GPU utilisation."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.samples: List[Tuple[float, float, float]] = []
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def _run(self):
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
               "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
                u, m, p = (float(v) for v in out.split(","))
                self.samples.append((u, m, p))
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t:
            self._t.join(timeout=2)

    def summary(self) -> str:
        if not self.samples:
            return "GPU monitor: no samples"
        a = np.array(self.samples)
        busy = a[a[:, 0] > 5]
        return (f"GPU util mean {a[:, 0].mean():.0f}% (busy-phase {busy[:, 0].mean() if len(busy) else 0:.0f}%), "
                f"p90 {np.percentile(a[:, 0], 90):.0f}% | mem max {a[:, 1].max() / 1024:.1f} GiB | "
                f"power mean {a[:, 2].mean():.0f} W, max {a[:, 2].max():.0f} W")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------------------------------- run provenance & safety
ARCHIVE_FILES = (
    "final_model.pt", "fold_ic.csv", "oos_metrics.csv", "oos_returns.csv",
    "oos_yearly.csv", "oos_scores.npy", "oos_turnover.csv", "oos_equity.png",
    "run_manifest.json",
)


def mean_row_ic(scores: np.ndarray, y: np.ndarray, min_names: int = 20) -> float:
    """Mean per-date Pearson IC between scores and forward-return ranks (NaN-aware).

    Same口径 as the test-set IC, so a validation IC computed from the *ensemble*
    score is directly comparable to the test IC (single-seed ICs are noisier).
    """
    mask = np.isfinite(scores) & np.isfinite(y)
    ics = [np.corrcoef(scores[j][mask[j]], y[j][mask[j]])[0, 1]
           for j in range(len(scores)) if mask[j].sum() > min_names]
    return float(np.nanmean(ics)) if ics else float("nan")


def _git_revision() -> str:
    """Short commit hash plus '-dirty' when the worktree holds uncommitted changes."""
    try:
        root = Path(__file__).resolve().parents[2]
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=3).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        if not rev:
            return "unknown"
        return f"{rev}{'-dirty' if dirty else ''}"
    except Exception:  # noqa: BLE001
        return "unknown"


def _already_archived(out: Path, name: str) -> bool:
    """True when an identical copy (same size & mtime) already sits in ``<out>/history/*``."""
    src = out / name
    if not src.exists():
        return False
    st = src.stat()
    for folder in (out / "history").glob("*/"):
        cand = folder / name
        if cand.exists():
            cs = cand.stat()
            if cs.st_size == st.st_size and int(cs.st_mtime) == int(st.st_mtime):
                return True
    return False


def archive_existing(out: str | Path, names: Tuple[str, ...] = ARCHIVE_FILES) -> Optional[Path]:
    """Copy previous run artefacts to ``<out>/history/<timestamp>/`` before they are overwritten.

    ``all`` / ``train`` / ``walkforward`` rewrite the files in ``--out-dir`` in place and
    ``src/strategies/output/`` is not tracked by git, so without this backup an older
    validated model is lost forever (this happened on 2026-12-11).

    Files already archived with the same size & mtime are skipped, so ``all`` (walkforward
    then train_final) does not duplicate a 47 MB checkpoint twice.
    """
    out = Path(out)
    present = [n for n in names if (out / n).exists() and not _already_archived(out, n)]
    if not present:
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dst = out / "history" / stamp
    suffix = 1
    while dst.exists():
        dst = out / "history" / f"{stamp}_{suffix}"
        suffix += 1
    try:
        dst.mkdir(parents=True, exist_ok=True)
        for name in present:
            shutil.copy2(out / name, dst / name)
    except OSError as exc:  # pragma: no cover - disk full / permissions
        print(f"[archive] 跳过备份（{exc}）", flush=True)
        return None
    print(f"[archive] 已把上一版 {len(present)} 个产物备份到 {dst}", flush=True)
    return dst


def write_run_manifest(out: str | Path, cfg: SFConfig, panel: Dict[str, np.ndarray],
                       stage: str, metrics: Optional[Dict[str, float]] = None) -> Path:
    """Record what produced the files in ``out`` (git rev, config, panel shape, metrics)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run_manifest.json"
    previous: Dict[str, object] = {}
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            previous = {}
    stages = dict(previous.get("stages", {})) if isinstance(previous, dict) else {}
    stamps = time.strftime("%Y-%m-%dT%H:%M:%S")
    stages[stage] = {"at": stamps, "metrics": metrics or {}}
    dates = pd.to_datetime(panel["dates"])
    manifest = {
        "out_dir": str(out),
        "updated_at": stamps,
        "git": _git_revision(),
        "deterministic": bool(getattr(cfg, "deterministic", False)),
        "compile": bool(cfg.compile),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "panel": {
            "timeframe": cfg.timeframe,
            "bars": int(len(dates)),
            "stocks": int(len(panel["tickers"])),
            "start": str(dates[0]),
            "end": str(dates[-1]),
            "n_features": int(panel["feats"].shape[2]),
            "n_market": int(panel["market"].shape[1]),
        },
        "config": dict(cfg.__dict__),
        "stages": stages,
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[manifest] 已记录运行快照 -> {path}", flush=True)
    return path


def _masked_ic(s: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Per-row Pearson correlation over masked entries -> [B]."""
    w = m.float()
    n = w.sum(1).clamp(min=2.0)
    sm = (s * w).sum(1) / n
    ym = (y * w).sum(1) / n
    sc = (s - sm[:, None]) * w
    yc = (y - ym[:, None]) * w
    return (sc * yc).sum(1) / torch.sqrt((sc ** 2).sum(1) * (yc ** 2).sum(1) + 1e-12)


def _listnet(s: torch.Tensor, y: torch.Tensor, m: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    neg = torch.finfo(s.dtype).min / 4
    logp = F.log_softmax(s.masked_fill(~m, neg), dim=1)
    tgt = F.softmax((y * temp).masked_fill(~m, neg), dim=1)
    return -(tgt * logp.masked_fill(~m, 0.0)).sum(1)


class GPUPanel:
    """All tensors live on the GPU; batches are built by index gathering (no DataLoader)."""

    def __init__(self, panel: Dict[str, np.ndarray], device: torch.device):
        self.device = device
        self.feats = torch.from_numpy(panel["feats"]).to(device=device, dtype=torch.bfloat16)
        self.market = torch.from_numpy(panel["market"]).to(device)
        self.y = torch.from_numpy(np.nan_to_num(panel["y_main"], nan=0.0)).to(device)
        self.y_aux = torch.from_numpy(np.nan_to_num(panel["y_aux"], nan=0.0)).to(device)
        self.has_y = torch.from_numpy(np.isfinite(panel["y_main"]) & panel["eligible"]).to(device)
        self.has_y_aux = torch.from_numpy(np.isfinite(panel["y_aux"]) & panel["eligible"]).to(device)
        self.elig = torch.from_numpy(panel["eligible"]).to(device)
        raw_event_weights = panel.get("event_loss_weights")
        self.event_weights: Optional[torch.Tensor] = (
            torch.from_numpy(raw_event_weights.astype(np.float32, copy=False)).to(device)
            if raw_event_weights is not None
            else None
        )
        self.D, self.N, self.F = self.feats.shape
        self.M = self.market.shape[1]

    def window(self, t: torch.Tensor, L: int) -> torch.Tensor:
        idx = t[:, None] - (L - 1) + torch.arange(L, device=self.device)[None, :]
        return self.feats[idx]  # [B, L, N, F]


def _build_model(cfg: SFConfig, gp: GPUPanel) -> StockFormer:
    return StockFormer(
        gp.F, gp.M, cfg.lookback, cfg.patch, cfg.d_model, cfg.t_layers,
        cfg.x_layers, cfg.heads, cfg.dropout,
        activation_checkpointing=bool(getattr(cfg, "activation_checkpointing", False)),
    ).to(gp.device)


@torch.no_grad()
def predict(models: List[StockFormer], gp: GPUPanel, idx: np.ndarray, cfg: SFConfig,
            batch: Optional[int] = None) -> np.ndarray:
    """Ensemble score [len(idx), N]; per-model scores z-scored cross-sectionally, NaN if ineligible."""
    if batch is None:
        # predict 是单卡 no_grad 推理：验证(_val_ic)/样本外回测时拿到的是原始 model（非 DataParallel），
        # 整块在单卡上跑。若沿用 batch_dates*2（如 64*2=128）会在大模型(h100x4 d=1024)上 OOM——
        # 训练时 DataParallel 每卡只分到 batch_dates/N 个样本，单卡推理必须用同样量级的小块。
        batch = min(32, max(4, int(cfg.batch_dates)))
    out = np.full((len(idx), gp.N), np.nan, dtype=np.float32)
    for mdl in models:
        mdl.eval()
    acc = torch.zeros(len(idx), gp.N, device=gp.device)
    tt = torch.as_tensor(idx, device=gp.device, dtype=torch.long)
    for i in range(0, len(idx), batch):
        t = tt[i:i + batch]
        x = gp.window(t, cfg.lookback)
        m = gp.elig[t]
        mk = gp.market[t]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gp.device.type == "cuda"):
            for mdl in models:
                s, _ = mdl(x, m, mk)
                s = s.float().masked_fill(~m, float("nan"))
                mu = torch.nanmean(s, dim=1, keepdim=True)
                sd = torch.sqrt(torch.nanmean((s - mu) ** 2, dim=1, keepdim=True)) + 1e-6
                acc[i:i + batch] += torch.nan_to_num((s - mu) / sd, nan=0.0)
    res = (acc / len(models)).cpu().numpy()
    elig = gp.elig[tt].cpu().numpy()
    out[elig] = res[elig]
    return out


def _val_ic(model, gp: GPUPanel, idx: np.ndarray, cfg: SFConfig) -> float:
    s = predict([model], gp, idx, cfg)
    y = gp.y[torch.as_tensor(idx, device=gp.device)].cpu().numpy()
    m = gp.has_y[torch.as_tensor(idx, device=gp.device)].cpu().numpy() & np.isfinite(s)
    ics = []
    for i in range(len(idx)):
        if m[i].sum() > 20:
            ics.append(np.corrcoef(s[i, m[i]], y[i, m[i]])[0, 1])
    return float(np.nanmean(ics)) if ics else float("nan")


def train_one(cfg: SFConfig, gp: GPUPanel, train_idx: np.ndarray, val_idx: np.ndarray,
              seed: int, log_prefix: str = "") -> Tuple[StockFormer, float, Dict[str, float]]:
    set_seed(seed)
    model = _build_model(cfg, gp)
    use_dp = bool(getattr(cfg, "multi_gpu", False) and gp.device.type == "cuda" and torch.cuda.device_count() > 1)
    if use_dp:
        fwd = torch.nn.DataParallel(model)
    else:
        fwd = torch.compile(model) if cfg.compile else model
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.95), fused=gp.device.type == "cuda")
    B = cfg.batch_dates
    accum = max(1, int(getattr(cfg, "grad_accum", 1)))
    micro_steps = max(1, len(train_idx) // B)
    steps_per_epoch = max(1, micro_steps // accum)
    total = steps_per_epoch * cfg.epochs

    def lr_at(step):
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        p = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best, best_state, bad = -1e9, None, 0
    tr = torch.as_tensor(train_idx, device=gp.device, dtype=torch.long)
    tokens_per_step = B * accum * gp.N * (cfg.lookback // cfg.patch + 1)
    step, t_train = 0, 0.0
    for ep in range(cfg.epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=gp.device)]
        torch.cuda.synchronize()
        t0 = time.time()
        loss_sum = torch.zeros((), device=gp.device)
        for i in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            for a_idx in range(accum):
                m_idx = i * accum + a_idx
                t = perm[m_idx * B:(m_idx + 1) * B]
                x = gp.window(t, cfg.lookback)
                if cfg.feat_noise > 0:
                    x = x + cfg.feat_noise * torch.randn_like(x)
                elig = gp.elig[t]
                keep = elig & (torch.rand(elig.shape, device=gp.device) > cfg.stock_dropout)
                m_y = keep & gp.has_y[t]
                m_a = keep & gp.has_y_aux[t]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gp.device.type == "cuda"):
                    s, a = fwd(x, keep, gp.market[t])
                y, ya = gp.y[t], gp.y_aux[t]
                batch_event_weights = (
                    gp.event_weights[t]
                    if (getattr(cfg, "use_event_weighted_loss", False) and gp.event_weights is not None)
                    else None
                )
                loss = compute_stockformer_training_loss(
                    main_scores=s.float(),
                    aux_scores=a.float(),
                    main_targets=y,
                    aux_targets=ya,
                    main_mask=m_y,
                    aux_mask=m_a,
                    listnet_weight=cfg.listnet_weight,
                    aux_weight=cfg.aux_weight,
                    num_stocks=gp.N,
                    event_weights=batch_event_weights,
                    bottom_tail_ratio=float(getattr(cfg, "event_loss_bottom_tail_ratio", 0.30)),
                ) / accum
                loss.backward()
                loss_sum += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
        torch.cuda.synchronize()
        dt = time.time() - t0
        t_train += dt
        vic = _val_ic(model, gp, val_idx, cfg)
        print(f"{log_prefix} ep {ep + 1:02d} loss {loss_sum.item() / steps_per_epoch:+.4f} "
              f"val IC {vic:+.4f} | {steps_per_epoch / dt:.1f} it/s, "
              f"{tokens_per_step * steps_per_epoch / dt / 1e6:.2f}M tok/s", flush=True)
        if vic > best + 1e-4:
            best, bad = vic, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    stats = {"train_s": t_train, "tok_per_s": tokens_per_step * step / max(t_train, 1e-9)}
    return model, best, stats


# ---------------------------------------------------------------- portfolio
def backtest_scores(scores: np.ndarray, ret_next: np.ndarray, eligible: np.ndarray,
                    cfg: SFConfig, gate: Optional[np.ndarray] = None):
    """Top-K equal weight with rank buffer, rebalanced every `rebalance_days`, weights drift between.

    Returns (gross_ret [T], turnover [T], weights [T, N]); turnover = sum |Δw| (two-sided traded notional).
    """
    T, N = scores.shape
    w = np.zeros(N)
    gross = np.zeros(T)
    turn = np.zeros(T)
    W = np.zeros((T, N), dtype=np.float32)
    K = cfg.top_k
    for i in range(T):
        if i % cfg.rebalance_days == 0:
            s = np.where(eligible[i] & np.isfinite(scores[i]), scores[i], -np.inf)
            order = np.argsort(-s)
            rank = np.empty(N, dtype=np.int64)
            rank[order] = np.arange(N)
            n_ok = int(np.isfinite(s).sum())
            k = min(K, n_ok)
            held = np.where(w > 0)[0]
            keep = [j for j in held if np.isfinite(s[j]) and rank[j] < K * cfg.hold_buffer]
            keep = sorted(keep, key=lambda j: rank[j])[:k]
            chosen = list(keep)
            for j in order[:n_ok]:
                if len(chosen) >= k:
                    break
                if j not in chosen:
                    chosen.append(j)
            expo = 1.0 if gate is None else float(gate[i])
            s_ratio = min(max(0.0, float(getattr(cfg, "short_ratio", 0.0))), 0.30)
            tgt = np.zeros(N)
            if chosen and expo > 0:
                long_expo = expo * (1.0 - s_ratio) if s_ratio > 0 else expo
                tgt[chosen] = long_expo / len(chosen)
                if s_ratio > 0 and n_ok > len(chosen):
                    sk = min(max(1, int(getattr(cfg, "short_k", 10))), n_ok - len(chosen))
                    # Rank from worst to best for short basket with symmetric hold buffer
                    rev_order = [j for j in order[:n_ok][::-1] if j not in chosen]
                    rev_rank = {j: r_idx for r_idx, j in enumerate(rev_order)}
                    held_short = np.where(w < 0)[0]
                    keep_short = sorted(
                        [j for j in held_short if j in rev_rank and rev_rank[j] < sk * cfg.hold_buffer],
                        key=lambda j: rev_rank[j],
                    )[:sk]
                    short_chosen = list(keep_short)
                    for j in rev_order:
                        if len(short_chosen) >= sk:
                            break
                        if j not in short_chosen:
                            short_chosen.append(j)
                    if short_chosen:
                        tgt[short_chosen] = -(expo * s_ratio) / len(short_chosen)
            turn[i] = np.abs(tgt - w).sum()
            w = tgt
        W[i] = w
        r = ret_next[i]
        pr = float((w * r).sum())
        gross[i] = pr
        cash = 1.0 - w.sum()
        val = w * (1 + r)
        tot = val.sum() + cash
        w = val / tot if tot > 0 else w
    return gross, turn, W


def _trend_gate(spy: np.ndarray, cfg: SFConfig) -> np.ndarray:
    s = pd.Series(spy).ffill()
    ma = s.rolling(200, min_periods=150).mean()
    on = (s > ma) | ma.isna()
    return np.where(on.to_numpy(), 1.0, cfg.gate_exposure)


# ---------------------------------------------------------------- pipeline
def _fold_indices(dates: pd.DatetimeIndex, year: int, cfg: SFConfig, gp: GPUPanel, min_elig: int = 40,
                  bars_per_year: int = 252):
    D = len(dates)
    n_elig = gp.elig.sum(1).cpu().numpy()
    has_y_any = gp.has_y.sum(1).cpu().numpy()
    ok = (np.arange(D) >= cfg.lookback - 1) & (n_elig >= min_elig)
    test = np.where(ok & (dates.year == year))[0]
    if len(test) == 0:
        return None
    gap = cfg.horizon + 1
    t0 = test[0]
    val_end = t0 - gap
    val_len = min(int(bars_per_year), max(140, max(0, val_end - cfg.lookback) // 4))
    val_start = val_end - val_len
    val = np.where(ok & (has_y_any >= min_elig) & (np.arange(D) >= val_start) & (np.arange(D) < val_end))[0]
    train = np.where(ok & (has_y_any >= min_elig) & (np.arange(D) < val_start - gap))[0]
    return train, val, test


def walk_forward(cfg: SFConfig, panel: Dict[str, np.ndarray]) -> pd.DataFrame:
    from src.rl_portfolio.backtest import compute_metrics, report

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    gp = GPUPanel(panel, device)
    dates = pd.to_datetime(panel["dates"])
    D, N = gp.D, gp.N
    oos = np.full((D, N), np.nan, dtype=np.float32)
    fold_rows = []
    bars_per_year = int(panel.get("bars_per_year", 252))
    mon = GPUMonitor()
    with mon:
        for year in cfg.test_years:
            fi = _fold_indices(dates, year, cfg, gp, bars_per_year=bars_per_year)
            if fi is None:
                continue
            train, val, test = fi
            if len(train) < 400 or len(val) < 80:
                print(f"[fold {year}] insufficient data (train {len(train)}, val {len(val)}), skip")
                continue
            print(f"\n[fold {year}] train {len(train)} dates ({dates[train[0]].date()}..{dates[train[-1]].date()}) | "
                  f"val {len(val)} | test {len(test)}", flush=True)
            models, vics = [], []
            for e in range(cfg.ensemble):
                mdl, vic, st = train_one(cfg, gp, train, val, cfg.seed + 1000 * e, f"  [{year} s{e}]")
                models.append(mdl)
                vics.append(vic)
            oos[test] = predict(models, gp, test, cfg)
            # validation IC recomputed on the *ensemble* score -> same口径 as test IC
            val_ens_ic = mean_row_ic(predict(models, gp, val, cfg), panel["y_main"][val])
            # test IC
            y = panel["y_main"][test]
            m = np.isfinite(y) & np.isfinite(oos[test])
            ics = [np.corrcoef(oos[t][m[j]], y[j][m[j]])[0, 1] for j, t in enumerate(test) if m[j].sum() > 20]
            fold_rows.append({"year": year, "val_ic": float(np.mean(vics)),
                              "val_ic_ens": val_ens_ic,
                              "test_ic": float(np.nanmean(ics)),
                              "test_icir": float(np.nanmean(ics) / (np.nanstd(ics) + 1e-9))})
            print(f"[fold {year}] val IC {np.mean(vics):+.4f} (ensemble {val_ens_ic:+.4f}) | "
                  f"test IC {np.nanmean(ics):+.4f}", flush=True)
            del models
            torch.cuda.empty_cache()
    print("\n" + mon.summary())

    out = Path(cfg.out_dir)
    archive_existing(out)
    out.mkdir(parents=True, exist_ok=True)
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(out / "fold_ic.csv", index=False)
    print(folds.to_string(index=False))

    # -------- portfolio backtest on OOS range
    sel = np.where(np.isfinite(oos).any(1))[0]
    sel = sel[sel < D - 2]
    idx_dates = dates[sel + 2]          # return t+1 -> t+2 realised at close of t+2
    elig = panel["eligible"][sel]
    rn = panel["ret_next"][sel]
    gate = _trend_gate(panel["spy"], cfg)[sel] if cfg.trend_gate else None

    def run(scores, g=None):
        gross, turn, W = backtest_scores(scores, rn, elig, cfg, g)
        net = gross - turn * cfg.cost_bps / 1e4
        return pd.Series(net, index=idx_dates), pd.Series(turn, index=idx_dates), W

    sf_net, sf_turn, W = run(oos[sel], gate)
    mom = panel["feats"][sel, :, 6].astype(np.float32)  # mom12_1 baseline, same rules/costs
    mom_net, mom_turn, _ = run(np.where(elig, mom, np.nan), gate)
    ew = pd.Series((rn * elig).sum(1) / np.maximum(elig.sum(1), 1), index=idx_dates)
    spy = pd.Series(panel["spy"]).ffill()
    spy_r = (spy.shift(-2) / spy.shift(-1) - 1).to_numpy()[sel]
    bench = {"Momentum12-1 TopK (same rules)": mom_net, "EW eligible universe": ew,
             "SPY": pd.Series(np.nan_to_num(spy_r), index=idx_dates)}
    title = f"StockFormer Top{cfg.top_k} (OOS, net {cfg.cost_bps:.0f}bps)"
    table = report(sf_net, bench, cfg.out_dir, 0.0, None, title=title, bars_per_year=float(panel.get("bars_per_year", 252.0)))
    table.loc[0, "AvgTurnover"] = float(sf_turn.mean())
    table.loc[1, "AvgTurnover"] = float(mom_turn.mean())
    table.to_csv(out / "oos_metrics.csv", index=False)
    sf_turn.to_csv(out / "oos_turnover.csv", header=["turnover"])
    # yearly breakdown
    yr = pd.DataFrame({"StockFormer": sf_net, "Momentum": mom_net, "EW": ew, "SPY": bench["SPY"]})
    yearly = (1 + yr).groupby(yr.index.year).prod() - 1
    yearly.to_csv(out / "oos_yearly.csv")
    print("\nYearly returns:\n" + yearly.map(lambda v: f"{v:+.1%}").to_string())
    np.save(out / "oos_scores.npy", oos)
    row = table.iloc[0]
    metrics = {k: float(row[k]) for k in ("CAGR", "Sharpe", "MaxDD", "Calmar") if k in table.columns}
    metrics["folds"] = int(len(folds))
    metrics["test_ic_mean"] = float(np.nanmean(folds["test_ic"])) if len(folds) else float("nan")
    if len(folds) and "val_ic_ens" in folds.columns:
        metrics["val_ic_ens_mean"] = float(np.nanmean(folds["val_ic_ens"]))
    write_run_manifest(out, cfg, panel, "walkforward", metrics=metrics)
    return table


def rebacktest_saved(cfg: SFConfig, panel: Dict[str, np.ndarray], scores_path: Optional[str] = None) -> pd.DataFrame:
    """Re-run portfolio construction on saved OOS scores (e.g. toggling trend_gate / top_k / cost_bps)."""
    from src.rl_portfolio.backtest import report

    src = Path(scores_path) if scores_path else Path(cfg.out_dir) / "oos_scores.npy"
    oos = np.load(src)
    dates = pd.to_datetime(panel["dates"])
    D = len(dates)
    sel = np.where(np.isfinite(oos).any(1))[0]
    sel = sel[sel < D - 2]
    idx_dates = dates[sel + 2]
    elig = panel["eligible"][sel]
    rn = panel["ret_next"][sel]
    gate = _trend_gate(panel["spy"], cfg)[sel] if cfg.trend_gate else None

    def run(scores, g=None):
        gross, turn, W = backtest_scores(scores, rn, elig, cfg, g)
        net = gross - turn * cfg.cost_bps / 1e4
        return pd.Series(net, index=idx_dates), pd.Series(turn, index=idx_dates), W

    sf_net, sf_turn, _ = run(oos[sel], gate)
    mom = panel["feats"][sel, :, 6].astype(np.float32)
    mom_net, mom_turn, _ = run(np.where(elig, mom, np.nan), gate)
    ew = pd.Series((rn * elig).sum(1) / np.maximum(elig.sum(1), 1), index=idx_dates)
    spy = pd.Series(panel["spy"]).ffill()
    spy_r = (spy.shift(-2) / spy.shift(-1) - 1).to_numpy()[sel]
    bench = {
        "Momentum12-1 TopK (same rules)": mom_net,
        "EW eligible universe": ew,
        "SPY": pd.Series(np.nan_to_num(spy_r), index=idx_dates),
    }
    s_tag = f" + L/S({1 - cfg.short_ratio:.0%}/{cfg.short_ratio:.0%})" if getattr(cfg, "short_ratio", 0.0) > 0 else ""
    tag = (" + TrendGate" if cfg.trend_gate else "") + s_tag
    title = f"StockFormer Top{cfg.top_k}{tag} (OOS, net {cfg.cost_bps:.0f}bps)"
    out = Path(cfg.out_dir)
    table = report(sf_net, bench, cfg.out_dir, 0.0, None, title=title, bars_per_year=float(panel.get("bars_per_year", 252.0)))
    table.loc[0, "AvgTurnover"] = float(sf_turn.mean())
    table.loc[1, "AvgTurnover"] = float(mom_turn.mean())
    suffix = ("_ls" if getattr(cfg, "short_ratio", 0.0) > 0 else "") + ("_gated" if cfg.trend_gate else "_re")
    table.to_csv(out / f"oos_metrics{suffix}.csv", index=False)
    return table


def train_final(cfg: SFConfig, panel: Dict[str, np.ndarray]) -> List[StockFormer]:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    gp = GPUPanel(panel, device)
    dates = pd.to_datetime(panel["dates"])
    D = gp.D
    n_elig = gp.elig.sum(1).cpu().numpy()
    has_y = gp.has_y.sum(1).cpu().numpy()
    ok = np.where((np.arange(D) >= cfg.lookback - 1) & (n_elig >= 50) & (has_y >= 50))[0]
    bars_per_year = int(panel.get("bars_per_year", 252))
    gap = cfg.horizon + 1
    val_len = min(bars_per_year, max(140, len(ok) // 5))
    val = ok[-val_len:]
    train = ok[ok < val[0] - gap]
    print(f"[final] train {len(train)} bars -> {dates[train[-1]]} | val {len(val)} -> {dates[val[-1]]}")
    models = []
    with GPUMonitor() as mon:
        for e in range(cfg.ensemble):
            mdl, vic, _ = train_one(cfg, gp, train, val, cfg.seed + 1000 * e, f"  [final s{e}]")
            models.append(mdl)
    print(mon.summary())
    out = Path(cfg.out_dir)
    archive_existing(out, ("final_model.pt",))
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dicts": [m.state_dict() for m in models], "config": cfg.__dict__,
                "n_features": gp.F, "n_market": gp.M}, out / "final_model.pt")
    print(f"Saved ensemble ({len(models)}) -> {out / 'final_model.pt'}")
    write_run_manifest(out, cfg, panel, "train_final",
                       metrics={"ensemble": int(len(models)), "train_bars": int(len(train)),
                                "val_bars": int(len(val))})
    return models


def load_final(cfg: SFConfig, device: torch.device) -> List[StockFormer]:
    st = torch.load(Path(cfg.out_dir) / "final_model.pt", map_location="cpu", weights_only=False)
    c = st["config"]
    models = []
    for sd in st["state_dicts"]:
        m = StockFormer(st["n_features"], st["n_market"], c["lookback"], c["patch"], c["d_model"],
                        c["t_layers"], c["x_layers"], c["heads"], c["dropout"])
        m.load_state_dict(sd)
        models.append(m.to(device))
    return models


def latest_signal(cfg: SFConfig, panel: Dict[str, np.ndarray], models: List[StockFormer]) -> Dict:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    gp = GPUPanel(panel, device)
    tickers = [str(t) for t in panel["tickers"]]
    t = gp.D - 1
    s = predict(models, gp, np.array([t]), cfg)[0]
    elig = panel["eligible"][t]
    path = Path(cfg.data_dir) / "weights_latest.json"
    prev = {}
    if path.exists():
        try:
            prev = json.loads(path.read_text()).get("weights", {})
        except Exception:  # noqa: BLE001
            prev = {}
    w_prev = np.array([1.0 if prev.get(tk.replace(".", "-"), 0) > 0 or prev.get(tk, 0) > 0 else 0.0
                       for tk in tickers])
    gate = _trend_gate(panel["spy"], cfg)[t:t + 1] if cfg.trend_gate else None
    # rank buffer: keep previous holdings that are still within top_k * hold_buffer
    _, _, W = _rebalance_from(s, elig, w_prev, cfg, gate)
    w = W[0]
    weights = {tickers[j].replace(".", "-") if "." in tickers[j] else tickers[j]: round(float(w[j]), 6)
               for j in np.argsort(-np.abs(w)) if abs(w[j]) > 1e-6}
    valid_order = [j for j in np.argsort(np.where(elig & np.isfinite(s), s, np.inf)) if elig[j] and np.isfinite(s[j])]
    scores_bottom = {
        tickers[j].replace(".", "-") if "." in tickers[j] else tickers[j]: round(float(s[j]), 3)
        for j in valid_order[:30]
    }
    long_exp = round(float(w[w > 0].sum()), 6)
    short_exp = round(float(np.abs(w[w < 0]).sum()), 6)
    sig = {"date": str(panel["dates"][t]), "weights": weights,
           "long_exposure": long_exp, "short_exposure": short_exp,
           "cash": round(max(0.0, 1.0 - (long_exp + short_exp)), 6),
           "model": "stock_former_v1", "hw_profile": cfg.hw_profile,
           "sentiment_mode": cfg.effective_sentiment_mode(),
           "use_dsa_screening_factors": bool(getattr(cfg, "use_dsa_screening_factors", False)),
           "use_sec_event_factors": bool(getattr(cfg, "use_sec_event_factors", False)),
           "use_event_weighted_loss": bool(getattr(cfg, "use_event_weighted_loss", False)),
           "n_features": int(panel["feats"].shape[2]), "n_market": int(panel["market"].shape[1]),
           "top_k": cfg.top_k,
           "scores_top": {tickers[j]: round(float(s[j]), 3) for j in np.argsort(-np.nan_to_num(s, nan=-9))[:40]},
           "scores_bottom": scores_bottom}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sig, indent=2, ensure_ascii=False))
    print(f"Latest signal {sig['date']} -> {path}")
    for k, v in weights.items():
        print(f"  {k:<7} {v:6.2%}")
    print(f"  CASH    {sig['cash']:6.2%}")
    return sig


def _rebalance_from(s, elig, w0, cfg, gate):
    """Single rebalance starting from existing holdings w0 (for the live signal's rank buffer)."""
    N = len(s)
    K = cfg.top_k
    sc = np.where(elig & np.isfinite(s), s, -np.inf)
    order = np.argsort(-sc)
    rank = np.empty(N, dtype=np.int64)
    rank[order] = np.arange(N)
    n_ok = int(np.isfinite(sc).sum())
    k = min(K, n_ok)
    keep = sorted([j for j in np.where(w0 > 0)[0] if np.isfinite(sc[j]) and rank[j] < K * cfg.hold_buffer],
                  key=lambda j: rank[j])[:k]
    chosen = list(keep)
    for j in order[:n_ok]:
        if len(chosen) >= k:
            break
        if j not in chosen:
            chosen.append(j)
    expo = 1.0 if gate is None else float(gate[0])
    s_ratio = min(max(0.0, float(getattr(cfg, "short_ratio", 0.0))), 0.30)
    w = np.zeros(N)
    if chosen and expo > 0:
        long_expo = expo * (1.0 - s_ratio) if s_ratio > 0 else expo
        w[chosen] = long_expo / len(chosen)
        if s_ratio > 0 and n_ok > len(chosen):
            sk = min(max(1, int(getattr(cfg, "short_k", 10))), n_ok - len(chosen))
            short_chosen = [j for j in order[:n_ok][::-1] if j not in chosen][:sk]
            if short_chosen:
                w[short_chosen] = -(expo * s_ratio) / len(short_chosen)
    return None, None, w[None, :]
