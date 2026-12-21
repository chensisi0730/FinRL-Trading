"""Decoupled PyTorch FSDP (FullyShardedDataParallel) trainer for 1B~10B+ StockFormer models.

Designed for multi-GPU servers (e.g. 4x H100 80GB = 320GB HBM3e) launched via ``torchrun``:
    torchrun --nproc_per_node=4 scripts/run_stockformer_1h.py train --hw h100x4_1b
    torchrun --nproc_per_node=4 scripts/run_stockformer_1h.py train --hw h100x4_10b

Key memory & throughput optimizations:
1. ``ShardingStrategy.FULL_SHARD`` (ZeRO-3): shards parameters, gradients, and AdamW states across GPUs.
2. ``transformer_auto_wrap_policy`` at ``Block`` granularity + per-block activation checkpointing.
3. ``bfloat16`` mixed-precision compute & gradient communication + ``no_sync()`` gradient accumulation.
4. CPU-offloaded rank-0 state_dict consolidation so saving 10B+ weights never spikes GPU 0 VRAM.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from .conditioning import ArchitecturalConditioner
from .config import SFConfig
from .event_weighted_loss import compute_stockformer_training_loss
from .model import Block, StockFormer


def is_torchrun() -> bool:
    """Return True when launched under ``torchrun`` with WORLD_SIZE > 1."""
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def init_distributed() -> Tuple[int, int, int]:
    """Initialize NCCL process group if not already active. Returns ``(rank, local_rank, world_size)``."""
    if not is_torchrun():
        return 0, 0, 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    n_gpu = torch.cuda.device_count()
    if local_rank >= n_gpu:
        raise SystemExit(
            f"[distributed] WORLD_SIZE={world_size}，但当前只有 {n_gpu} 张可见 GPU "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(未设置)')})，"
            f"local_rank={local_rank} 越界（invalid device ordinal）。\n"
            f"  -> 暴露足够的卡：CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 ...\n"
            f"  -> 或按可见卡数启动：torchrun --nproc_per_node={max(n_gpu, 1)} ..."
        )
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return dist.get_rank(), local_rank, dist.get_world_size()


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def _extract_rank0_cpu_state(fsdp_model: FSDP) -> Optional[Dict[str, torch.Tensor]]:
    """Gather sharded parameters onto rank-0 CPU RAM without GPU OOM."""
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, save_policy):
        cpu_state = fsdp_model.state_dict()
    rank = dist.get_rank() if dist.is_initialized() else 0
    return {k: v.clone() for k, v in cpu_state.items()} if rank == 0 else None


@torch.no_grad()
def _fsdp_val_ic(fsdp_model: FSDP, gp, val_idx: np.ndarray, cfg: SFConfig, world_size: int, rank: int) -> float:
    """Distributed validation IC evaluation across all FSDP ranks."""
    fsdp_model.eval()
    # Pad val_idx so every FSDP rank runs the exact same number of forward collective calls
    rem = len(val_idx) % world_size
    padded = np.concatenate([val_idx, val_idx[: world_size - rem]]) if rem else val_idx
    my_idx = padded[rank::world_size]

    bs = max(1, min(cfg.batch_dates * 2, 32))
    tt = torch.as_tensor(my_idx, device=gp.device, dtype=torch.long)
    n_batches = (len(my_idx) + bs - 1) // bs

    ic_sum = 0.0
    ic_cnt = 0
    for b in range(n_batches):
        t = tt[b * bs : (b + 1) * bs]
        x = gp.window(t, cfg.lookback)
        m = gp.elig[t]
        mk = gp.market[t]
        cd = gp.cond[t] if gp.cond is not None else None
        s, _ = fsdp_model(x, m, mk, cd) if cd is not None else fsdp_model(x, m, mk)
        s_np = s.float().cpu().numpy()
        y_np = gp.y[t].float().cpu().numpy()
        m_np = gp.has_y[t].cpu().numpy() & np.isfinite(s_np)
        for j in range(len(t)):
            if m_np[j].sum() > 20:
                c = np.corrcoef(s_np[j, m_np[j]], y_np[j, m_np[j]])[0, 1]
                if np.isfinite(c):
                    ic_sum += float(c)
                    ic_cnt += 1

    stat = torch.tensor([ic_sum, float(ic_cnt)], dtype=torch.float64, device=gp.device)
    if dist.is_initialized():
        dist.all_reduce(stat, op=dist.ReduceOp.SUM)
    return float(stat[0].item() / max(stat[1].item(), 1.0))


def train_fsdp_final(cfg: SFConfig, panel: Dict[str, np.ndarray]) -> Optional[Path]:
    """Train a 1B~10B+ StockFormer across multi-GPU FSDP ranks and save rank-0 checkpoint."""
    from .train import GPUPanel, set_seed

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed + rank)

    gp = GPUPanel(panel, device)
    D = gp.D
    n_elig = gp.elig.sum(1).cpu().numpy()
    has_y = gp.has_y.sum(1).cpu().numpy()
    ok = np.where((np.arange(D) >= cfg.lookback - 1) & (n_elig >= 30) & (has_y >= 30))[0]
    bars_per_year = int(panel.get("bars_per_year", 252))
    gap = cfg.horizon + 1
    val_len = min(bars_per_year, max(140, len(ok) // 5))
    val_idx = ok[-val_len:]
    train_idx = ok[ok < val_idx[0] - gap]

    base_model = StockFormer(
        gp.F,
        gp.M,
        cfg.lookback,
        cfg.patch,
        cfg.d_model,
        cfg.t_layers,
        cfg.x_layers,
        cfg.heads,
        cfg.dropout,
        activation_checkpointing=cfg.activation_checkpointing,
        conditioning_mode=str(getattr(cfg, "conditioning_mode", "none")),
        n_condition=gp.C,
        condition_tokens=int(getattr(cfg, "condition_tokens", 4)),
    )
    n_params = sum(p.numel() for p in base_model.parameters())

    # ---- 断点续训：从 out_dir/final_model.pt 恢复 best 权重与已完成轮数 ----
    start_ep = 0
    resume_ic = -1e9
    resumed_sd: Optional[Dict[str, torch.Tensor]] = None
    if getattr(cfg, "resume", False):
        resume_path = Path(cfg.out_dir) / "final_model.pt"
        if resume_path.exists():
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            sds = ckpt.get("state_dicts")
            if isinstance(sds, list) and sds:
                resumed_sd = sds[0]
                base_model.load_state_dict(resumed_sd)
                resume_ic = float(ckpt.get("best_val_ic", -1e9))
                start_ep = int(ckpt.get("epochs_done", 0))
                if rank == 0:
                    print(
                        f"[FSDP] resume <- {resume_path} (epochs_done={start_ep}, best_val_ic={resume_ic:+.4f})",
                        flush=True,
                    )
            elif rank == 0:
                print("[FSDP] resume 请求但 checkpoint 无 state_dicts，改为从头训练", flush=True)
        elif rank == 0:
            print(f"[FSDP] resume 请求但 {resume_path} 不存在，改为从头训练", flush=True)

    if rank == 0:
        print(
            f"[FSDP] world_size={world_size} | params={n_params / 1e9:.2f}B ({n_params:,}) | "
            f"d={cfg.d_model} L={cfg.t_layers}+{cfg.x_layers} H={cfg.heads} "
            f"micro_B={cfg.batch_dates} accum={cfg.grad_accum} eff_B={cfg.batch_dates * world_size * cfg.grad_accum} | "
            f"train={len(train_idx)} val={len(val_idx)}",
            flush=True,
        )

    wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={Block, ArchitecturalConditioner},
    )
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )
    fsdp_model = FSDP(
        base_model,
        auto_wrap_policy=wrap_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD if world_size > 1 else ShardingStrategy.NO_SHARD,
        mixed_precision=mp_policy,
        device_id=device if device.type == "cuda" else None,
        limit_all_gathers=True,
    )

    opt = torch.optim.AdamW(fsdp_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    micro_b = max(1, int(cfg.batch_dates))
    accum = max(1, int(cfg.grad_accum))
    per_step_global = micro_b * world_size * accum
    opt_steps_per_ep = max(1, len(train_idx) // per_step_global)
    total_opt_steps = opt_steps_per_ep * cfg.epochs

    def lr_at(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        p = (step - cfg.warmup_steps) / max(1, total_opt_steps - cfg.warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    # 续训时把 lr 调度推进到已完成轮数对应的 step，使 cosine 衰减位置正确
    for _ in range(start_ep * opt_steps_per_ep):
        sched.step()
    tokens_per_opt_step = per_step_global * gp.N * (cfg.lookback // cfg.patch + 1)

    best_ic = resume_ic
    best_cpu_state = resumed_sd  # 续训时以 checkpoint 权重为初始 best，避免长期不改善导致无保存
    bad = 0
    ep = start_ep - 1  # 兜底：已训满时 range 为空，ep 保持该值

    for ep in range(start_ep, cfg.epochs):
        fsdp_model.train()
        # Deterministic epoch shuffle identical across ranks before sharding
        g = torch.Generator()
        g.manual_seed(cfg.seed + ep * 997)
        perm_all = train_idx[torch.randperm(len(train_idx), generator=g).numpy()]
        usable = opt_steps_per_ep * per_step_global
        perm_all = perm_all[:usable].reshape(opt_steps_per_ep, accum, world_size, micro_b)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        loss_acc = 0.0

        for s_idx in range(opt_steps_per_ep):
            opt.zero_grad(set_to_none=True)
            for a_idx in range(accum):
                t_np = perm_all[s_idx, a_idx, rank]
                t = torch.as_tensor(t_np, device=device, dtype=torch.long)
                x = gp.window(t, cfg.lookback)
                if cfg.feat_noise > 0:
                    x = x + cfg.feat_noise * torch.randn_like(x)
                elig = gp.elig[t]
                keep = elig & (torch.rand(elig.shape, device=device) > cfg.stock_dropout)
                m_y = keep & gp.has_y[t]
                m_a = keep & gp.has_y_aux[t]

                cd = gp.cond[t] if gp.cond is not None else None
                sync_ctx = fsdp_model.no_sync() if (world_size > 1 and a_idx < accum - 1) else contextlib.nullcontext()
                with sync_ctx:
                    s, a = fsdp_model(x, keep, gp.market[t], cd) if cd is not None else fsdp_model(x, keep, gp.market[t])
                    s_f, a_f = s.float(), a.float()
                    y, ya = gp.y[t], gp.y_aux[t]
                    batch_event_weights = (
                        gp.event_weights[t]
                        if (getattr(cfg, "use_event_weighted_loss", False) and gp.event_weights is not None)
                        else None
                    )
                    batch_date_weights = (
                        gp.date_weights[t]
                        if (getattr(cfg, "use_macro_regime_loss_weights", False) and gp.date_weights is not None)
                        else None
                    )
                    loss = compute_stockformer_training_loss(
                        main_scores=s_f,
                        aux_scores=a_f,
                        main_targets=y,
                        aux_targets=ya,
                        main_mask=m_y,
                        aux_mask=m_a,
                        listnet_weight=cfg.listnet_weight,
                        aux_weight=cfg.aux_weight,
                        num_stocks=gp.N,
                        event_weights=batch_event_weights,
                        bottom_tail_ratio=float(getattr(cfg, "event_loss_bottom_tail_ratio", 0.30)),
                        date_weights=batch_date_weights,
                    ) / accum
                    loss.backward()
                    loss_acc += float(loss.detach().item())

            fsdp_model.clip_grad_norm_(cfg.grad_clip)
            opt.step()
            sched.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        vic = _fsdp_val_ic(fsdp_model, gp, val_idx, cfg, world_size, rank)

        if rank == 0:
            mem_gb = torch.cuda.max_memory_allocated(device) / (2**30) if device.type == "cuda" else 0.0
            print(
                f"  [FSDP ep {ep + 1:02d}] loss {loss_acc / opt_steps_per_ep:+.4f} val IC {vic:+.4f} | "
                f"{tokens_per_opt_step * opt_steps_per_ep / dt / 1e6:.2f}M tok/s | peak {mem_gb:.1f} GiB/GPU",
                flush=True,
            )

        if vic > best_ic + 1e-4:
            best_ic = vic
            bad = 0
            best_cpu_state = _extract_rank0_cpu_state(fsdp_model)
        else:
            bad += 1
            if cfg.patience > 0 and bad >= cfg.patience:
                break

    out_path: Optional[Path] = None
    if rank == 0 and best_cpu_state is not None:
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "final_model.pt"
        torch.save(
            {
                "state_dicts": [best_cpu_state],
                "config": cfg.__dict__,
                "n_features": gp.F,
                "n_market": gp.M,
                "n_condition": gp.C,
                "conditioning_mode": str(getattr(cfg, "conditioning_mode", "none")),
                "best_val_ic": best_ic,
                "epochs_done": ep + 1,
            },
            out_path,
        )
        print(
            f"[FSDP] saved consolidated checkpoint ({n_params / 1e9:.2f}B params, "
            f"epochs_done={ep + 1}) -> {out_path}",
            flush=True,
        )
    if dist.is_initialized():
        dist.barrier()
    return out_path
