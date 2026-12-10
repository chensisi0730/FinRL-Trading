"""Hardware scaling profiles for StockFormer.

同一个代码库要在三台机器上跑出不同规模的模型，没必要每次都手敲一长串超参。本模块把
"机器 → 模型规模" 的换算固定成几档预设（profile，配置档位）：

  - ``5090``    : 单卡 RTX 5090 32 GB（家用/本机默认）        -> d_model 256，batch 64 天
  - ``pro5000`` : 单卡 RTX PRO 5000 72 GB（工作站）            -> d_model 384，batch 96 天
  - ``h100``    : 4 × H100 80 GB（服务器，数据并行跨 4 卡）    -> d_model 512，每卡 batch 64 天
  - ``small``   : 冒烟测试 / 显存 <24 GB                        -> d_model 64，2 epoch
  - ``cpu``     : 无 GPU 时兜底（同样走 small 规模）

命令行用 ``--profile auto``（默认）时会根据可见 GPU 的**张数 + 单卡显存**自动选档：

    python3 scripts/run_stockformer.py walkforward --profile auto
    python3 scripts/run_stockformer.py all --profile pro5000 --compile

显式传 ``--profile 5090`` 强制降档，便于在 H100 上复现家用机结果（消融对比必须同档）。
命令行里另外传入的单项超参（如 ``--d-model`` / ``--batch-dates``）会覆盖 profile 的默认值。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import torch


@dataclass(frozen=True)
class HardwareProfile:
    """一档硬件预设：显存容量决定了模型宽度、层数、单步样本量与集成种子数。"""

    name: str
    label: str
    d_model: int
    t_layers: int
    x_layers: int
    heads: int
    batch_dates: int
    epochs: int
    ensemble: int
    compile: bool
    data_parallel: bool
    vram_gib: float
    note: str


PROFILES: Dict[str, HardwareProfile] = {
    "5090": HardwareProfile(
        name="5090", label="RTX 5090 32GB",
        d_model=256, t_layers=3, x_layers=2, heads=8,
        batch_dates=64, epochs=16, ensemble=3,
        compile=True, data_parallel=False, vram_gib=32.0,
        note="生产默认档；实测 3.5M tok/s、显存峰值 19.7 GiB",
    ),
    "pro5000": HardwareProfile(
        name="pro5000", label="RTX PRO 5000 72GB",
        d_model=384, t_layers=4, x_layers=3, heads=8,
        batch_dates=96, epochs=18, ensemble=5,
        compile=True, data_parallel=False, vram_gib=72.0,
        note="更宽更深的截面 Transformer，5 种子集成",
    ),
    "h100": HardwareProfile(
        name="h100", label="4 x H100 80GB",
        d_model=512, t_layers=5, x_layers=4, heads=8,
        batch_dates=256, epochs=20, ensemble=7,
        compile=False, data_parallel=True, vram_gib=320.0,
        note="跨 4 卡数据并行（每卡 64 天），7 种子集成；数据并行下关闭 torch.compile",
    ),
    "small": HardwareProfile(
        name="small", label="smoke / <24GB",
        d_model=64, t_layers=1, x_layers=1, heads=4,
        batch_dates=16, epochs=2, ensemble=1,
        compile=False, data_parallel=False, vram_gib=8.0,
        note="冒烟验证用，几十秒跑完一个 fold",
    ),
    "cpu": HardwareProfile(
        name="cpu", label="CPU fallback",
        d_model=32, t_layers=1, x_layers=1, heads=4,
        batch_dates=8, epochs=2, ensemble=1,
        compile=False, data_parallel=False, vram_gib=0.0,
        note="无 CUDA 时的兜底，仅用于跑通流程",
    ),
}

# 顺序即自动探测的优先级（从大到小）
_PRECEDENCE: List[str] = ["h100", "pro5000", "5090", "small", "cpu"]


def detect_profile() -> str:
    """按可见 GPU 的张数与单卡显存自动选档。"""
    if not torch.cuda.is_available():
        return "cpu"
    n = torch.cuda.device_count()
    vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    if n >= 2 and vram >= 70:
        return "h100"
    if vram >= 60:
        return "pro5000"
    if vram >= 24:
        return "5090"
    return "small"


def resolve(name: str) -> HardwareProfile:
    key = str(name or "auto").strip().lower()
    if key in ("", "auto"):
        key = detect_profile()
    if key not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; expected auto|{'|'.join(PROFILES)}")
    return PROFILES[key]


def apply_profile(cfg, name: str = "auto", device: Optional[str] = None) -> HardwareProfile:
    """把 profile 的超参写进 ``SFConfig``，返回实际生效的档位。

    注意：只覆盖模型/训练规模相关的字段，不动组合层参数（top_k、成本、多空比例等），
    这样不同机器上训练出来的模型仍然可以直接做组合层对比。
    """
    prof = resolve(name)
    if device is not None:
        cfg.device = device
    if prof.name == "cpu":
        cfg.device = "cpu"

    cfg.d_model = prof.d_model
    cfg.t_layers = prof.t_layers
    cfg.x_layers = prof.x_layers
    cfg.heads = prof.heads
    cfg.batch_dates = prof.batch_dates
    cfg.epochs = prof.epochs
    cfg.ensemble = prof.ensemble
    cfg.compile = prof.compile
    # 数据并行只有在真正看到多卡时才开启，否则单卡会被 nn.DataParallel 空转拖慢
    cfg.data_parallel = bool(prof.data_parallel and torch.cuda.device_count() > 1)
    cfg.profile = prof.name
    return prof


def active_profile(cfg) -> HardwareProfile:
    """读出 cfg 里记录的档位（读取旧模型时 cfg 可能没有这个字段）。"""
    return PROFILES.get(getattr(cfg, "profile", "auto"), PROFILES["5090"])


def profile_table() -> str:
    """渲染成等宽表格，供 ``--list-profiles`` 与文档使用。"""
    head = f"{'profile':<8} {'硬件':<18} {'d_model':>7} {'层':>6} {'batch':>6} {'epoch':>6} {'集成':>4} {'compile':>7} {'DP':>4}"
    rows = [head, "-" * len(head)]
    for key in ["5090", "pro5000", "h100", "small", "cpu"]:
        p = PROFILES[key]
        rows.append(
            f"{p.name:<8} {p.label:<18} {p.d_model:>7} {f'{p.t_layers}/{p.x_layers}':>6} "
            f"{p.batch_dates:>6} {p.epochs:>6} {p.ensemble:>4} "
            f"{str(p.compile):>7} {str(p.data_parallel):>4}"
        )
    return "\n".join(rows)
