"""Optional run-to-run reproducibility controls for StockFormer training.

By default PyTorch on CUDA is *not* bit-wise reproducible: cuBLAS/cuDNN may pick
different kernels per launch, and reductions inside attention / normalization use
non-deterministic atomics. With bf16 + TF32 + ``torch.compile`` those tiny
differences grow during backprop, so the same seed can land on a slightly
different model and a slightly different OOS CAGR (order of ±1 percentage point
on a 12-year daily sample).

This module only toggles global flags. It is deliberately dependency-free (torch
only) and is *not* imported by default, so production training keeps its speed.

Typical use (reproducibility study, not production):

    from src.stock_former.determinism import enable_determinism
    enable_determinism()          # before building the model / first forward
    ...
    run_stockformer.py walkforward --deterministic --no-compile --out-dir <new dir>

Costs: TF32 off + deterministic kernels typically slow training by 5–20%, and
``torch.compile`` should be disabled because fused kernels are not guaranteed to
reproduce element-wise rounding.
"""

from __future__ import annotations

import os

import torch


def enable_determinism(strict: bool = True) -> None:
    """Force deterministic CUDA kernels; call once before the first forward pass.

    Args:
        strict: ``True`` (default) raises on operators without a deterministic
            implementation and switches Flash Attention / memory-efficient attention
            backward to the deterministic path — required for true run-to-run
            reproducibility. ``False`` only emits a warning, which is faster but leaves
            attention backward non-deterministic (run-to-run drift of ~1pp CAGR).
    """
    # Must be set before the first cuBLAS call, otherwise it is ignored.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=not strict)

    print(
        "[determinism] cudnn.deterministic=True, TF32=off, "
        f"use_deterministic_algorithms(warn_only={not strict})",
        flush=True,
    )
