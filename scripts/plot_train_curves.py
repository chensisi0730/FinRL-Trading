#!/usr/bin/env python3
"""训练曲线可视化：从训练日志中解析 loss（损失）与 val IC（验证集信息系数）并绘图。

日志来源为 StockFormer 训练输出，两种格式都支持：

- 单卡 / DataParallel：``  [final s0] ep 01 loss +0.3475 val IC +0.0118 | 0.9 it/s, ...``
- FSDP（完全分片数据并行）：``  [FSDP ep 01] loss +0.2874 val IC +0.0118 | ... tok/s``

用法：
    $PY scripts/plot_train_curves.py                                  # 默认读 logs/sf_1h_train.log
    $PY scripts/plot_train_curves.py logs/sf_1h_train.log --out figs/sf_1h_curves.png
    $PY scripts/plot_train_curves.py logs/a.log logs/b.log --out figs/cmp.png   # 多日志叠加对比

依赖仅 matplotlib，不导入 torch，可独立运行。
"""

from __future__ import annotations

import argparse
import re
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无显示环境（服务器 / SSH）直接出图
import matplotlib.pyplot as plt  # noqa: E402

# 每条曲线一个组：tag（种子 / 阶段名）-> [(epoch, loss, val_ic), ...]
Curve = list[tuple[int, float, float]]

# ① 带方括号标签 + ep 在括号外：  [final s0] ep 01 loss +0.3475 val IC +0.0118
_PAT_TAG = re.compile(
    r"\[(?P<tag>[^\]]+)\]\s*ep\s*(?P<ep>\d+)\s+"
    r"loss\s+(?P<loss>[-+]?\d+\.\d+)\s+val\s+IC\s+(?P<ic>[-+]?\d+\.\d+)"
)
# ② FSDP 把 ep 写在括号内：  [FSDP ep 01] loss +0.2874 val IC +0.0118
_PAT_FSDP = re.compile(
    r"\[FSDP\s+ep\s*(?P<ep>\d+)\]\s*"
    r"loss\s+(?P<loss>[-+]?\d+\.\d+)\s+val\s+IC\s+(?P<ic>[-+]?\d+\.\d+)"
)


def parse_log(path: Path) -> "OrderedDict[str, Curve]":
    """解析单个日志，按标签（种子 / 阶段）分组返回曲线数据。"""
    curves: "OrderedDict[str, Curve]" = OrderedDict()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _PAT_TAG.search(line)
        tag = m.group("tag").strip() if m else None
        if m is None:
            m = _PAT_FSDP.search(line)
            tag = "FSDP"
        if m is None:
            continue
        curves.setdefault(f"{path.stem}:{tag}", []).append(
            (int(m.group("ep")), float(m.group("loss")), float(m.group("ic")))
        )
    return curves


def plot(curves: "OrderedDict[str, Curve]", out: Path, title: str) -> None:
    """双栏图：上 loss（越低越好）、下 val IC（越高越好）。"""
    fig, (ax_loss, ax_ic) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [1, 1]}
    )
    colors = plt.get_cmap("tab10").colors

    for i, (tag, pts) in enumerate(curves.items()):
        pts = sorted(pts)
        eps = [p[0] for p in pts]
        losses = [p[1] for p in pts]
        ics = [p[2] for p in pts]
        c = colors[i % len(colors)]

        ax_loss.plot(eps, losses, marker="o", ms=4, lw=1.6, color=c, label=tag)
        ax_ic.plot(eps, ics, marker="o", ms=4, lw=1.6, color=c, label=tag)

        # 标注该组 val IC 的最高点（最优早停轮次）
        best_ep, best_ic = max(pts, key=lambda p: p[2])[0], max(ics)
        ax_ic.scatter([best_ep], [best_ic], s=70, facecolors="none", edgecolors=c, lw=1.8, zorder=5)
        ax_ic.annotate(
            f"{best_ic:+.4f}",
            (best_ep, best_ic),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color=c,
        )

    ax_loss.set_ylabel("Train loss (lower is better)")
    ax_loss.set_title(title)
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(fontsize=8, ncol=2)

    ax_ic.axhline(0.0, color="gray", lw=1.0, ls="--", alpha=0.8)
    ax_ic.set_ylabel("Val IC (higher is better)")
    ax_ic.set_xlabel("Epoch")
    ax_ic.grid(alpha=0.3)
    ax_ic.legend(fontsize=8, ncol=2)

    # 留出顶部空间，避免最优 IC 标注被裁切
    ax_loss.margins(y=0.10)
    ax_ic.margins(y=0.20)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot train loss & val IC curves from StockFormer logs")
    ap.add_argument("logs", nargs="*", default=["logs/sf_1h_train.log"], help="一个或多个训练日志路径")
    ap.add_argument("--out", help="输出图片路径（默认 <首个日志目录>/<首个日志名>_curves.png）")
    ap.add_argument("--title", default="StockFormer Training Curves", help="图标题")
    args = ap.parse_args()

    curves: "OrderedDict[str, Curve]" = OrderedDict()
    for p in map(Path, args.logs):
        if not p.exists():
            print(f"skip (not found): {p}")
            continue
        curves.update(parse_log(p))
    if not curves:
        raise SystemExit("no 'loss ... val IC ...' lines parsed; check the log path/format")

    out = Path(args.out) if args.out else Path(args.logs[0]).with_name(f"{Path(args.logs[0]).stem}_curves.png")
    plot(curves, out, args.title)

    print(f"{'curve':<28}{'epochs':>8}{'best IC':>10}{'best ep':>9}{'final loss':>12}")
    for tag, pts in curves.items():
        pts = sorted(pts)
        best = max(pts, key=lambda x: x[2])
        print(f"{tag:<28}{len(pts):>8}{best[2]:>+10.4f}{best[0]:>9}{pts[-1][1]:>+12.4f}")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
