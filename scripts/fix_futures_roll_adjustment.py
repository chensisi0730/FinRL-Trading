#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量修复本地美国期货数据的换月复权（adj_close）。

用法：
  # 预览全部默认期货目录（不改写文件）
  /home/css/miniconda3/bin/python3 scripts/fix_futures_roll_adjustment.py --dry-run

  # 修复全部默认期货目录（tickers/*.csv + 合并 CSV）
  /home/css/miniconda3/bin/python3 scripts/fix_futures_roll_adjustment.py

  # 仅修复指定目录
  /home/css/miniconda3/bin/python3 scripts/fix_futures_roll_adjustment.py --dirs data/futures_5m data/index_futures_1h
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.futures_roll_adjust import adjust_futures_directory


DEFAULT_FUTURES_DIRS = [
    "data/futures_1m",
    "data/futures_1m_eth",
    "data/futures_5m",
    "data/futures_5m_eth",
    "data/futures_15m",
    "data/futures_15m_eth",
    "data/index_futures_1h",
]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量对本地期货 CSV 执行比例式向后换月复权")
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=None,
        help="要处理的期货数据目录列表（默认处理 data/ 下全部 7 个期货目录）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅统计修复前后换月跳空，不改写任何文件",
    )
    parser.add_argument(
        "--no-rebuild-combined",
        action="store_true",
        help="不重建目录下的 *combined*.csv 合并文件",
    )
    return parser.parse_args()


def resolve_target_directories(raw_dirs: List[str] | None) -> List[Path]:
    candidates = raw_dirs if raw_dirs else DEFAULT_FUTURES_DIRS
    resolved: List[Path] = []
    for raw_path in candidates:
        directory_path = Path(raw_path)
        if not directory_path.is_absolute():
            directory_path = PROJECT_ROOT / directory_path
        if directory_path.is_dir():
            resolved.append(directory_path)
        else:
            print(f"[跳过] 目录不存在: {directory_path}")
    return resolved


def main() -> None:
    arguments = parse_arguments()
    target_directories = resolve_target_directories(arguments.dirs)
    if not target_directories:
        raise SystemExit("未找到任何可处理的期货数据目录。")

    mode_label = "DRY-RUN（仅预览）" if arguments.dry_run else "WRITE（写回磁盘）"
    print(f"=== 期货换月复权修复 [{mode_label}] ===")
    started_at = time.time()

    for directory_path in target_directories:
        dir_start = time.time()
        report = adjust_futures_directory(
            directory_path=directory_path,
            dry_run=arguments.dry_run,
            rebuild_combined=not arguments.no_rebuild_combined,
        )
        elapsed_seconds = time.time() - dir_start
        combined_note = (
            f" | 合并表已重建({report['combined_row_count']}行)"
            if report["combined_rebuilt"]
            else (f" | 合并表待重建({report['combined_csv']})" if report["combined_csv"] else " | 无合并表")
        )
        print(
            f"  {directory_path.name:18s} | 品种={report['file_count']:2d} | "
            f"行数={report['total_rows']:7d} | 换月={report['total_rolls']:3d} | "
            f"最大跳空: {report['max_gap_before_pct']:6.2f}% -> {report['max_gap_after_pct']:.4f}% | "
            f"耗时={elapsed_seconds:.1f}s{combined_note}"
        )

    print(f"=== 完成，总耗时 {time.time() - started_at:.1f}s ===")


if __name__ == "__main__":
    main()
