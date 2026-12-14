#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
期货连续合约换月复权模块（比例式向后复权 / Ratio Back-Adjustment）。

设计原则：
1. 保持原始合约报价列（open / high / low / close）完全不变，仅重算 adj_close。
2. 最新合约段累计复权因子为 1.0（最新 K 线 adj_close == close），向历史方向反向累乘
   换月比例因子 roll_ratio = new_open / previous_close：
   - 保证历史 adj_close 恒为正数（避免差值复权产生负价格导致 log(price) 报 NaN）。
   - 完整保留每根 K 线自身的真实收益率（包括换月后第一根 K 线的柱内涨跌 close / open），
     仅消除跨合约切换点（previous_close -> new_open）的展期跳空。
   - 具备严格幂等性：每次均基于原始 open / close 重新计算，重复运行不会叠加复权。
3. 自动兼容非单调合约切换（例如旧合约个别 K 线缺失由新合约短暂填补后再切回旧合约）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("datetime", "open", "close", "contract_month")


@dataclass
class RollAdjustmentSummary:
    """单个期货品种 CSV 的换月复权统计摘要。"""

    symbol: str
    file_path: str
    row_count: int
    roll_count: int
    max_abs_roll_gap_before_pct: float
    max_abs_roll_gap_after_pct: float
    min_cumulative_factor: float
    max_cumulative_factor: float
    invalid_roll_count: int = 0


def compute_ratio_back_adjusted_close(
    price_dataframe: pd.DataFrame,
    precision: int = 6,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    基于原始 open / close / contract_month 计算比例式向后复权收盘价（adj_close）。

    Args:
        price_dataframe: 单个期货品种的 K 线表，须包含 datetime, open, close, contract_month。
        precision: adj_close 保留的小数位数，默认 6 位。

    Returns:
        (adjusted_dataframe, metrics_dict)
    """
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in price_dataframe.columns]
    if missing_columns:
        raise ValueError(f"缺少必要列: {missing_columns}")

    adjusted_dataframe = price_dataframe.copy()
    if adjusted_dataframe.empty:
        return adjusted_dataframe, {
            "row_count": 0,
            "roll_count": 0,
            "max_abs_roll_gap_before_pct": 0.0,
            "max_abs_roll_gap_after_pct": 0.0,
            "min_cumulative_factor": 1.0,
            "max_cumulative_factor": 1.0,
            "invalid_roll_count": 0,
        }

    # 确保按时间升序排列，再重置位置索引便于向量化计算
    if not adjusted_dataframe["datetime"].is_monotonic_increasing:
        adjusted_dataframe = adjusted_dataframe.sort_values("datetime").reset_index(drop=True)

    open_prices = pd.to_numeric(adjusted_dataframe["open"], errors="coerce").to_numpy(dtype=np.float64)
    close_prices = pd.to_numeric(adjusted_dataframe["close"], errors="coerce").to_numpy(dtype=np.float64)
    contract_months = adjusted_dataframe["contract_month"].astype(str).to_numpy()

    row_count = len(adjusted_dataframe)
    roll_indices = np.flatnonzero(contract_months[1:] != contract_months[:-1]) + 1

    # 逐行构建从最新合约向历史方向反向累乘的复权因子
    # 换月发生在索引 roll_index：索引 0 .. roll_index - 1 均需乘以 roll_ratio
    step_ratios = np.ones(row_count, dtype=np.float64)
    invalid_roll_count = 0
    raw_roll_gaps_pct: List[float] = []

    for roll_index in roll_indices:
        previous_close = close_prices[roll_index - 1]
        new_open = open_prices[roll_index]
        if (
            np.isfinite(previous_close)
            and np.isfinite(new_open)
            and previous_close > 0.0
            and new_open > 0.0
        ):
            roll_ratio = new_open / previous_close
            step_ratios[roll_index - 1] = roll_ratio
            raw_roll_gaps_pct.append(abs(roll_ratio - 1.0) * 100.0)
        else:
            invalid_roll_count += 1

    # 从后往前累乘：最新一根 K 线 factor = 1.0
    cumulative_factors = np.cumprod(step_ratios[::-1])[::-1]
    adjusted_close_values = np.round(close_prices * cumulative_factors, decimals=precision)
    adjusted_dataframe["adj_close"] = adjusted_close_values

    # 校验调整后跨换月点（前一根 adj_close -> 当前根复权后 open）的残留跳空
    # 理论上复权后 new_open_adj / prev_close_adj == 1.0（残留跳空为 0.0%）
    adjusted_roll_gaps_pct: List[float] = []
    for roll_index in roll_indices:
        previous_adj_close = adjusted_close_values[roll_index - 1]
        new_adj_open = open_prices[roll_index] * cumulative_factors[roll_index]
        if (
            np.isfinite(previous_adj_close)
            and np.isfinite(new_adj_open)
            and previous_adj_close > 0.0
            and new_adj_open > 0.0
        ):
            adjusted_roll_gaps_pct.append(abs(new_adj_open / previous_adj_close - 1.0) * 100.0)

    metrics = {
        "row_count": row_count,
        "roll_count": int(len(roll_indices)),
        "max_abs_roll_gap_before_pct": float(max(raw_roll_gaps_pct)) if raw_roll_gaps_pct else 0.0,
        "max_abs_roll_gap_after_pct": float(max(adjusted_roll_gaps_pct)) if adjusted_roll_gaps_pct else 0.0,
        "min_cumulative_factor": float(np.nanmin(cumulative_factors)),
        "max_cumulative_factor": float(np.nanmax(cumulative_factors)),
        "invalid_roll_count": invalid_roll_count,
    }
    return adjusted_dataframe, metrics


def _write_csv_atomically(dataframe: pd.DataFrame, target_path: Path) -> None:
    """通过临时文件原子替换写入 CSV，避免中途中断导致原数据损坏。"""
    temporary_path = target_path.with_suffix(target_path.suffix + ".tmp")
    dataframe.to_csv(temporary_path, index=False)
    os.replace(temporary_path, target_path)


def _find_combined_csv_path(directory_path: Path) -> Optional[Path]:
    """查找目录下已存在的合并 CSV（忽略 macOS 的 ._* 隐藏文件）。"""
    candidates = sorted(
        file_path
        for file_path in directory_path.glob("*combined*.csv")
        if not file_path.name.startswith("._")
    )
    return candidates[0] if candidates else None


def adjust_futures_directory(
    directory_path: Path,
    dry_run: bool = False,
    rebuild_combined: bool = True,
) -> Dict[str, Any]:
    """
    批量对单个期货数据目录下的 tickers/*.csv 执行比例向后换月复权，
    并按需重建合并 CSV 文件。

    Args:
        directory_path: 期货数据目录（其下应有 tickers/ 子目录）。
        dry_run: 为 True 时只计算并汇报统计，不写回磁盘。
        rebuild_combined: 若目录原本存在 *combined*.csv，是否用复权后的单品种文件重建。

    Returns:
        目录级汇总报告字典。
    """
    tickers_directory = directory_path / "tickers"
    if not tickers_directory.is_dir():
        raise FileNotFoundError(f"未找到 tickers 目录: {tickers_directory}")

    ticker_csv_files = sorted(
        file_path
        for file_path in tickers_directory.glob("*.csv")
        if not file_path.name.startswith("._")
    )

    summaries: List[RollAdjustmentSummary] = []
    adjusted_frames: List[pd.DataFrame] = []

    for csv_path in ticker_csv_files:
        raw_dataframe = pd.read_csv(csv_path)
        adjusted_dataframe, metrics = compute_ratio_back_adjusted_close(raw_dataframe)

        symbol = (
            str(adjusted_dataframe["ticker"].iloc[0])
            if ("ticker" in adjusted_dataframe.columns and not adjusted_dataframe.empty)
            else csv_path.stem.split("_")[0]
        )

        summaries.append(
            RollAdjustmentSummary(
                symbol=symbol,
                file_path=str(csv_path),
                row_count=metrics["row_count"],
                roll_count=metrics["roll_count"],
                max_abs_roll_gap_before_pct=metrics["max_abs_roll_gap_before_pct"],
                max_abs_roll_gap_after_pct=metrics["max_abs_roll_gap_after_pct"],
                min_cumulative_factor=metrics["min_cumulative_factor"],
                max_cumulative_factor=metrics["max_cumulative_factor"],
                invalid_roll_count=metrics["invalid_roll_count"],
            )
        )

        if not dry_run:
            _write_csv_atomically(adjusted_dataframe, csv_path)
            if rebuild_combined:
                adjusted_frames.append(adjusted_dataframe)

    combined_csv_path = _find_combined_csv_path(directory_path)
    combined_rebuilt = False
    combined_row_count = 0

    if rebuild_combined and combined_csv_path is not None:
        if not dry_run and adjusted_frames:
            combined_dataframe = pd.concat(adjusted_frames, ignore_index=True)
            _write_csv_atomically(combined_dataframe, combined_csv_path)
            combined_rebuilt = True
            combined_row_count = len(combined_dataframe)
        else:
            combined_row_count = sum(item.row_count for item in summaries)

    return {
        "directory": str(directory_path),
        "file_count": len(summaries),
        "total_rows": sum(item.row_count for item in summaries),
        "total_rolls": sum(item.roll_count for item in summaries),
        "max_gap_before_pct": max((item.max_abs_roll_gap_before_pct for item in summaries), default=0.0),
        "max_gap_after_pct": max((item.max_abs_roll_gap_after_pct for item in summaries), default=0.0),
        "invalid_rolls": sum(item.invalid_roll_count for item in summaries),
        "combined_csv": str(combined_csv_path) if combined_csv_path else None,
        "combined_rebuilt": combined_rebuilt,
        "combined_row_count": combined_row_count,
        "summaries": summaries,
    }
