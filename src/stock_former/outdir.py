"""输出目录日期命名工具（低耦合，仅依赖标准库）。

多次训练若共用同一个 ``--out-dir``，后一次会覆盖前一次的 ``final_model.pt`` /
``oos_scores.npy`` / 绩效表。本模块只提供两个纯函数：

- :func:`apply_date_tag`：训练前把目录改成 ``<out_dir>_<YYYYMMDD>``；
- :func:`resolve_out_dir`：推理 / 执行前若给定目录不存在，自动回退到同级目录下
  最新的 ``<out_dir>_<YYYYMMDD>``，不用手动记住上次训练的日期。

刻意不导入 torch / ``SFConfig``，任何脚本都可以安全引用。
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

DATE_FMT = "%Y%m%d"
_DATE_SUFFIX = re.compile(r"_\d{8}$")


def today_tag(fmt: str = DATE_FMT) -> str:
    """返回当天日期标签，默认 ``YYYYMMDD``（如 ``20261211``）。"""
    return dt.datetime.now().strftime(fmt)


def has_date_tag(out_dir: str | Path) -> bool:
    """目录名是否已带 ``_YYYYMMDD`` 后缀（用于幂等判断）。"""
    return bool(_DATE_SUFFIX.search(Path(out_dir).name))


def apply_date_tag(out_dir: str | Path, tag: str | None = None, fmt: str = DATE_FMT) -> str:
    """训练用：给 ``out_dir`` 追加日期后缀；已带日期后缀时原样返回（幂等）。

    Args:
        out_dir: 基础输出目录，如 ``src/strategies/output/sf_1h_1b``。
        tag: 自定义标签（如 ``exp1``）；为空则使用当天日期。
        fmt: 日期格式，默认 ``%Y%m%d``。

    Returns:
        追加后缀后的目录字符串，如 ``src/strategies/output/sf_1h_1b_20261211``。
    """
    path = Path(out_dir)
    if has_date_tag(path):
        return str(path)
    suffix = tag if tag else today_tag(fmt)
    return str(path.with_name(f"{path.name}_{suffix}"))


def resolve_out_dir(out_dir: str | Path) -> str:
    """推理 / 执行用：目录存在则原样返回，否则回退到同级最新的日期目录。

    例如 ``--out-dir src/strategies/output/sf_1h_1b`` 未命中时，会自动匹配
    ``sf_1h_1b_20261211``、``sf_1h_1b_20261210`` 中日期最大（按目录名排序）的一个。
    """
    path = Path(out_dir)
    if path.exists():
        return str(path)
    parent = path.parent if str(path.parent) else Path(".")
    if not parent.is_dir():
        return str(path)
    candidates = sorted(
        (d for d in parent.glob(f"{path.name}_*") if d.is_dir() and has_date_tag(d)),
        key=lambda d: d.name,
    )
    return str(candidates[-1]) if candidates else str(path)
