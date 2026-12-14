#!/usr/bin/env python3
"""下载 FNSPID 新闻数据集（Financial News and Stock Price Integration Dataset）。

默认目标：``Stock_news/All_external.csv``（约 5.5 GiB、约 297 万条美股新闻，带 ticker 与时间戳）。
落盘目录：``data/news_archive/fnspid/``，之后用 ``scripts/import_news_archive.py`` 灌入 sqlite。

为什么单独写这个脚本：``huggingface_hub`` 直连时，文件实际来自 ``cdn-lfs.huggingface.co``，
该域名在部分网络下不可达（表现为下载卡在 0 字节），且 HF 的 ``resolve`` 端点可能直接返回 401。
本脚本先做连通性自检，再支持代理 / 镜像 / token 三种绕行方式，避免盲目重试。

用法：
  # 1) 只自检，不下载：打印 resolve / LFS CDN 的 HTTP 状态与文件大小
  python3 scripts/download_fnspid.py --check

  # 2) 直连下载（默认；需要 cdn-lfs.huggingface.co 可达）
  python3 scripts/download_fnspid.py

  # 3) 走本地代理（先启动 Clash / v2ray，端口按实际填）
  python3 scripts/download_fnspid.py --proxy http://127.0.0.1:7890

  # 4) 用镜像 + token
  python3 scripts/download_fnspid.py --endpoint https://hf-mirror.com --token hf_xxx

  # 5) 只下 README 验证链路（几 KB，适合排障）
  python3 scripts/download_fnspid.py --filename README.md
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = "Zihan1004/FNSPID"
DEFAULT_FILE = "Stock_news/All_external.csv"   # 297 万条主文件（另有大文件 nasdaq_exteral_data.csv 22 GiB）
DEFAULT_DIR = "data/news_archive/fnspid"
HF_BASE = "https://huggingface.co"
LFS_HOST = "https://cdn-lfs.huggingface.co"


def resolve_url(endpoint: str, filename: str, repo: str = REPO) -> str:
    ep = endpoint.rstrip("/")
    # datasets 的 resolve 路径必须带 /datasets 前缀，否则镜像会 308 回源
    return f"{ep}/datasets/{repo}/resolve/main/{filename}"


def check(endpoint: str, filename: str, proxy: str | None) -> int:
    """Probe the resolve endpoint and the LFS CDN; return process exit code."""
    try:
        import requests
    except ImportError:
        print("需要 requests：pip install requests", file=sys.stderr)
        return 2

    proxies = {"http": proxy, "https": proxy} if proxy else None
    url = resolve_url(endpoint, filename)
    print(f"[check] resolve: {url}")
    try:
        r = requests.head(url, allow_redirects=True, timeout=15, proxies=proxies)
        print(f"[check]   状态 {r.status_code}  最终 URL {r.url[:120]}")
        size = r.headers.get("content-length")
        if size:
            print(f"[check]   文件大小 {int(size) / 2**20:.1f} MiB")
        if r.status_code == 401:
            print("[check]   401：多为该网络下 HF 边缘拒绝或需要 --token；先试 --proxy")
    except Exception as exc:  # noqa: BLE001
        print(f"[check]   resolve 失败：{exc}")

    print(f"[check] LFS CDN: {LFS_HOST}")
    try:
        r = requests.head(LFS_HOST, timeout=10, proxies=proxies)
        print(f"[check]   状态 {r.status_code}")
    except Exception as exc:  # noqa: BLE001
        print(f"[check]   不可达：{exc}（这是下载卡在 0 字节的直接原因）")
    return 0


def download(endpoint: str, filename: str, local_dir: str, proxy: str | None, token: str | None) -> int:
    if proxy:
        # huggingface_hub 走 requests，环境变量对它同样生效
        os.environ["HTTP_PROXY"] = proxy
        os.environ["HTTPS_PROXY"] = proxy
        print(f"[download] 使用代理 {proxy}")
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
        print(f"[download] 使用 endpoint {endpoint}")
    if token:
        os.environ["HF_TOKEN"] = token

    from huggingface_hub import hf_hub_download

    out_dir = Path(local_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {REPO}:{filename} -> {out_dir}（断点续传由 huggingface_hub 自动处理）")
    try:
        # 注意：huggingface_hub >=1.0 已移除 resume 参数，断点续传默认开启
        path = hf_hub_download(REPO, filename, repo_type="dataset", local_dir=str(out_dir))
    except Exception as exc:  # noqa: BLE001
        print(f"[download] 失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "[download] 排查顺序：① 先 --check 看 resolve/LFS 状态；② 用 --proxy 走本地代理；"
            "③ 换 --endpoint 镜像；④ 在能访问 HF 的机器（如 H100）下载后用 rsync 拷回。",
            file=sys.stderr,
        )
        return 1
    size = Path(path).stat().st_size if Path(path).exists() else 0
    print(f"[download] 完成：{path}（{size / 2**20:.1f} MiB）")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="下载 FNSPID 新闻数据集（带连通性自检）")
    ap.add_argument("--repo", default=REPO, help=f"HF 数据集 repo（默认 {REPO}）")
    ap.add_argument("--filename", default=DEFAULT_FILE, help=f"仓库内文件路径（默认 {DEFAULT_FILE}）")
    ap.add_argument("--local-dir", default=DEFAULT_DIR, help=f"落盘目录（默认 {DEFAULT_DIR}）")
    ap.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", HF_BASE), help="HF endpoint / 镜像")
    ap.add_argument("--proxy", default=None, help="代理，如 http://127.0.0.1:7890")
    ap.add_argument("--token", default=os.getenv("HF_TOKEN"), help="HF token（匿名被限时使用）")
    ap.add_argument("--check", action="store_true", help="只做连通性自检，不下载")
    args = ap.parse_args()

    if args.check:
        raise SystemExit(check(args.endpoint, args.filename, args.proxy))
    raise SystemExit(download(args.endpoint, args.filename, args.local_dir, args.proxy, args.token))


if __name__ == "__main__":
    main()
