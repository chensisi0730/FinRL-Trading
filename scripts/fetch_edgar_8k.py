#!/usr/bin/env python3
"""SEC EDGAR 8-K 重大事件公告下载器（官方免费接口、20 年+ 全历史、零 LLM 成本）。

## 为什么用 8-K

8-K（Current Report，重大事件即时报告）是美股**唯一强制、结构化、免费**的事件披露渠道：
公司必须在事件发生后 4 个交易日内申报，并在头部标注 **item 编号**（如 2.02 业绩、2.01 并购、
5.02 高管变动、1.03 破产、4.02 财报重述）。item 编号天然就是事件标签，
**不需要大模型读文本就能生成高信噪比的情绪/事件因子**，也没有版权问题。

## 数据链路（全部官方免费）

1. `https://www.sec.gov/files/company_tickers.json`
   ticker（股票代码）→ CIK（Central Index Key，SEC 中央索引号）映射，缓存到本地。
2. `https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&ticker=XXX&output=atom`
   兜底：对已退市但 SEC 仍保留代码的公司补全 CIK（未上市名不会命中，会自动跳过）。
3. `https://data.sec.gov/submissions/CIK##########.json`
   单家公司的全部申报索引。只取最近约 1000 条不够 20 年，因此还要顺着
   `filings.files[].name` 继续拉 `CIK##########-submissions-00N.json` 历史归档。
4. 可选 `.../data/{cik}/{accession}/index.json` + 附件（EX-99 新闻稿正文）
   `--fetch-text` 打开后把正文摘要写进 `summary`，供 `qwen3.8` 二次打分。

## 产物

- `data/stock_former/news_sentiment_cache.sqlite` 的 `articles` 表（与现有新闻管线同一张表，
  训练侧 `src/stock_former/news_features.py` 无需任何改动即可读到）。
  - `source = "sec_edgar_8k"`
  - `sentiment_score` 默认由 item 规则直接给出（`model = "edgar_8k_items_rule_v1"`），
    加 `--no-rule-score` 则留空，交给 `scripts/build_news_sentiment_features.py` 的 qwen3.8 打分。
- `data/news_archive/edgar_8k/edgar_8k_filings.csv`：人可读的事件明细（含 CIK / accession / items）。
- `data/news_archive/edgar_8k/ticker_cik_map.csv`：ticker→CIK 解析结果（含来源，可人工修正后复用）。

## 用法

```bash
# 1) 冒烟测试：只跑 5 家，不写库
python3 scripts/fetch_edgar_8k.py --tickers AAPL,MSFT,KO,XOM,JPM --dry-run

# 2) 正式全量：标普 500 历史成分股，2004 年至今（约 800 家可解析、10 分钟量级）
python3 scripts/fetch_edgar_8k.py

# 3) 只要 2015 年以后（对齐 StockFormer 面板）
python3 scripts/fetch_edgar_8k.py --start 2015-01-01

# 4) 抓业绩/其他事件新闻稿正文，并留空分数交给 qwen3.8 打分
python3 scripts/fetch_edgar_8k.py --start 2024-01-01 --fetch-text --text-items 2.02,8.01 --no-rule-score
python3 scripts/build_news_sentiment_features.py --skip-fetch --llm-workers 6 --batch-size 15

# 5) 只装 CIK 映射表，不下载（先确认覆盖率）
python3 scripts/fetch_edgar_8k.py --map-only
```

## 注意事项

- SEC 要求请求带可联系的 `User-Agent`（本脚本用环境变量 `SEC_USER_AGENT`，默认带邮箱占位，
  **正式使用请改成自己的邮箱**），并限制 **不超过 10 请求/秒**，默认 `--requests-per-second 5`。
- `acceptanceDateTime` 字段官方标注为 `Z`（UTC），但实际是**美东时间字符串**（SEC 历史遗留问题）。
  本脚本按美东时间解析，再用 16:00 收盘规则换算 `effective_date`，与
  `src/stock_former/llm_sentiment.py::align_to_trading_date` 完全一致：收盘前披露算当日、
  收盘后披露顺延到下一交易日，**不产生前视偏差（look-ahead bias）**。
- 电子化 item 编号从 2004 年开始完整，2004 年以前大多为空，因此默认 `--start 2004-01-01`。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import date as DateType, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

# 与仓库其余模块（llm_sentiment / settings）保持一致：启动时加载 .env，
# 这样 SEC_USER_AGENT 写在 .env 里也能生效（override=False：命令行 export 优先）。
def _load_env_file(path: Path) -> None:
    """加载 .env；优先 python-dotenv，缺失时（如系统 python3.10 未装）用极简解析兜底。"""
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(path, override=False)
        return
    except ImportError:
        pass
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_env_file(ROOT / ".env")

NY_TZ = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
DEFAULT_USER_AGENT = os.getenv(
    "SEC_USER_AGENT",
    "FinRL-Trading/1.0 (academic research; contact: css@example.com)",
)
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_FILE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_DIR_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/index.json"
ARCHIVE_FILE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{filename}"
BROWSE_ATOM_URL = (
    "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&ticker={ticker}"
    "&type=8-K&dateb=&owner=include&count=10&output=atom"
)

DEFAULT_OUT_DIR = "data/news_archive/edgar_8k"
DEFAULT_DB = "data/stock_former/news_sentiment_cache.sqlite"
DEFAULT_CONSTITUENTS = "data/sp500_historical_constituents.csv"
RULE_MODEL_NAME = "edgar_8k_items_rule_v1"
SOURCE_NAME = "sec_edgar_8k"


# ---------------------------------------------------------------------------
# 8-K item 目录：编号 → 中文释义 + 规则情绪分
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ItemSpec:
    """单个 8-K item 编号的语义与规则打分（score 为 [-1, 1] 的事件极性）。"""

    code: str
    name_en: str
    name_zh: str
    score: float
    event_tag: str
    confidence: float
    severe_negative: bool = False
    severe_positive: bool = False


ITEM_CATALOG: Dict[str, ItemSpec] = {
    # 第 1 章：注册人业务与运营
    "1.01": ItemSpec("1.01", "Entry into a Material Definitive Agreement", "签订重大最终协议", 0.15, "material_agreement", 0.55),
    "1.02": ItemSpec("1.02", "Termination of a Material Definitive Agreement", "重大协议终止", -0.50, "agreement_terminated", 0.70),
    "1.03": ItemSpec("1.03", "Bankruptcy or Receivership", "破产或接管", -0.95, "bankruptcy", 0.95, severe_negative=True),
    "1.04": ItemSpec("1.04", "Mine Safety Violations", "矿山安全违规", -0.30, "mine_safety", 0.60),
    "1.05": ItemSpec("1.05", "Material Cybersecurity Incidents", "重大网络安全事件", -0.65, "cyber_incident", 0.85, severe_negative=True),
    # 第 2 章：财务信息
    "2.01": ItemSpec("2.01", "Completion of Acquisition or Disposition of Assets", "完成收购或资产出售", 0.35, "merger_completed", 0.70),
    "2.02": ItemSpec("2.02", "Results of Operations and Financial Condition", "经营业绩与财务状况（财报发布）", 0.00, "earnings_release", 0.45),
    "2.03": ItemSpec("2.03", "Creation of a Direct Financial Obligation", "新增直接财务义务（举债）", -0.10, "debt_obligation", 0.55),
    "2.04": ItemSpec("2.04", "Triggering Events That Accelerate a Financial Obligation", "债务加速到期触发事件", -0.45, "debt_acceleration", 0.75),
    "2.05": ItemSpec("2.05", "Costs Associated with Exit or Disposal Activities", "退出或处置活动相关成本", -0.40, "restructuring_cost", 0.70),
    "2.06": ItemSpec("2.06", "Material Impairments", "重大资产减值", -0.70, "impairment", 0.85, severe_negative=True),
    # 第 3 章：证券与交易市场
    "3.01": ItemSpec("3.01", "Notice of Delisting or Failure to Satisfy a Listing Rule", "退市通知或不符合上市规则", -0.80, "delisting_notice", 0.90, severe_negative=True),
    "3.02": ItemSpec("3.02", "Unregistered Sales of Equity Securities", "未注册股权发行（股本摊薄）", -0.15, "equity_dilution", 0.55),
    "3.03": ItemSpec("3.03", "Material Modification to Rights of Security Holders", "证券持有人权利重大变更", -0.20, "holder_rights_change", 0.55),
    # 第 4 章：会计师与财务报表
    "4.01": ItemSpec("4.01", "Changes in Certifying Accountant", "更换审计会计师事务所", -0.25, "auditor_change", 0.65),
    "4.02": ItemSpec("4.02", "Non-Reliance on Previously Issued Financial Statements", "前期财报不再可靠（财务重述）", -0.85, "restatement", 0.92, severe_negative=True),
    # 第 5 章：公司治理与管理层
    "5.01": ItemSpec("5.01", "Changes in Control of Registrant", "控制权变更", 0.10, "change_of_control", 0.60),
    "5.02": ItemSpec("5.02", "Departure or Appointment of Directors or Officers", "董事或高管变动", -0.15, "officer_change", 0.60),
    "5.03": ItemSpec("5.03", "Amendments to Articles or Bylaws; Change in Fiscal Year", "公司章程修订或财年变更", 0.00, "bylaw_amendment", 0.45),
    "5.04": ItemSpec("5.04", "Temporary Suspension of Trading Under Benefit Plans", "员工福利计划暂停交易", -0.10, "plan_trading_suspension", 0.50),
    "5.05": ItemSpec("5.05", "Amendments to Code of Ethics", "道德准则修订", 0.00, "ethics_amendment", 0.45),
    "5.06": ItemSpec("5.06", "Change in Shell Company Status", "壳公司状态变更", 0.00, "shell_status_change", 0.45),
    "5.07": ItemSpec("5.07", "Submission of Matters to a Vote of Security Holders", "股东大会表决结果", 0.00, "shareholder_vote", 0.45),
    "5.08": ItemSpec("5.08", "Shareholder Director Nominations", "股东提名董事", 0.00, "shareholder_nomination", 0.45),
    # 第 6 章：资产支持证券（与个股选股基本无关，仅登记）
    "6.01": ItemSpec("6.01", "ABS Informational and Computational Material", "资产证券化信息材料", 0.00, "abs_disclosure", 0.40),
    "6.02": ItemSpec("6.02", "Change of Servicer or Trustee", "资产证券化服务商或受托人变更", 0.00, "abs_servicer_change", 0.40),
    "6.03": ItemSpec("6.03", "Change in Credit Enhancement", "资产证券化信用增级变更", 0.00, "abs_credit_change", 0.40),
    "6.04": ItemSpec("6.04", "Failure to Make a Required Distribution", "资产证券化未按期分配", -0.20, "abs_distribution_failure", 0.55),
    "6.05": ItemSpec("6.05", "Securities Act Updating Disclosure", "证券法披露信息更新", 0.00, "abs_disclosure_update", 0.40),
    # 第 7/8/9 章
    "7.01": ItemSpec("7.01", "Regulation FD Disclosure", "公平披露规则（Reg FD）披露", 0.05, "reg_fd", 0.40),
    "8.01": ItemSpec("8.01", "Other Events", "其他重大事件（诉讼、指引调整等）", 0.00, "other_events", 0.35),
    "9.01": ItemSpec("9.01", "Financial Statements and Exhibits", "财务报表与附件", 0.00, "exhibits", 0.30),
    # 伪 item：6-K（外国私人发行人报告）没有 item 编号体系，只能给中性占位
    "6K": ItemSpec("6K", "Report of Foreign Private Issuer", "外国私人发行人报告（6-K，无 item 编号）", 0.00, "foreign_6k", 0.30),
}

# 纯附件申报（只有 9.01）几乎不含信息量，默认剔除
EXHIBIT_ONLY_CODES = {"9.01"}


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def norm_ticker_key(ticker: str) -> str:
    """把 `BRK.B` / `BRK-B` / `brk b` 归一成 `BRKB`，用于跨数据源比较代码。"""
    return re.sub(r"[^A-Z0-9]", "", str(ticker).strip().upper())


def display_ticker(ticker: str) -> str:
    """把代码归一成面板口径（`BRK-B` → `BRK.B`），与 `llm_sentiment.norm_ticker` 一致。"""
    return str(ticker).strip().upper().replace("-", ".").replace("/", ".")


class RateLimiter:
    """最小间隔限速器（SEC 官方限制 10 请求/秒，默认取 5 更保险）。

    多线程共享同一个限速器时，锁保证「全局」限速而不是「每线程」限速。
    """

    def __init__(self, requests_per_second: float) -> None:
        self.min_interval = 1.0 / max(float(requests_per_second), 0.1)
        self._next_at = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_at:
                time.sleep(self._next_at - now)
                now = time.monotonic()
            self._next_at = now + self.min_interval


class SecClient:
    """带限速 / 重试 / 正确 UA 的 SEC 请求封装。"""

    def __init__(
        self,
        user_agent: str,
        requests_per_second: float,
        timeout: int = 30,
        limiter: Optional[RateLimiter] = None,
        stats: Optional[Dict[str, int]] = None,
    ) -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json, text/html, application/xml;q=0.9, */*;q=0.8",
            }
        )
        # 多线程并发时传入同一个 limiter / stats，实现全局限速与统一计数
        self.limiter = limiter or RateLimiter(requests_per_second)
        self.stats = stats if stats is not None else {"requests": 0, "retries": 0, "errors": 0}
        self._stats_lock = threading.Lock()
        self.timeout = timeout

    def _bump(self, key: str) -> None:
        with self._stats_lock:
            self.stats[key] = self.stats.get(key, 0) + 1

    def get(self, url: str, as_json: bool = True, retries: int = 4) -> Any:
        """GET 一个 URL；成功返回 json/文本，永久性失败（404）返回 None。"""
        for attempt in range(retries):
            self.limiter.wait()
            self._bump("requests")
            try:
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                self._bump("errors")
                if attempt == retries - 1:
                    print(f"[warn] 请求失败 {url}: {exc}", file=sys.stderr, flush=True)
                    return None
                time.sleep(2**attempt)
                self._bump("retries")
                continue

            if resp.status_code == 200:
                if not as_json:
                    return resp.text
                try:
                    return resp.json()
                except ValueError:
                    return None
            if resp.status_code == 404:
                return None
            if resp.status_code in (403, 429, 500, 502, 503, 504):
                self._bump("retries")
                time.sleep(2**attempt * 3)
                continue
            print(f"[warn] HTTP {resp.status_code} {url}", file=sys.stderr, flush=True)
            return None
        self._bump("errors")
        return None


# ---------------------------------------------------------------------------
# 交易日历与披露时点对齐
# ---------------------------------------------------------------------------
class TradingCalendar:
    """用面板（panel.npz）真实交易日 + 工作日兜底，把事件对齐到可观测的收盘日。"""

    def __init__(self, start: DateType, end: DateType, panel_npz: Optional[Path] = None) -> None:
        self.panel_dates: Optional[Set[str]] = None
        self.panel_first = ""
        self.panel_last = ""
        if panel_npz is not None and Path(panel_npz).exists():
            try:
                import numpy as np

                with np.load(panel_npz, allow_pickle=False) as z:
                    raw = [str(d)[:10] for d in z["dates"]]
                if raw:
                    self.panel_dates = set(raw)
                    self.panel_first, self.panel_last = raw[0], raw[-1]
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] 面板交易日历不可用（{exc}），回退到工作日", file=sys.stderr, flush=True)

        self.weekdays: List[str] = [
            d.strftime("%Y-%m-%d")
            for d in _date_range(start - timedelta(days=10), end + timedelta(days=10))
        ]

    def snap(self, candidate: str) -> str:
        """把日期向前吸附到下一个交易日（面板覆盖区间内用真实交易日，否则用工作日）。"""
        if self.panel_dates and self.panel_first <= candidate <= self.panel_last:
            probe = datetime.strptime(candidate, "%Y-%m-%d").date()
            for _ in range(15):
                key = probe.strftime("%Y-%m-%d")
                if key in self.panel_dates:
                    return key
                probe += timedelta(days=1)
        for key in self.weekdays:
            if key >= candidate:
                return key
        return candidate

    def effective_date(self, published_utc: datetime, market_close_hour_et: int = 16) -> str:
        """16:00 美东收盘规则：收盘前披露算当日、收盘后披露顺延，避免前视偏差。"""
        if published_utc.tzinfo is None:
            published_utc = published_utc.replace(tzinfo=timezone.utc)
        dt_et = published_utc.astimezone(NY_TZ)
        candidate = dt_et.date()
        if dt_et.hour >= market_close_hour_et:
            candidate += timedelta(days=1)
        return self.snap(candidate.strftime("%Y-%m-%d"))


def _date_range(start: DateType, end: DateType) -> Iterable[DateType]:
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            yield cur
        cur += timedelta(days=1)


def parse_acceptance_time(value: str, filing_date: str) -> datetime:
    """解析 SEC 的 `acceptanceDateTime`。

    官方字段形如 `2026-11-09T21:30:40.000Z`，但**时钟时间是美东时间**（SEC 长期遗留问题），
    因此不能按 UTC 解析。缺失时退化为「申报日 16:30 美东」，即保守顺延到下一交易日。
    """
    text = str(value or "").strip()
    if text:
        cleaned = text.replace("Z", "").strip()
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
            try:
                naive = datetime.strptime(cleaned, fmt)
                return naive.replace(tzinfo=NY_TZ).astimezone(timezone.utc)
            except ValueError:
                continue
    try:
        naive = datetime.strptime(str(filing_date)[:10], "%Y-%m-%d").replace(hour=16, minute=30)
    except ValueError:
        return datetime.now(timezone.utc)
    return naive.replace(tzinfo=NY_TZ).astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# 成分股与 CIK 映射
# ---------------------------------------------------------------------------
def load_constituent_windows(csv_path: Path, universe_start: str, universe_end: str) -> Dict[str, Tuple[str, str]]:
    """读标普 500 历史成分股表，返回 ticker → (首次在册日, 最后在册日)。

    ⚠️ 该 CSV 是「快照表」，最后一行只到最新一次更新日（实测 2026-04-17）。
    如果直接用它当窗口上界，**所有公司在快照日之后的申报都会被误判为"已出指数"而丢弃**
    （实测丢了 2026-04-18 ~ 2026-12 整整 8 个月）。因此：最后在册日等于文件最后快照日的
    代码，视为「至今仍在册」，窗口终点放宽到 `universe_end`；更早就消失的代码保持原窗口。
    """
    windows: Dict[str, Tuple[str, str]] = {}
    if not csv_path.exists():
        raise FileNotFoundError(f"成分股文件不存在：{csv_path}")
    file_last_date = ""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            day = str(row.get("date", "") or "").strip()[:10]
            if day:
                file_last_date = max(file_last_date, day)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            day = str(row.get("date", "") or "").strip()[:10]
            if not day or day < universe_start or day > universe_end:
                continue
            for raw in str(row.get("tickers", "") or "").split(","):
                ticker = display_ticker(raw.strip())
                if not ticker:
                    continue
                first, last = windows.get(ticker, (day, day))
                windows[ticker] = (min(first, day), max(last, day))

    extended = 0
    for ticker, (first, last) in list(windows.items()):
        if file_last_date and last >= file_last_date and universe_end > last:
            windows[ticker] = (first, universe_end)
            extended += 1
    if extended:
        print(
            f"[universe] 成分股表快照止于 {file_last_date}，{extended} 个仍在册的代码窗口延长到 {universe_end}",
            flush=True,
        )
    return windows


def load_ticker_cik_map(out_dir: Path, client: SecClient, refresh: bool = False) -> Dict[str, int]:
    """加载（必要时下载并缓存）官方 ticker→CIK 映射。"""
    cache_json = out_dir / "company_tickers_cache.json"
    payload: Optional[Dict[str, Any]] = None
    if cache_json.exists() and not refresh:
        try:
            payload = json.loads(cache_json.read_text(encoding="utf-8"))
        except ValueError:
            payload = None
    if payload is None:
        print(f"[cik] 下载官方映射 {COMPANY_TICKERS_URL}", flush=True)
        payload = client.get(COMPANY_TICKERS_URL)
        if not payload:
            raise SystemExit("无法获取 SEC company_tickers.json（检查网络或 User-Agent）")
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_json.write_text(json.dumps(payload), encoding="utf-8")

    mapping: Dict[str, int] = {}
    for entry in payload.values() if isinstance(payload, dict) else []:
        if not isinstance(entry, dict):
            continue
        key = norm_ticker_key(entry.get("ticker", ""))
        if key:
            mapping[key] = int(entry.get("cik_str", 0))
    print(f"[cik] 官方映射载入 {len(mapping)} 个代码", flush=True)
    return mapping


def load_panel_tickers(panel_npz: Optional[Path]) -> List[str]:
    """读 StockFormer 面板的股票池（top500 里含大量非标普 500 的外国 ADR 与新股）。"""
    if panel_npz is None or not Path(panel_npz).exists():
        return []
    try:
        import numpy as np

        with np.load(panel_npz, allow_pickle=False) as z:
            return sorted({display_ticker(t) for t in z["tickers"]})
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 面板股票池读取失败（{exc}）", file=sys.stderr, flush=True)
        return []


def load_override_map(path: Path) -> Dict[str, int]:
    """读人工维护的 ticker→CIK 覆盖表（列：ticker,cik）。"""
    if not path.exists():
        return {}
    out: Dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            tk = norm_ticker_key(row.get("ticker", ""))
            cik = str(row.get("cik", "") or "").strip()
            if tk and cik.isdigit():
                out[tk] = int(cik)
    return out


def resolve_cik_via_edgar(ticker: str, client: SecClient) -> Optional[int]:
    """退市代码兜底：用 EDGAR 公司检索的 Atom 输出取 CIK（未收录则返回 None）。"""
    payload = client.get(BROWSE_ATOM_URL.format(ticker=ticker), as_json=False)
    if not payload or "<cik>" not in payload:
        return None
    match = re.search(r"<company-info>.*?<cik>\s*(\d+)\s*</cik>", payload, re.DOTALL)
    return int(match.group(1)) if match else None


def build_ticker_cik_map(
    tickers: Sequence[str],
    official: Dict[str, int],
    overrides: Dict[str, int],
    client: SecClient,
    resolve_unmapped: bool = True,
    cached: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, int], List[str]]:
    """为成分股代码组装 ticker→CIK，返回 (映射表, 未解析代码列表)。

    优先级：人工覆盖表 > 官方映射 > 上次运行缓存（曾成功兜底解析过的退市代码）> EDGAR 检索。
    """
    cached = cached or {}
    resolved: Dict[str, int] = {}
    unresolved: List[str] = []
    todo: List[str] = []

    for ticker in tickers:
        key = norm_ticker_key(ticker)
        if key in overrides:
            resolved[ticker] = overrides[key]
        elif key in official:
            resolved[ticker] = official[key]
        elif key in cached:
            resolved[ticker] = cached[key]
        else:
            todo.append(ticker)

    if todo and resolve_unmapped:
        print(f"[cik] 官方表未收录 {len(todo)} 个（多为退市代码），改用 EDGAR 公司检索兜底", flush=True)
        for idx, ticker in enumerate(todo, 1):
            cik = resolve_cik_via_edgar(ticker, client)
            if cik:
                resolved[ticker] = cik
            else:
                unresolved.append(ticker)
            if idx % 50 == 0:
                print(f"[cik] 兜底解析 {idx}/{len(todo)}，已成功 {len(resolved)}", flush=True)
    else:
        unresolved.extend(todo)

    return resolved, unresolved


def save_ticker_cik_map(out_dir: Path, resolved: Dict[str, int], official: Dict[str, int], overrides: Dict[str, int]) -> Path:
    """保存 ticker→CIK 映射，**与上次结果取并集**。

    只合并不覆盖：否则一次 `--tickers AAPL` 的冒烟测试就会把 700 多家的映射表
    刷成 1 行，下次全量运行又要重做 334 次退市代码兜底解析（约 10 分钟）。
    """
    path = out_dir / "ticker_cik_map.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, int] = {}
    for ticker, cik in load_previous_map(out_dir).items():
        merged[ticker] = cik
    for ticker, cik in resolved.items():
        merged[display_ticker(ticker)] = int(cik)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ticker", "cik", "resolved_from"])
        for ticker in sorted(merged):
            key = norm_ticker_key(ticker)
            source = "override" if key in overrides else ("official" if key in official else "edgar_lookup")
            writer.writerow([ticker, merged[ticker], source])
    return path


def load_map_from_filings_csv(out_dir: Path) -> Dict[str, int]:
    """从已导出的 `edgar_8k_filings.csv` 里回收 ticker→CIK，作为映射缓存的自愈来源。"""
    path = out_dir / "edgar_8k_filings.csv"
    if not path.exists():
        return {}
    recovered: Dict[str, int] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                key = norm_ticker_key(row.get("ticker", ""))
                cik = str(row.get("cik", "") or "").strip()
                if key and cik.isdigit():
                    recovered[key] = int(cik)
    except (OSError, csv.Error):
        return {}
    return recovered


def audit_coverage(
    out_dir: Path,
    resolved: Dict[str, int],
    rows: List[Dict[str, Any]],
    panel_npz: Optional[Path],
) -> Dict[str, Any]:
    """输出每家公司的抓取条数，标出「0 条」与「明显偏少」的代码，便于人工补映射。"""
    per_ticker: Dict[str, int] = {}
    last_date: Dict[str, str] = {}
    for row in rows:
        per_ticker[row["ticker"]] = per_ticker.get(row["ticker"], 0) + 1
        last_date[row["ticker"]] = max(last_date.get(row["ticker"], ""), row["effective_date"])

    audit_path = out_dir / "coverage_audit.csv"
    empty: List[str] = []
    thin: List[str] = []
    with audit_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ticker", "cik", "filings", "last_effective_date", "flag", "hint"])
        for ticker in sorted(resolved):
            count = per_ticker.get(ticker, 0)
            flag = "ok"
            hint = ""
            if count == 0:
                flag = "no_filing"
                hint = "该 CIK 无 8-K/6-K；可能是 6-K 发行人（加 --include-6k）或代码已映射到新的控股实体"
                empty.append(ticker)
            elif count < 20:
                flag = "thin"
                hint = "20 年不足 20 条，可能映射到新设控股实体，建议人工核对后写入 ticker_cik_override.csv"
                thin.append(ticker)
            writer.writerow([ticker, resolved[ticker], count, last_date.get(ticker, ""), flag, hint])

    panel_hit = panel_total = 0
    if panel_npz is not None and Path(panel_npz).exists():
        try:
            import numpy as np

            with np.load(panel_npz, allow_pickle=False) as z:
                panel = {display_ticker(t) for t in z["tickers"]}
            panel_total = len(panel)
            panel_hit = len(panel & set(per_ticker))
        except Exception:  # noqa: BLE001
            pass

    return {
        "audit_csv": str(audit_path),
        "tickers_with_filings": len(per_ticker),
        "tickers_without_filings": len(empty),
        "thin_tickers": len(thin),
        "panel_covered": panel_hit,
        "panel_total": panel_total,
        "empty_sample": empty[:20],
        "thin_sample": thin[:20],
    }


def load_previous_map(out_dir: Path) -> Dict[str, int]:
    """复用上次运行保存的 ticker→CIK 结果，避免每次重跑都重新做退市代码兜底解析。"""
    path = out_dir / "ticker_cik_map.csv"
    if not path.exists():
        return {}
    cached: Dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            key = norm_ticker_key(row.get("ticker", ""))
            cik = str(row.get("cik", "") or "").strip()
            if key and cik.isdigit():
                cached[key] = int(cik)
    return cached


# ---------------------------------------------------------------------------
# submissions 索引解析
# ---------------------------------------------------------------------------
def _columnar_to_records(block: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """把 SEC 的「列式 JSON」转成逐条记录。"""
    forms = block.get("form") or []
    count = len(forms)
    if count == 0:
        return []
    keys = [k for k, v in block.items() if isinstance(v, list) and len(v) == count]
    return [dict(zip(keys, [block[k][i] for k in keys])) for i in range(count)]


def fetch_all_filings(cik: int, client: SecClient) -> List[Dict[str, Any]]:
    """拉一家公司的全部申报索引：`filings.recent` + 逐个 `filings.files` 历史归档。"""
    index = client.get(SUBMISSIONS_URL.format(cik=cik))
    if not index:
        return []
    filings_block = index.get("filings") or {}
    records = _columnar_to_records(filings_block.get("recent") or {})
    entity = {
        "cik": cik,
        "entity_name": index.get("name", ""),
        "sic_description": index.get("sicDescription", ""),
    }

    for extra in filings_block.get("files") or []:
        name = str(extra.get("name", "") or "")
        if not name:
            continue
        payload = client.get(SUBMISSIONS_FILE_URL.format(name=name))
        if not payload:
            continue
        if isinstance(payload, dict) and "filings" in payload:
            nested = payload["filings"]
            if isinstance(nested, list):
                records.extend(nested)
            elif isinstance(nested, dict):
                records.extend(_columnar_to_records(nested.get("recent") or nested))
        elif isinstance(payload, dict):
            records.extend(_columnar_to_records(payload))
        elif isinstance(payload, list):
            records.extend(payload)

    for rec in records:
        rec.update(entity)
    return records


# ---------------------------------------------------------------------------
# 事件打分（规则，零 LLM 成本）
# ---------------------------------------------------------------------------
def select_dominant_item(codes: Sequence[str]) -> Optional[ItemSpec]:
    """在一条 8-K 的多个 item 里选出「信息量最大」的那个作为主事件。"""
    specs = [ITEM_CATALOG[c] for c in codes if c in ITEM_CATALOG]
    if not specs:
        return None
    return max(specs, key=lambda s: (abs(s.score), s.confidence))


def rule_score(codes: Sequence[str]) -> Dict[str, Any]:
    """由 item 编号生成情绪分、事件标签与中文理由（不调用任何模型）。"""
    dominant = select_dominant_item(codes)
    if dominant is None:
        return {
            "sentiment_score": 0.0,
            "confidence": 0.3,
            "severe_negative": False,
            "severe_positive": False,
            "event_tag": "unknown_8k",
            "reason_zh": f"8-K item {','.join(codes)} 未收录，按中性处理",
        }

    severe_neg = any(ITEM_CATALOG[c].severe_negative for c in codes if c in ITEM_CATALOG)
    severe_pos = any(ITEM_CATALOG[c].severe_positive for c in codes if c in ITEM_CATALOG)
    others = [ITEM_CATALOG[c].name_zh for c in codes if c in ITEM_CATALOG and c != dominant.code]
    reason = f"SEC 8-K 主事件：{dominant.name_zh}（item {dominant.code}）"
    if others:
        reason += "；同时涉及：" + "、".join(others[:4])

    return {
        "sentiment_score": float(dominant.score),
        "confidence": float(dominant.confidence),
        "severe_negative": bool(severe_neg),
        "severe_positive": bool(severe_pos),
        "event_tag": dominant.event_tag,
        "reason_zh": reason[:240],
    }


# ---------------------------------------------------------------------------
# 正文抓取（可选）
# ---------------------------------------------------------------------------
def _clean_html_text(html_text: str, max_chars: int) -> str:
    """从 8-K 附件 HTML 里抽纯文本（优先 EX-99 新闻稿）。"""
    try:
        from bs4 import BeautifulSoup
    except ImportError:  # pragma: no cover - bs4 一般都在
        text = re.sub(r"<[^>]+>", " ", html_text)
        return re.sub(r"\s+", " ", text).strip()[:max_chars]

    soup = BeautifulSoup(html_text, "lxml")
    for tag in soup(["script", "style", "ix:header", "ix:hidden"]):
        tag.decompose()
    text = soup.get_text(" ")
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def fetch_filing_text(
    cik: int,
    accession: str,
    primary_document: str,
    client: SecClient,
    max_chars: int,
    prefer_primary: bool = False,
) -> str:
    """抓一条 8-K/6-K 的新闻稿正文摘要（优先 EX-99 附件，而非封面页）；失败返回空串。

    ``prefer_primary=True`` 用于 6-K：6-K 的 primaryDocument 往往就是新闻稿本体，
    直接取它能省掉一次 index.json 请求（6-K 一条能省一半请求量）。
    """
    accession_clean = accession.replace("-", "")
    if prefer_primary and primary_document:
        url = ARCHIVE_FILE_URL.format(cik=cik, accession=accession_clean, filename=primary_document)
        raw = client.get(url, as_json=False)
        if raw and len(raw) >= 500:
            text = _clean_html_text(raw, max_chars)
            if len(text) > 200:
                return text

    listing = client.get(ARCHIVE_DIR_URL.format(cik=cik, accession=accession_clean))
    candidates: List[Tuple[str, int]] = []
    if isinstance(listing, dict):
        for item in ((listing.get("directory") or {}).get("item") or []):
            name = str(item.get("name", "") or "")
            if not re.search(r"(?i)\.(htm|html)$", name):
                continue
            # 排除目录页与世界地图式 XBRL 报表（R1.htm 等），它们没有正文信息量
            if re.search(r"(?i)-index|index-headers|^R\d+\.htm$", name):
                continue
            try:
                size = int(item.get("size") or 0)
            except (TypeError, ValueError):
                size = 0
            candidates.append((name, size))

    def _priority(entry: Tuple[str, int]) -> Tuple[int, int]:
        name, size = entry
        # 附件命名五花八门：ex99 / exhibit991 / ex-99.1 / ex-9 / a8-kex991...
        if re.search(r"(?i)ex(?:hibit)?[\s_-]*9", name):
            return (0, -size)
        if primary_document and name.lower() == primary_document.lower():
            return (1, -size)
        return (2, -size)

    for name, _size in sorted(candidates, key=_priority)[:3]:
        url = ARCHIVE_FILE_URL.format(cik=cik, accession=accession_clean, filename=name)
        raw = client.get(url, as_json=False)
        if not raw or len(raw) < 500:
            continue
        text = _clean_html_text(raw, max_chars)
        if len(text) > 200:
            return text
    return ""


# ---------------------------------------------------------------------------
# 行构建
# ---------------------------------------------------------------------------
def make_article_id(ticker: str, accession: str, form: str = "8-K") -> str:
    """以 accession number（申报流水号）为唯一键，避免同周多条申报被去重合并。"""
    raw = f"{display_ticker(ticker)}|{form}|{accession}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def build_rows_for_company(
    ticker: str,
    cik: int,
    filings: List[Dict[str, Any]],
    calendar: TradingCalendar,
    start: str,
    end: str,
    membership_window: Optional[Tuple[str, str]],
    include_amendments: bool,
    keep_exhibit_only: bool,
    client: Optional[SecClient],
    text_items: Set[str],
    max_text_per_company: int,
    text_chars: int,
    include_6k: bool = False,
) -> List[Dict[str, Any]]:
    """把一家公司的申报索引转成可入库的 `articles` 行。

    ``include_6k`` 打开后会额外收录 6-K（外国私人发行人报告）。标普 500 里有大量
    外国 ADR（ASML / AZN / BP / BUD / DEO / BTI…），它们**只报 6-K 不报 8-K**，
    不开这个开关这些公司 20 年里一条事件都拿不到。6-K 没有 item 编号体系，
    因此统一按中性事件 ``foreign_6k`` 入档（要方向同样得靠 ``--fetch-text``）。
    """
    rows: List[Dict[str, Any]] = []
    text_budget = max_text_per_company
    allowed_forms = {"8-K"} | ({"8-K/A"} if include_amendments else set())
    if include_6k:
        allowed_forms |= {"6-K"} | ({"6-K/A"} if include_amendments else set())

    for rec in filings:
        form = str(rec.get("form", "") or "").strip()
        if form not in allowed_forms:
            continue
        filing_date = str(rec.get("filingDate", "") or "")[:10]
        if not filing_date or filing_date < start or filing_date > end:
            continue
        if membership_window and not (membership_window[0] <= filing_date <= membership_window[1]):
            continue

        is_6k = form.startswith("6-K")
        items_raw = str(rec.get("items", "") or "").strip()
        codes = [c.strip() for c in items_raw.split(",") if c.strip()]
        if not codes:
            if is_6k:
                codes = ["6K"]
            elif not keep_exhibit_only:
                # 8-K 无 item 编号的多为 2004 年前老申报，信息量极低
                continue
        if not is_6k and not keep_exhibit_only and set(codes) <= EXHIBIT_ONLY_CODES:
            continue

        accession = str(rec.get("accessionNumber", "") or "")
        if not accession:
            continue
        primary_document = str(rec.get("primaryDocument", "") or "")

        published = parse_acceptance_time(rec.get("acceptanceDateTime", ""), filing_date)
        effective = calendar.effective_date(published)

        specs = [ITEM_CATALOG[c] for c in codes if c in ITEM_CATALOG]
        codes_display = ",".join(codes) if codes else "none"
        title = f"{form} {codes_display} {specs[0].name_en if specs else 'Current Report'}"
        summary_parts = [
            f"{s.code} {s.name_zh} ({s.name_en})" for s in specs
        ]
        desc = str(rec.get("primaryDocDescription", "") or "").strip()
        if desc:
            summary_parts.append(f"文件描述：{desc}")
        summary_parts.append(f"accession={accession}")

        if client is not None and text_budget > 0 and (set(codes) & text_items):
            body = fetch_filing_text(cik, accession, primary_document, client, text_chars, prefer_primary=is_6k)
            if body:
                summary_parts.append(f"正文摘要：{body}")
                text_budget -= 1

        accession_clean = accession.replace("-", "")
        url = ARCHIVE_FILE_URL.format(cik=cik, accession=accession_clean, filename=primary_document) if primary_document else ""

        row = {
            "article_id": make_article_id(ticker, accession, form),
            "ticker": display_ticker(ticker),
            "published_utc": published.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "effective_date": effective,
            "source": SOURCE_NAME,
            "publisher": "SEC EDGAR",
            "title": title[:300],
            "summary": " | ".join(summary_parts)[:2000],
            "url": url,
            # 以下字段只用于导出 CSV，入库时由 rule_score 单独填充
            "cik": cik,
            "accession": accession,
            "form": form,
            "filing_date": filing_date,
            "items": codes_display,
        }
        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# 落库 / 导出
# ---------------------------------------------------------------------------
def write_to_sqlite(db_path: Path, rows: List[Dict[str, Any]], rule_scored: bool) -> Tuple[int, int, int]:
    """写入新闻情绪缓存表；返回 (新增条数, 打分条数, 正文补全条数)。"""
    if not rows:
        return 0, 0, 0
    from src.stock_former.llm_sentiment import NewsSentimentCache

    cache = NewsSentimentCache(db_path)
    inserted = cache.upsert_raw_articles(rows)
    # 之前可能已入库但缺正文，这里用更长的 summary 覆盖（幂等补抓）
    enriched = cache.refresh_raw_content(rows)
    scored = 0
    if rule_scored:
        payload = []
        for row in rows:
            codes = [c for c in str(row["items"]).split(",") if c and c != "none"]
            score = rule_score(codes)
            score["article_id"] = row["article_id"]
            payload.append(score)
        scored = cache.update_scores(payload, model_name=RULE_MODEL_NAME)
    return inserted, scored, enriched


def export_csv(path: Path, rows: List[Dict[str, Any]], rule_scored: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "ticker", "effective_date", "published_utc", "filing_date", "form", "items",
        "event_tag", "sentiment_score", "confidence", "severe_negative", "cik", "accession", "url", "title",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            if rule_scored:
                codes = [c for c in str(row["items"]).split(",") if c and c != "none"]
                out.update(rule_score(codes))
            writer.writerow(out)


def run_text_backfill(args: argparse.Namespace, out_dir: Path, client: SecClient) -> None:
    """只对已入库的记录补抓公告正文，**不重新遍历申报索引**。

    为什么单独一个模式：全量重跑一次要 42 分钟、2300 次请求，而补正文只需要
    针对 CSV 里已有的 (cik, accession, url) 逐条取 Exhibit，且天然可断点续跑
    （已在库里有正文的行直接跳过）。
    """
    import concurrent.futures

    from src.stock_former.llm_sentiment import NewsSentimentCache

    csv_path = out_dir / "edgar_8k_filings.csv"
    if not csv_path.exists():
        raise SystemExit(f"找不到 {csv_path}，请先跑一次下载")

    text_start = args.text_start or args.start
    text_end = args.text_end or args.end
    tgt_items = {x.strip() for x in args.text_items.split(",") if x.strip()}

    cache = NewsSentimentCache(Path(args.db))
    import sqlite3

    conn = sqlite3.connect(str(args.db))
    have_text = {
        row[0]
        for row in conn.execute(
            "SELECT article_id FROM articles WHERE source=? AND summary LIKE '%正文摘要%'", (SOURCE_NAME,)
        )
    }
    conn.close()
    old_summary: Dict[str, str] = {}
    targets: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            eff = str(row.get("effective_date", ""))[:10]
            if eff < text_start or eff > text_end:
                continue
            form = str(row.get("form", "") or "").strip()
            codes = {c for c in str(row.get("items", "")).split(",") if c and c != "none"}
            is_6k = form.startswith("6-K")
            if not is_6k and not (codes & tgt_items):
                continue
            aid = make_article_id(row["ticker"], row["accession"], form)
            if aid in have_text:
                continue
            targets.append(
                {
                    "article_id": aid,
                    "ticker": row["ticker"],
                    "cik": int(row["cik"]),
                    "accession": row["accession"],
                    "form": form,
                    "is_6k": is_6k,
                    "primary_document": str(row.get("url", "")).rsplit("/", 1)[-1],
                    "title": row.get("title", ""),
                    "url": row.get("url", ""),
                }
            )

    print(
        f"[text] 区间 {text_start} ~ {text_end} | 已有正文 {len(have_text)} 条 | 待补抓 {len(targets)} 条"
        f"（其中 6-K {sum(1 for t in targets if t['is_6k'])} 条）",
        flush=True,
    )
    if args.text_max:
        targets = targets[: args.text_max]
        print(f"[text] --text-max 截断到 {len(targets)} 条", flush=True)
    if not targets:
        print("[text] 没有需要补抓的记录", flush=True)
        return

    # 取已有 summary 前缀（用于拼接，保证幂等不丢原有 item 说明）
    conn_prefix = sqlite3.connect(str(args.db))
    for i in range(0, len(targets), 500):
        chunk = [t["article_id"] for t in targets[i : i + 500]]
        marks = ",".join("?" for _ in chunk)
        for aid, summary in conn_prefix.execute(
            f"SELECT article_id, summary FROM articles WHERE article_id IN ({marks})", chunk
        ):
            old_summary[aid] = summary or ""
    conn_prefix.close()

    local = threading.local()

    def _worker_client() -> SecClient:
        c = getattr(local, "client", None)
        if c is None:
            c = SecClient(args.user_agent, args.requests_per_second, limiter=client.limiter, stats=client.stats)
            local.client = c
        return c

    def _work(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        c = _worker_client()
        body = fetch_filing_text(
            item["cik"],
            item["accession"],
            item["primary_document"],
            c,
            args.text_chars,
            prefer_primary=item["is_6k"],
        )
        if not body:
            return None
        prefix = old_summary.get(item["article_id"], "")
        return {
            "article_id": item["article_id"],
            "title": item["title"],
            "url": item["url"],
            "summary": (prefix + " | 正文摘要：" + body) if prefix else ("正文摘要：" + body),
        }

    started = time.time()
    done = hits = 0
    pending: List[Dict[str, Any]] = []
    hit_ids: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.text_workers)) as pool:
        futs = {pool.submit(_work, t): t for t in targets}
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[text] warning {futs[fut]['ticker']}: {exc}", flush=True)
                res = None
            if res:
                pending.append(res)
                hit_ids.append(res["article_id"])
                hits += 1
            if len(pending) >= 200:
                cache.refresh_raw_content(pending)
                pending = []
            if done % 100 == 0 or done == len(targets):
                rate = done / max(time.time() - started, 1e-6)
                eta = (len(targets) - done) / max(rate, 1e-6)
                print(
                    f"[text] {done}/{len(targets)} | 命中 {hits} | {rate * 60:.1f} 条/分 | "
                    f"剩余约 {eta / 60:.0f} 分钟 | 请求 {client.stats['requests']}",
                    flush=True,
                )
    if pending:
        cache.refresh_raw_content(pending)

    scored_reset = 0
    if args.mark_unscored and hit_ids:
        # 只把「规则分为 0（中性占位）」的行清空分数，交给 qwen3.8 按正文重新打分；
        # 破产/重述/减值这类硬事件的规则分保留（规则比 LLM 更稳）
        conn = sqlite3.connect(str(args.db))
        cur = conn.executemany(
            """
            UPDATE articles
               SET sentiment_score = NULL, confidence = NULL, severe_negative = 0, severe_positive = 0,
                   event_tag = NULL, reason_zh = NULL, model = NULL, scored_at = NULL
             WHERE article_id = ? AND COALESCE(sentiment_score, 0.0) = 0.0
            """,
            [(aid,) for aid in hit_ids],
        )
        conn.commit()
        scored_reset = max(cur.rowcount, 0)
        conn.close()
        print(f"[text] 已把 {scored_reset} 条中性记录的分数清空，等待 qwen3.8 按正文打分", flush=True)

    elapsed = time.time() - started
    print(
        f"[text] 完成：处理 {done} 条，抓到正文 {hits} 条（命中率 {hits / max(done, 1):.0%}），"
        f"请求 {client.stats['requests']} 次，用时 {elapsed / 60:.1f} 分钟",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="下载 SEC EDGAR 8-K 重大事件公告并写入新闻情绪缓存（官方免费、20 年+、零 LLM 成本）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--constituents", default=DEFAULT_CONSTITUENTS, help="标普 500 历史成分股 CSV")
    ap.add_argument("--tickers", help="指定代码（逗号分隔），覆盖成分股表")
    ap.add_argument("--limit-tickers", type=int, help="只处理前 N 个代码（冒烟测试用）")
    ap.add_argument("--start", default="2004-01-01", help="起始日期（8-K item 编号 2004 年起完整）")
    ap.add_argument("--end", default=DateType.today().strftime("%Y-%m-%d"), help="结束日期")
    ap.add_argument("--universe-start", help="成分股筛选起始日（默认等于 --start）")
    ap.add_argument("--universe-end", help="成分股筛选结束日（默认等于 --end）")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="输出目录")
    ap.add_argument("--db", default=DEFAULT_DB, help="新闻情绪缓存 sqlite 路径")
    ap.add_argument("--panel", default="data/stock_former/panel.npz", help="面板 npz，用于取真实交易日")
    ap.add_argument("--include-amendments", action="store_true", help="同时收录 8-K/A 修正申报")
    ap.add_argument(
        "--include-6k",
        action="store_true",
        help="同时收录 6-K（外国私人发行人报告，ASML/AZN/BP/BUD 等 ADR 只报 6-K）",
    )
    ap.add_argument(
        "--only-missing",
        action="store_true",
        help="只处理已有 CSV 里没有任何记录的代码（增量补抓 6-K 或补映射时用）",
    )
    ap.add_argument("--keep-exhibit-only", action="store_true", help="保留仅含 9.01 附件的低信息量申报")
    ap.add_argument(
        "--universe",
        choices=["sp500", "panel", "both"],
        default="both",
        help="股票池：sp500=标普 500 历史成分股；panel=StockFormer 面板；both=两者并集",
    )
    ap.add_argument(
        "--membership-window",
        dest="membership_window",
        action="store_true",
        help="只保留该代码在标普 500 在册区间内的申报（默认关闭，见下方说明）",
    )
    ap.add_argument(
        "--no-membership-window",
        dest="membership_window",
        action="store_false",
        help="显式关闭在册区间过滤（默认行为）",
    )
    ap.set_defaults(membership_window=False)
    ap.add_argument("--no-rule-score", action="store_true", help="规则分留空，交给 qwen3.8 打分")
    ap.add_argument("--fetch-text", action="store_true", help="抓取公告正文摘要（随索引一起抓，请求量大幅增加）")
    ap.add_argument(
        "--text-only",
        action="store_true",
        help="只对已入库记录补抓正文（不重新遍历申报索引，可断点续跑）",
    )
    ap.add_argument("--text-start", help="补抓正文的 effective_date 起始（默认等于 --start）")
    ap.add_argument("--text-end", help="补抓正文的 effective_date 结束（默认等于 --end）")
    ap.add_argument("--text-max", type=int, help="本次最多补抓多少条（分批跑用）")
    ap.add_argument("--text-workers", type=int, default=4, help="补抓正文的并发线程数（全局限速）")
    ap.add_argument(
        "--mark-unscored",
        action="store_true",
        help="补抓正文后，把规则分为 0 的中性记录清空分数（交给 qwen3.8 按正文打分）",
    )
    ap.add_argument("--text-items", default="2.02,1.01,2.01,5.02,8.01,4.02,2.06", help="需要抓正文的 item 列表")
    ap.add_argument("--max-text-per-company", type=int, default=60, help="单家公司抓正文的申报上限")
    ap.add_argument("--text-chars", type=int, default=1200, help="正文摘要字符上限")
    ap.add_argument("--override-map", default=DEFAULT_OUT_DIR + "/ticker_cik_override.csv", help="人工 ticker→CIK 覆盖表")
    ap.add_argument("--no-resolve-unmapped", action="store_true", help="不用 EDGAR 检索兜底解析退市代码")
    ap.add_argument("--refresh-cik-map", action="store_true", help="强制重新下载官方 ticker→CIK 映射")
    ap.add_argument("--map-only", action="store_true", help="只构建并保存 ticker→CIK 映射，不下载申报")
    ap.add_argument("--requests-per-second", type=float, default=5.0, help="SEC 请求限速（官方上限 10）")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写库、不写 CSV")
    ap.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="SEC 要求的 User-Agent（请填真实邮箱）")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    universe_start = args.universe_start or args.start
    universe_end = args.universe_end or args.end

    print(f"[config] 区间 {args.start} ~ {args.end} | 成分股筛选 {universe_start} ~ {universe_end}", flush=True)
    print(f"[config] 限速 {args.requests_per_second} 请求/秒 | UA={args.user_agent}", flush=True)

    client = SecClient(args.user_agent, args.requests_per_second)

    if args.text_only:
        run_text_backfill(args, out_dir, client)
        return

    # 1) 目标代码池
    if args.tickers:
        tickers = [display_ticker(t) for t in args.tickers.split(",") if t.strip()]
        windows: Dict[str, Tuple[str, str]] = {}
    else:
        windows = load_constituent_windows(Path(args.constituents), universe_start, universe_end)
        panel_tickers = load_panel_tickers(Path(args.panel)) if args.universe in ("panel", "both") else []
        if args.universe == "sp500":
            tickers = sorted(windows)
        elif args.universe == "panel":
            tickers = sorted(panel_tickers)
        else:
            tickers = sorted(set(windows) | set(panel_tickers))
        print(
            f"[universe] 股票池 mode={args.universe}：标普 500 历史 {len(windows)} + 面板 {len(panel_tickers)} "
            f"→ 并集 {len(tickers)}",
            flush=True,
        )
    if args.limit_tickers:
        tickers = tickers[: args.limit_tickers]
    if args.only_missing:
        have_rows: Set[str] = set()
        csv_path_existing = out_dir / "edgar_8k_filings.csv"
        if csv_path_existing.exists():
            with csv_path_existing.open("r", encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    tk = row.get("ticker", "")
                    if tk:
                        have_rows.add(display_ticker(tk))
        before = len(tickers)
        tickers = [t for t in tickers if display_ticker(t) not in have_rows]
        print(f"[universe] --only-missing：{before} → {len(tickers)} 个（跳过已有记录的代码）", flush=True)
    print(f"[universe] 目标代码 {len(tickers)} 个", flush=True)

    # 2) ticker → CIK
    official = load_ticker_cik_map(out_dir, client, refresh=args.refresh_cik_map)
    overrides = load_override_map(Path(args.override_map))
    if overrides:
        print(f"[cik] 人工覆盖表载入 {len(overrides)} 条", flush=True)

    cached_map = load_map_from_filings_csv(out_dir)
    cached_map.update(load_previous_map(out_dir))
    resolved, unresolved = build_ticker_cik_map(
        tickers,
        official,
        overrides,
        client,
        resolve_unmapped=not args.no_resolve_unmapped,
        cached=cached_map,
    )
    map_path = save_ticker_cik_map(out_dir, resolved, official, overrides)
    print(
        f"[cik] 解析成功 {len(resolved)} / {len(tickers)}（未解析 {len(unresolved)}，映射表已存 {map_path}）",
        flush=True,
    )
    if unresolved:
        sample = ", ".join(unresolved[:15])
        print(f"[cik] 未解析样本：{sample}（可写入 {args.override_map} 人工补全）", flush=True)
    if args.map_only:
        print(f"[done] --map-only 模式结束，用时 {time.time() - started:.1f}s", flush=True)
        return

    # 3) 逐家公司抓 8-K 索引
    calendar = TradingCalendar(
        datetime.strptime(args.start, "%Y-%m-%d").date(),
        datetime.strptime(args.end, "%Y-%m-%d").date(),
        Path(args.panel) if args.panel else None,
    )
    text_items = {x.strip() for x in args.text_items.split(",") if x.strip()}
    all_rows: List[Dict[str, Any]] = []
    stats = {"companies": 0, "companies_with_8k": 0, "filings": 0, "files_with_text": 0}

    for idx, (ticker, cik) in enumerate(sorted(resolved.items()), 1):
        filings = fetch_all_filings(cik, client)
        stats["companies"] += 1
        if not filings:
            if idx % 25 == 0 or idx == len(resolved):
                print(f"[fetch] {idx}/{len(resolved)} 家，累计 8-K {stats['filings']} 条", flush=True)
            continue

        rows = build_rows_for_company(
            ticker=ticker,
            cik=cik,
            filings=filings,
            calendar=calendar,
            start=args.start,
            end=args.end,
            membership_window=windows.get(ticker) if args.membership_window else None,
            include_amendments=args.include_amendments,
            keep_exhibit_only=args.keep_exhibit_only,
            client=client if args.fetch_text else None,
            text_items=text_items,
            max_text_per_company=args.max_text_per_company,
            text_chars=args.text_chars,
            include_6k=args.include_6k,
        )
        if rows:
            stats["companies_with_8k"] += 1
            stats["filings"] += len(rows)
            stats["files_with_text"] += sum(1 for r in rows if "正文摘要：" in r["summary"])
        all_rows.extend(rows)

        if idx % 25 == 0 or idx == len(resolved):
            elapsed = time.time() - started
            print(
                f"[fetch] {idx}/{len(resolved)} 家 | 有 8-K {stats['companies_with_8k']} 家 | "
                f"累计 {stats['filings']} 条 | 请求 {client.stats['requests']} 次 | {elapsed:.0f}s",
                flush=True,
            )

    # 4) 导出 + 落库
    all_rows.sort(key=lambda r: (r["effective_date"], r["ticker"]))
    rule_scored = not args.no_rule_score
    csv_path = out_dir / "edgar_8k_filings.csv"
    if args.dry_run:
        print(f"[dry-run] 命中 {len(all_rows)} 条申报，未写库、未写 CSV", flush=True)
    else:
        export_csv(csv_path, all_rows, rule_scored)
        inserted, scored, enriched = write_to_sqlite(Path(args.db), all_rows, rule_scored)
        print(
            f"[write] {csv_path} | 新增入库 {inserted} 条 | 规则打分 {scored} 条 | 正文补全 {enriched} 条",
            flush=True,
        )

    # 5) 覆盖率审计：找出「一条都没抓到」和「明显偏少」的代码，便于人工补映射
    audit = audit_coverage(out_dir, resolved, all_rows, Path(args.panel) if args.panel else None)
    print(
        f"[audit] {audit['audit_csv']} | 有记录 {audit['tickers_with_filings']} 家 | "
        f"零记录 {audit['tickers_without_filings']} 家 | 偏少(<20 条) {audit['thin_tickers']} 家"
        + (f" | 训练面板覆盖 {audit['panel_covered']}/{audit['panel_total']}" if audit["panel_total"] else ""),
        flush=True,
    )
    if audit["empty_sample"]:
        print(f"[audit] 零记录样本：{', '.join(audit['empty_sample'])}", flush=True)

    summary = {
        "start": args.start,
        "end": args.end,
        "include_6k": args.include_6k,
        "universe_tickers": len(tickers),
        "resolved_cik": len(resolved),
        "unresolved_tickers": unresolved,
        "companies_scanned": stats["companies"],
        "companies_with_8k": stats["companies_with_8k"],
        "filings": len(all_rows),
        "filings_with_text": stats["files_with_text"],
        "rule_scored": rule_scored,
        "rule_model": None if not rule_scored else RULE_MODEL_NAME,
        "coverage_audit": audit,
        "requests": client.stats["requests"],
        "retries": client.stats["retries"],
        "errors": client.stats["errors"],
        "elapsed_seconds": round(time.time() - started, 1),
    }
    # 冒烟测试（指定代码 / 限流 / dry-run）不允许覆盖全量运行的汇总文件
    is_probe = bool(args.tickers or args.limit_tickers or args.dry_run or args.only_missing)
    summary_name = "run_summary_probe.json" if is_probe else "run_summary.json"
    (out_dir / summary_name).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== EDGAR 8-K 汇总（{summary_name}）===")
    for key in ("universe_tickers", "resolved_cik", "companies_with_8k", "filings", "filings_with_text",
                "requests", "retries", "errors", "elapsed_seconds"):
        print(f"  {key:<22}: {summary[key]}")


if __name__ == "__main__":
    main()
