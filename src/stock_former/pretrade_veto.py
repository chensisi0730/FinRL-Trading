"""Pre-trade major negative news veto ('landmine filter') & 30%-capped long-short risk controller.

Capabilities:
1. Long Book Landmine Veto: scans live news (last 48-72h) for target long stocks + backup
   candidates using local ``qwen3.8``. Vetoes material fundamental landmines (accounting fraud,
   SEC/DOJ probe, bankruptcy/default, earnings crash/guidance slash, abrupt CEO/CFO exit,
   major recall/lawsuit) and reallocates weight to healthy top-ranked backups.
2. Long-Short Support with 30% Short Cap: supports both long-only and long-short portfolios,
   hard-capping total short exposure at ``MAX_SHORT_RATIO = 0.30`` (30% / 3成). Also screens
   short candidates against buyout/earnings-beat short-squeeze risks (``veto_short``).
"""

from __future__ import annotations

import concurrent.futures
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dsa_sentiment import (
    DSASocialAndIntelAdapter,
    compute_dsa_signal_attribution,
    load_latest_dsa_stock_snapshot,
)
from .llm_sentiment import (
    LLMConfig,
    NewsCollector,
    NewsSentimentCache,
    QwenSentimentClient,
    _extract_json_payload,
    norm_ticker,
    yahoo_ticker,
)

MAX_SHORT_RATIO: float = 0.30  # 硬性风控红线：做空总比例最高不超过 30%（3成）


PRETRADE_VETO_SYSTEM_PROMPT = (
    "你是美股量化实盘下单前的首席风控官（Pre-Trade Risk Officer），融合了 daily_stock_analysis 情报与情绪评分框架。\n"
    "请根据某只股票近期的真实新闻、社区舆情（Reddit/X/Polymarket）与量价乖离上下文，严格甄别是否存在：\n"
    "1) 【重大实质性利空（多头排雷）】：财报暴雷/业绩预亏大幅砍指引、财务造假/审计异常、SEC/监管司法立案调查、债务违约/破产风险、核心高管突辞、高管或大股东巨额恶意减持(insider sell-down)、大额解禁冲击、重大败诉/召回；\n"
    "2) 【重大实质性利好/逼空催化（空头排雷）】：被溢价并购要约、财报井喷远超预期并上调指引、重磅产品获批/巨额订单、社区极端轧空(short squeeze)异动。\n"
    "注意：普通分析师例行评述、大盘涨跌连带报道、无实质内容的媒体口水文【不属于】重大排雷事件，应正常放行。\n"
    "仅输出单个 JSON 对象（不要输出任何额外文字或代码块），字段如下：\n"
    "{\n"
    '  "risk_score": 0到10整数(0=无利空, 1~4=普通噪音或轻微波动, 5~6=中等负面观察, 7~10=重大实质利空必须多头排雷),\n'
    '  "squeeze_score": 0到10整数(0=无逼空风险, 7~10=溢价并购/财报大超预期/重磅获批/散户轧空等禁止做空),\n'
    '  "dsa_sentiment_score": 0到100整数(对齐 daily_stock_analysis 综合情绪评分: >70强烈看多, 60~70看多, 40~60震荡, <40看空),\n'
    '  "sentiment": -1.0到1.0浮点数,\n'
    '  "veto_long": true或false,\n'
    '  "veto_short": true或false,\n'
    '  "short_worthy": true或false(当基本面发生重度实质恶化、risk_score>=8且无并购轧空风险时为true),\n'
    '  "category": "normal|earnings_miss|guidance_cut|fraud_accounting|regulatory_legal|insider_selldown|exec_departure|credit_distress|mna_buyout|earnings_beat",\n'
    '  "reason_zh": "28字以内中文风控审查结论",\n'
    '  "trigger_title": "最关键的一条触发新闻标题(无则空字符串)"\n'
    "}"
)


def enforce_short_cap(weights: Dict[str, float], max_short_ratio: float = MAX_SHORT_RATIO) -> Dict[str, float]:
    """Guarantee total short weight magnitude never exceeds ``min(max_short_ratio, 0.30)``."""
    cap = min(max(0.0, float(max_short_ratio)), MAX_SHORT_RATIO)
    cleaned = {yahoo_ticker(k): float(v) for k, v in weights.items() if abs(float(v)) > 1e-6}
    short_sum = sum(abs(v) for v in cleaned.values() if v < 0)
    if short_sum > cap + 1e-6:
        if cap <= 0:
            cleaned = {k: v for k, v in cleaned.items() if v > 0}
        else:
            scale = cap / short_sum
            for k in list(cleaned.keys()):
                if cleaned[k] < 0:
                    cleaned[k] = round(cleaned[k] * scale, 6)
    return cleaned


def _load_bottom_candidates_from_panel(
    data_dir: str | Path,
    exclude_symbols: Sequence[str],
    top_n: int = 25,
) -> List[str]:
    """Fallback bottom-ranked stock finder using 12-1 momentum / recent return from panel.npz."""
    panel_path = Path(data_dir) / "panel.npz"
    if not panel_path.exists():
        return []
    try:
        z = np.load(panel_path, allow_pickle=False)
        elig = z["eligible"][-1]
        tickers = [yahoo_ticker(str(t)) for t in z["tickers"]]
        feat_names = [str(f) for f in z["feature_names"]]
        # Combine mom12_1 and r21 to identify weakest eligible stocks when scores_bottom isn't in json
        idx_mom = feat_names.index("mom12_1") if "mom12_1" in feat_names else 0
        idx_r21 = feat_names.index("r21") if "r21" in feat_names else 0
        weak_score = 0.6 * z["feats"][-1, :, idx_mom].astype(np.float32) + 0.4 * z["feats"][-1, :, idx_r21].astype(
            np.float32
        )
        weak_score = np.where(elig, weak_score, np.inf)
        excl = {yahoo_ticker(s) for s in exclude_symbols}
        order = np.argsort(weak_score)
        out = []
        for j in order:
            if not np.isfinite(weak_score[j]):
                break
            sym = tickers[j]
            if sym not in excl:
                out.append(sym)
                if len(out) >= top_n:
                    break
        return out
    except Exception:  # noqa: BLE001
        return []


PRETRADE_BATCH_VETO_SYSTEM_PROMPT = (
    "你是美股量化实盘下单前的首席风控官（Pre-Trade Risk Officer），融合了 daily_stock_analysis 情报与情绪评分框架。\n"
    "请对输入的【每一只股票】独立审查其近期新闻、社区舆情与量价乖离上下文，甄别是否存在：\n"
    "1) 【重大实质性利空（多头排雷 veto_long=true）】：财报暴雷/大幅砍指引、财务造假/审计异常、SEC/监管司法立案调查、违约破产风险、核心高管突辞、恶意巨额减持、重大败诉召回；\n"
    "2) 【重大实质性利好/逼空催化（空头排雷 veto_short=true）】：被溢价并购要约、财报井喷上调指引、重磅获批/巨额订单、散户轧空异动。\n"
    "普通分析师评述、大盘涨跌连带报道、媒体口水文【不属于】重大排雷事件，应正常放行(veto_long=false, veto_short=false)。\n"
    "严格只输出一个 JSON 数组（不要输出任何额外文字或代码块），数组中每个元素对应一只输入股票：\n"
    '[{"symbol":"股票代码","risk_score":0到10整数(>=7触发多头排雷),"squeeze_score":0到10整数(>=7禁止做空),'
    '"dsa_sentiment_score":0到100整数(>70强烈看多,60~70看多,40~60震荡,<40看空),"sentiment":-1.0到1.0浮点数,'
    '"veto_long":true或false,"veto_short":true或false,"short_worthy":true或false(risk_score>=8且无并购轧空为true),'
    '"category":"normal|earnings_miss|guidance_cut|fraud_accounting|regulatory_legal|insider_selldown|exec_departure|credit_distress|mna_buyout|earnings_beat",'
    '"reason_zh":"24字以内中文结论","trigger_title":"关键触发新闻标题(无则空串)"}]'
)


class PreTradeRiskFilter:
    """Live pre-trade news screener powered by local qwen3.8."""

    def __init__(
        self,
        llm_cfg: Optional[LLMConfig] = None,
        data_dir: str | Path = "data/stock_former",
        lookback_hours: int = 72,
        long_veto_threshold: int = 7,
        short_veto_threshold: int = 7,
        fetch_workers: int = 8,
    ):
        self.data_dir = Path(data_dir)
        self.lookback_hours = lookback_hours
        self.long_veto_threshold = long_veto_threshold
        self.short_veto_threshold = short_veto_threshold
        self.fetch_workers = fetch_workers
        self.collector = NewsCollector()
        self.social = DSASocialAndIntelAdapter()
        self.cache = NewsSentimentCache(self.data_dir / "news_sentiment_cache.sqlite")
        self.llm = QwenSentimentClient(llm_cfg or LLMConfig())

    def _audit_batch_tickers(
        self,
        batch_syms: List[str],
        articles_by_sym: Dict[str, List[Dict[str, Any]]],
        dsa_metrics: Dict[str, Dict[str, float]],
        social_by_sym: Dict[str, Optional[Dict[str, Any]]],
        market_light: Optional[Dict[str, Any]],
        strict_no_chase_bias: Optional[float],
    ) -> Dict[str, Dict[str, Any]]:
        """Pack multiple tickers into a single qwen3.8 JSON-array call (~5x faster on single GPU)."""
        out: Dict[str, Dict[str, Any]] = {}
        need_llm: List[str] = []
        for sym in batch_syms:
            arts = articles_by_sym.get(sym, [])
            soc = social_by_sym.get(sym)
            if not arts and not soc:
                out[sym] = self._audit_single_ticker(sym, [], dsa_metrics.get(sym), None, market_light, strict_no_chase_bias)
            else:
                need_llm.append(sym)
        if not need_llm:
            return out

        blocks = []
        for sym in need_llm:
            dsa_t = dsa_metrics.get(sym) or {}
            bias5 = float(dsa_t.get("bias_ma5_pct", 0.0))
            soc = social_by_sym.get(sym)
            arts = articles_by_sym.get(sym, [])[:4]
            header = (
                f"[{sym}] 乖离={bias5:+.1f}% 均线={dsa_t.get('ma_alignment', 0):+.2f} "
                f"获利盘={dsa_t.get('profit_chip60_pct', 50):.0f}%"
            )
            if soc:
                header += f" 社交:{json.dumps(soc, ensure_ascii=False)[:140]}"
            n_lines = [f" - {a['title'][:120]}" for a in arts]
            blocks.append(header + "\n" + "\n".join(n_lines))

        user_prompt = f"按 JSON 数组返回这 {len(need_llm)} 只股票的风控排雷结果：\n" + "\n".join(blocks)
        try:
            raw = self.llm.chat_completion(
                system_prompt=PRETRADE_BATCH_VETO_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_tokens=max(500, 150 * len(need_llm)),
                temperature=0.05,
            )
            parsed = _extract_json_payload(raw)
            if isinstance(parsed, dict):
                parsed = parsed.get("items") or parsed.get("results") or [parsed]
            if not isinstance(parsed, list):
                raise ValueError("Batch output not a list")

            by_sym = {}
            for idx, item in enumerate(parsed):
                if isinstance(item, dict):
                    s_key = yahoo_ticker(item.get("symbol") or (need_llm[idx] if idx < len(need_llm) else ""))
                    if s_key:
                        by_sym[s_key] = item

            for sym in need_llm:
                it = by_sym.get(sym)
                if not it:
                    out[sym] = self._audit_single_ticker(
                        sym, articles_by_sym.get(sym, []), dsa_metrics.get(sym), social_by_sym.get(sym), market_light, strict_no_chase_bias
                    )
                    continue
                dsa_t = dsa_metrics.get(sym) or {}
                bias5 = float(dsa_t.get("bias_ma5_pct", 0.0))
                chase_warn = bias5 > 5.0
                arts = articles_by_sym.get(sym, [])
                risk_score = int(np.clip(int(it.get("risk_score", 0) or 0), 0, 10))
                squeeze_score = int(np.clip(int(it.get("squeeze_score", 0) or 0), 0, 10))
                sentiment = float(np.clip(float(it.get("sentiment", 0.0) or 0.0), -1.0, 1.0))
                def_dsa = int(np.clip(round(50.0 + sentiment * 35.0), 0, 100))
                dsa_sc = int(np.clip(int(it.get("dsa_sentiment_score", def_dsa) or def_dsa), 0, 100))
                veto_long = bool(it.get("veto_long", False)) or (risk_score >= self.long_veto_threshold)
                veto_short = bool(it.get("veto_short", False)) or (squeeze_score >= self.short_veto_threshold)
                short_worthy = bool(it.get("short_worthy", False)) or (risk_score >= 8 and not veto_short)
                cat = str(it.get("category", "normal"))
                reason_zh = str(it.get("reason_zh", "完成新闻审查"))
                if not veto_long and strict_no_chase_bias is not None and bias5 > strict_no_chase_bias:
                    veto_long = True
                    cat = "overheat_no_chase"
                    reason_zh = f"DSA防追高拦截: 5日乖离率{bias5:+.1f}%超阈值({reason_zh})"
                out[sym] = {
                    "symbol": sym,
                    "news_count": len(arts),
                    "risk_score": risk_score,
                    "squeeze_score": squeeze_score,
                    "dsa_sentiment_score": dsa_sc,
                    "sentiment": round(sentiment, 3),
                    "veto_long": veto_long,
                    "veto_short": veto_short,
                    "short_worthy": short_worthy,
                    "category": cat,
                    "reason_zh": reason_zh,
                    "trigger_title": str(it.get("trigger_title", "")),
                    "dsa_tech": dsa_t,
                    "chase_high_warning": chase_warn,
                    "dsa_signal_attribution": compute_dsa_signal_attribution(dsa_t, len(arts), sentiment, risk_score, market_light),
                }
            return out
        except Exception:  # noqa: BLE001
            for sym in need_llm:
                out[sym] = self._audit_single_ticker(
                    sym, articles_by_sym.get(sym, []), dsa_metrics.get(sym), social_by_sym.get(sym), market_light, strict_no_chase_bias
                )
            return out

    def _audit_single_ticker(
        self,
        ticker: str,
        articles: List[Dict[str, Any]],
        dsa_tech: Optional[Dict[str, float]] = None,
        social_intel: Optional[Dict[str, Any]] = None,
        market_light: Optional[Dict[str, Any]] = None,
        strict_no_chase_bias: Optional[float] = None,
    ) -> Dict[str, Any]:
        sym = yahoo_ticker(ticker)
        bias5 = float((dsa_tech or {}).get("bias_ma5_pct", 0.0))
        chase_warn = bias5 > 5.0  # DSA StockAnalyzer rule: (Close - MA5)/MA5 < 5%

        if not articles and not social_intel:
            base_dsa_sc = int(np.clip(round(55 + (dsa_tech or {}).get("ma_alignment", 0.0) * 15), 25, 85))
            no_chase_veto = bool(strict_no_chase_bias is not None and bias5 > strict_no_chase_bias)
            return {
                "symbol": sym,
                "news_count": 0,
                "risk_score": 7 if no_chase_veto else 0,
                "squeeze_score": 0,
                "dsa_sentiment_score": base_dsa_sc,
                "sentiment": 0.0,
                "veto_long": no_chase_veto,
                "veto_short": False,
                "short_worthy": False,
                "category": "overheat_no_chase" if no_chase_veto else "no_news",
                "reason_zh": (
                    f"DSA防追高拦截: 5日乖离率{bias5:+.1f}%超阈值"
                    if no_chase_veto
                    else f"近{self.lookback_hours}小时无异常新闻，正常放行"
                ),
                "trigger_title": "",
                "dsa_tech": dsa_tech or {},
                "chase_high_warning": chase_warn,
                "dsa_signal_attribution": compute_dsa_signal_attribution(dsa_tech, 0, 0.0, 0, market_light),
            }

        top_arts = articles[:10]
        lines = []
        for idx, a in enumerate(top_arts, 1):
            s_txt = f" | 摘要: {a['summary'][:180]}" if a.get("summary") else ""
            lines.append(f"{idx}. [{a['published_utc']}] ({a.get('publisher', '')}) {a['title']}{s_txt}")

        extra_ctx = []
        if dsa_tech:
            extra_ctx.append(
                f"DSA量价筹码上下文: 5日乖离率={bias5:+.2f}%(>5%为追高过热), "
                f"均线排列得分={dsa_tech.get('ma_alignment', 0):+.2f}, "
                f"60日获利筹码占比={dsa_tech.get('profit_chip60_pct', 50):.1f}%"
            )
        if social_intel:
            extra_ctx.append(f"DSA社交舆情(Reddit/X/Polymarket): {json.dumps(social_intel, ensure_ascii=False)[:320]}")

        ctx_block = ("\n" + "\n".join(extra_ctx)) if extra_ctx else ""
        user_prompt = (
            f"审查标的: {sym}{ctx_block}\n"
            f"近期新闻与社区讨论列表（共{len(articles)}条，展示最新{len(top_arts)}条）：\n" + "\n".join(lines)
        )
        try:
            raw = self.llm.chat_completion(
                system_prompt=PRETRADE_VETO_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_tokens=420,
                temperature=0.05,
            )
            parsed = _extract_json_payload(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f"Non-dict response: {raw[:200]}")

            risk_score = int(np.clip(int(parsed.get("risk_score", 0) or 0), 0, 10))
            squeeze_score = int(np.clip(int(parsed.get("squeeze_score", 0) or 0), 0, 10))
            sentiment = float(np.clip(float(parsed.get("sentiment", 0.0) or 0.0), -1.0, 1.0))
            default_dsa = int(np.clip(round(50.0 + sentiment * 35.0), 0, 100))
            dsa_sc = int(np.clip(int(parsed.get("dsa_sentiment_score", default_dsa) or default_dsa), 0, 100))
            veto_long = bool(parsed.get("veto_long", False)) or (risk_score >= self.long_veto_threshold)
            veto_short = bool(parsed.get("veto_short", False)) or (squeeze_score >= self.short_veto_threshold)
            short_worthy = bool(parsed.get("short_worthy", False)) or (risk_score >= 8 and not veto_short)
            cat = str(parsed.get("category", "normal"))
            reason_zh = str(parsed.get("reason_zh", "完成新闻审查"))

            if not veto_long and strict_no_chase_bias is not None and bias5 > strict_no_chase_bias:
                veto_long = True
                cat = "overheat_no_chase"
                reason_zh = f"DSA防追高拦截: 5日乖离率{bias5:+.1f}%超阈值({reason_zh})"

            return {
                "symbol": sym,
                "news_count": len(articles),
                "risk_score": risk_score,
                "squeeze_score": squeeze_score,
                "dsa_sentiment_score": dsa_sc,
                "sentiment": round(sentiment, 3),
                "veto_long": veto_long,
                "veto_short": veto_short,
                "short_worthy": short_worthy,
                "category": cat,
                "reason_zh": reason_zh,
                "trigger_title": str(parsed.get("trigger_title", "")),
                "dsa_tech": dsa_tech or {},
                "chase_high_warning": chase_warn,
                "dsa_signal_attribution": compute_dsa_signal_attribution(
                    dsa_tech, len(articles), sentiment, risk_score, market_light
                ),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "symbol": sym,
                "news_count": len(articles),
                "risk_score": 0,
                "squeeze_score": 0,
                "dsa_sentiment_score": 50,
                "sentiment": 0.0,
                "veto_long": False,
                "veto_short": False,
                "short_worthy": False,
                "category": "audit_error",
                "reason_zh": f"审查接口异常降级放行: {str(exc)[:40]}",
                "trigger_title": "",
                "dsa_tech": dsa_tech or {},
                "chase_high_warning": chase_warn,
                "dsa_signal_attribution": compute_dsa_signal_attribution(dsa_tech, len(articles), 0.0, 0, market_light),
            }

    def screen_signal(
        self,
        signal: Dict[str, Any],
        allow_short: bool = False,
        short_ratio: float = 0.0,
        short_k: int = 10,
        max_single_short: float = 0.05,
        gross_cap_one: bool = True,
        dsa_light_gate: bool = False,
        strict_no_chase_bias: Optional[float] = None,
        injected_news: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Run pre-trade news veto on ``signal`` and return ``(new_signal, audit_report)``.

        Args:
            signal: Dict loaded from ``weights_latest.json``.
            allow_short: Enable short basket construction / preservation.
            short_ratio: Desired short ratio (automatically clamped to ``<= 0.30`` / 3成).
            short_k: Max number of short stocks when ``short_ratio > 0``.
            max_single_short: Per-stock short weight cap (default 5% = 0.05).
            gross_cap_one: When True and ``short_ratio > 0``, scale long exposure to
                ``(1 - short_ratio) * base_long_sum`` (e.g. 70% long / 30% short = 100% gross).
                When False, keep base long exposure and add up to 30% short.
            injected_news: Optional synthetic news dictionary ``{symbol: [article_dict, ...]}``
                for stress-testing veto behavior.
        """
        t0 = time.time()
        raw_weights = {yahoo_ticker(k): float(v) for k, v in signal.get("weights", {}).items() if abs(float(v)) > 1e-6}
        orig_longs = [k for k, v in raw_weights.items() if v > 0]
        orig_shorts = [k for k, v in raw_weights.items() if v < 0]

        eff_short_ratio = min(max(0.0, float(short_ratio)), MAX_SHORT_RATIO) if allow_short else 0.0
        if allow_short and eff_short_ratio == 0.0 and orig_shorts:
            eff_short_ratio = min(sum(abs(raw_weights[k]) for k in orig_shorts), MAX_SHORT_RATIO)

        scores_top = {yahoo_ticker(k): float(v) for k, v in signal.get("scores_top", {}).items()}
        backup_longs = [k for k in scores_top.keys() if k not in orig_longs]

        scores_bottom_raw = signal.get("scores_bottom", {})
        if scores_bottom_raw:
            bottom_cands = [yahoo_ticker(k) for k in scores_bottom_raw.keys()]
        elif eff_short_ratio > 0:
            bottom_cands = _load_bottom_candidates_from_panel(
                self.data_dir,
                exclude_symbols=orig_longs + backup_longs,
                top_n=max(short_k * 2, 16),
            )
        else:
            bottom_cands = []

        # Assemble primary symbols first; backup longs are audited lazily only when needed!
        short_probe_n = (max(int(short_k) + 3, 6) if eff_short_ratio > 0 else 0)
        inspect_syms: List[str] = []
        for s in orig_longs + orig_shorts + bottom_cands[:short_probe_n]:
            if s not in inspect_syms:
                inspect_syms.append(s)

        # Load DSA StockAnalyzer technical/chip emotion snapshot & DSA Market Light (0..100)
        all_possible_syms = list(dict.fromkeys(inspect_syms + backup_longs[:15]))
        dsa_metrics, market_light = load_latest_dsa_stock_snapshot(symbols=all_possible_syms)
        macro_headlines = self.social.fetch_marketwatch_macro_headlines(limit=5)
        if market_light is not None:
            market_light["macro_headlines"] = macro_headlines
            print(
                f"[dsa-market-light] {market_light.get('trade_date', '')} score={market_light['score']}/100 "
                f"[{market_light['status'].upper()} / {market_light['temperature_label']}] "
                f"(breadth={market_light['breadth_score']}, index={market_light['index_score']}, "
                f"extreme={market_light['extreme_score']})",
                flush=True,
            )

        print(
            f"[pretrade-veto] fetching live {self.lookback_hours}h news & Reddit/social intel for {len(inspect_syms)} primary tickers "
            f"(long={len(orig_longs)}, short_cap={eff_short_ratio:.0%})...",
            flush=True,
        )

        articles_by_sym: Dict[str, List[Dict[str, Any]]] = {}
        social_by_sym: Dict[str, Optional[Dict[str, Any]]] = {}

        def _collect_all(sym: str):
            news_rows = self.collector.fetch_recent_for_ticker(sym, self.lookback_hours)
            reddit_rows = self.social.fetch_public_reddit_posts(sym, limit=2)
            merged_map = {r["article_id"]: r for r in (news_rows + reddit_rows)}
            adanos = self.social.fetch_adanos_social(sym)
            return list(merged_map.values()), adanos

        def _fetch_and_audit(syms_to_run: List[str]) -> Dict[str, Dict[str, Any]]:
            if not syms_to_run:
                return {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, self.fetch_workers)) as pool:
                futs = {pool.submit(_collect_all, sym): sym for sym in syms_to_run if sym not in articles_by_sym}
                for fut in concurrent.futures.as_completed(futs):
                    sym = futs[fut]
                    try:
                        rows, adanos = fut.result()
                    except Exception:  # noqa: BLE001
                        rows, adanos = [], None
                    if rows:
                        self.cache.upsert_raw_articles(rows)
                    articles_by_sym[sym] = rows
                    social_by_sym[sym] = adanos

            if injected_news:
                for sym, extra_rows in injected_news.items():
                    ys = yahoo_ticker(sym)
                    if ys in syms_to_run:
                        articles_by_sym[ys] = list(extra_rows) + articles_by_sym.get(ys, [])

            res: Dict[str, Dict[str, Any]] = {}
            chunk_sz = 9
            chunks = [syms_to_run[i : i + chunk_sz] for i in range(0, len(syms_to_run), chunk_sz)]
            # Keep concurrency <= 2 to avoid llama.cpp single-GPU queue timeouts
            workers = max(1, min(self.llm.cfg.max_workers, 2))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(
                        self._audit_batch_tickers,
                        ch,
                        articles_by_sym,
                        dsa_metrics,
                        social_by_sym,
                        market_light,
                        strict_no_chase_bias,
                    ): ch
                    for ch in chunks
                }
                for b_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    res.update(fut.result())
                    print(
                        f"[pretrade-veto] audited {b_done}/{len(chunks)} batches ({len(res)}/{len(syms_to_run)} tickers)",
                        flush=True,
                    )
            return res

        audits = _fetch_and_audit(inspect_syms)

        # ---------------- Step 1: Long Book Veto & Backup Replacement ----------------
        base_long_sum = sum(raw_weights[k] for k in orig_longs) if orig_longs else 0.0
        # Optional DSA Market Light red-light defensive scaling
        if dsa_light_gate and market_light and market_light.get("status") == "red":
            base_long_sum = round(base_long_sum * 0.70, 6)
            print("[dsa-market-light] RED light (<40) defensive gate triggered -> scaling long budget by 0.70x", flush=True)
        if gross_cap_one and eff_short_ratio > 0 and base_long_sum > (1.0 - eff_short_ratio):
            target_long_budget = round((1.0 - eff_short_ratio) * base_long_sum, 6)
        else:
            target_long_budget = round(base_long_sum, 6)

        kept_longs: List[str] = []
        vetoed_longs: List[Dict[str, Any]] = []
        for sym in orig_longs:
            au = audits[sym]
            if au["veto_long"]:
                vetoed_longs.append(au)
            else:
                kept_longs.append(sym)

        replaced_longs: List[str] = []
        needed = len(orig_longs) - len(kept_longs)
        if needed > 0 and backup_longs:
            probe_backups = [b for b in backup_longs[: max(needed * 2 + 2, 4)] if b not in audits]
            if probe_backups:
                print(f"[pretrade-veto] lazily auditing {len(probe_backups)} backup long candidates...", flush=True)
                audits.update(_fetch_and_audit(probe_backups))
                inspect_syms.extend([b for b in probe_backups if b not in inspect_syms])
            for cand in backup_longs:
                if cand not in audits:
                    continue
                if not audits[cand]["veto_long"] and cand not in kept_longs:
                    kept_longs.append(cand)
                    replaced_longs.append(cand)
                    if len(replaced_longs) >= needed:
                        break

        final_weights: Dict[str, float] = {}
        if kept_longs and target_long_budget > 0:
            # Preserve relative proportions for original non-equal weights, equal share for replacements
            w_each = round(target_long_budget / len(kept_longs), 6)
            for sym in kept_longs:
                final_weights[sym] = w_each

        # ---------------- Step 2: Short Book Construction & Squeeze Veto (<= 30%) ----------------
        selected_shorts: List[str] = []
        vetoed_shorts: List[Dict[str, Any]] = []
        if eff_short_ratio > 0:
            # Priority 1: Vetoed severe-negative stocks suitable for shorting; Priority 2: existing shorts; Priority 3: bottom-ranked stocks
            landmine_shorts = [
                au["symbol"]
                for au in sorted(audits.values(), key=lambda x: (-x["risk_score"], x["sentiment"]))
                if au["short_worthy"] and not au["veto_short"] and au["symbol"] not in final_weights
            ]
            short_pool: List[str] = []
            for s in landmine_shorts + orig_shorts + bottom_cands:
                if s not in final_weights and s not in short_pool and s in audits:
                    short_pool.append(s)

            target_sk = max(1, int(short_k))
            for sym in short_pool:
                au = audits[sym]
                if au["veto_short"]:
                    vetoed_shorts.append(au)
                    continue
                selected_shorts.append(sym)
                if len(selected_shorts) >= target_sk:
                    break

            if selected_shorts:
                per_short = min(float(max_single_short), eff_short_ratio / len(selected_shorts))
                for sym in selected_shorts:
                    final_weights[sym] = -round(per_short, 6)

        final_weights = enforce_short_cap(final_weights, max_short_ratio=eff_short_ratio)
        actual_long_sum = round(sum(v for v in final_weights.values() if v > 0), 6)
        actual_short_sum = round(sum(abs(v) for v in final_weights.values() if v < 0), 6)
        net_exposure = round(actual_long_sum - actual_short_sum, 6)
        gross_exposure = round(actual_long_sum + actual_short_sum, 6)

        new_signal = {
            **signal,
            "weights": final_weights,
            "long_exposure": actual_long_sum,
            "short_exposure": actual_short_sum,
            "net_exposure": net_exposure,
            "gross_exposure": gross_exposure,
            "cash": round(max(0.0, 1.0 - gross_exposure), 6),
            "pretrade_veto": {
                "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "model": self.llm.cfg.model,
                "lookback_hours": self.lookback_hours,
                "dsa_market_light": market_light,
                "vetoed_longs": [x["symbol"] for x in vetoed_longs],
                "replaced_longs": replaced_longs,
                "selected_shorts": selected_shorts,
                "vetoed_shorts": [x["symbol"] for x in vetoed_shorts],
                "short_ratio_cap": MAX_SHORT_RATIO,
            },
        }

        report = {
            "checked_at_utc": new_signal["pretrade_veto"]["checked_at_utc"],
            "signal_date": signal.get("date", ""),
            "elapsed_sec": round(time.time() - t0, 2),
            "llm_model": self.llm.cfg.model,
            "llm_base_url": self.llm.cfg.base_url,
            "lookback_hours": self.lookback_hours,
            "dsa_market_light": market_light,
            "long_exposure": actual_long_sum,
            "short_exposure": actual_short_sum,
            "short_cap_limit": MAX_SHORT_RATIO,
            "vetoed_longs": vetoed_longs,
            "replaced_longs": [audits[s] for s in replaced_longs],
            "selected_shorts": [audits[s] for s in selected_shorts],
            "vetoed_shorts": vetoed_shorts,
            "all_audits": [audits[s] for s in inspect_syms if s in audits],
        }
        return new_signal, report

    def run_and_save(
        self,
        signal_path: Optional[str | Path] = None,
        out_signal_path: Optional[str | Path] = None,
        report_path: Optional[str | Path] = None,
        allow_short: bool = False,
        short_ratio: float = 0.0,
        short_k: int = 10,
        max_single_short: float = 0.05,
        gross_cap_one: bool = True,
        dsa_light_gate: bool = False,
        strict_no_chase_bias: Optional[float] = None,
        overwrite_latest: bool = False,
        injected_news: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        in_path = Path(signal_path) if signal_path else (self.data_dir / "weights_latest.json")
        if not in_path.exists():
            raise FileNotFoundError(f"Signal file not found: {in_path}")
        sig = json.loads(in_path.read_text())

        new_sig, rep = self.screen_signal(
            signal=sig,
            allow_short=allow_short,
            short_ratio=short_ratio,
            short_k=short_k,
            max_single_short=max_single_short,
            gross_cap_one=gross_cap_one,
            dsa_light_gate=dsa_light_gate,
            strict_no_chase_bias=strict_no_chase_bias,
            injected_news=injected_news,
        )

        out_sig = Path(out_signal_path) if out_signal_path else (
            in_path if overwrite_latest else (self.data_dir / "weights_vetoed_latest.json")
        )
        out_rep = Path(report_path) if report_path else (self.data_dir / "pretrade_veto_report.json")
        out_sig.parent.mkdir(parents=True, exist_ok=True)
        out_rep.parent.mkdir(parents=True, exist_ok=True)
        out_sig.write_text(json.dumps(new_sig, indent=2, ensure_ascii=False))
        out_rep.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        print(f"[pretrade-veto] saved vetted weights -> {out_sig}", flush=True)
        print(f"[pretrade-veto] saved audit report   -> {out_rep}", flush=True)
        return new_sig, rep
