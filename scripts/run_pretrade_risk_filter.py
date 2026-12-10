#!/usr/bin/env python3
"""Pre-trade major negative news veto ('landmine filter') & 30%-capped long-short portfolio CLI.

Examples:
  # 1) Pure long pre-trade landmine screening on latest StockFormer weights:
  /home/css/miniconda3/bin/python3 scripts/run_pretrade_risk_filter.py

  # 2) Long-Short screening with 30% short cap (70% long / 30% short):
  /home/css/miniconda3/bin/python3 scripts/run_pretrade_risk_filter.py --allow-short --short-ratio 0.30 --short-k 8

  # 3) Stress-test black-swan veto behavior by injecting a synthetic SEC probe headline on a top holding:
  /home/css/miniconda3/bin/python3 scripts/run_pretrade_risk_filter.py \
      --test-landmine "VRT:SEC launches accounting fraud investigation into Vertiv; CFO resigns abruptly and Q4 guidance withdrawn"
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.stock_former.llm_sentiment import (  # noqa: E402
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMConfig,
    make_article_id,
    yahoo_ticker,
)
from src.stock_former.pretrade_veto import MAX_SHORT_RATIO, PreTradeRiskFilter  # noqa: E402


def _parse_injected(spec_list: List[str]) -> Dict[str, List[Dict]]:
    injected: Dict[str, List[Dict]] = {}
    now = datetime.now(timezone.utc)
    now_str = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_str = now.strftime("%Y-%m-%d")
    for item in spec_list or []:
        if ":" not in item:
            raise SystemExit(f"--test-landmine must be 'TICKER:Headline text', got: {item}")
        sym, headline = item.split(":", 1)
        ys = yahoo_ticker(sym)
        injected.setdefault(ys, []).append(
            {
                "article_id": make_article_id(ys, headline, now),
                "ticker": ys,
                "published_utc": now_str,
                "effective_date": today_str,
                "source": "stress_test",
                "publisher": "RiskStressTest",
                "title": headline.strip(),
                "summary": headline.strip(),
                "url": "",
            }
        )
    return injected


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-trade major negative news veto & 30%-capped long-short controller")
    ap.add_argument("--data-dir", default="data/stock_former")
    ap.add_argument("--signal-path", help="Input weights JSON (default: data/stock_former/weights_latest.json)")
    ap.add_argument("--out-signal", help="Output vetted weights JSON (default: weights_vetoed_latest.json)")
    ap.add_argument("--report-path", help="Output audit report JSON (default: pretrade_veto_report.json)")
    ap.add_argument("--overwrite-latest", action="store_true", help="Overwrite weights_latest.json in-place")
    ap.add_argument("--lookback-hours", type=int, default=72, help="Recent news window in hours (default: 72)")
    ap.add_argument("--long-veto-threshold", type=int, default=7, help="Risk score 0-10 threshold to veto a long")
    ap.add_argument("--short-veto-threshold", type=int, default=7, help="Squeeze score 0-10 threshold to veto a short")

    # Long-Short options (short hard-capped at 30%)
    ap.add_argument("--allow-short", action="store_true", help="Enable short basket (capped at 30%%)")
    ap.add_argument("--short-ratio", type=float, default=0.0, help="Target short exposure (max 0.30 = 30%%)")
    ap.add_argument("--short-k", type=int, default=8, help="Number of short positions when shorting is enabled")
    ap.add_argument("--max-single-short", type=float, default=0.05, help="Max single-stock short weight (default: 0.05)")
    ap.add_argument(
        "--keep-long-100",
        action="store_true",
        help="Keep 100%% long exposure when adding shorts instead of scaling long to (1 - short_ratio)",
    )
    ap.add_argument(
        "--dsa-light-gate",
        action="store_true",
        help="Apply daily_stock_analysis Market Light red-light (<40) 0.70x defensive scaling",
    )
    ap.add_argument(
        "--dsa-no-chase-bias",
        type=float,
        help="Optional DSA anti-chasing hard veto on 5-day MA bias %% (e.g. 10.0 vetoes bias_ma5 > +10%%)",
    )

    # LLM config
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", DEFAULT_API_KEY))
    ap.add_argument("--model", default=os.getenv("OPENAI_MODEL", DEFAULT_MODEL))
    ap.add_argument("--llm-workers", type=int, default=2)
    ap.add_argument("--fetch-workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=90)

    # Synthetic black-swan stress test
    ap.add_argument(
        "--test-landmine",
        action="append",
        help="Inject synthetic news 'TICKER:Headline' for dry-run veto verification (repeatable)",
    )
    args = ap.parse_args()

    if args.short_ratio > MAX_SHORT_RATIO:
        print(f"[guardrail] requested --short-ratio {args.short_ratio:.2f} clamped to {MAX_SHORT_RATIO:.2f} (30% cap)")

    llm_cfg = LLMConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        timeout=args.timeout,
        max_workers=args.llm_workers,
    )
    screener = PreTradeRiskFilter(
        llm_cfg=llm_cfg,
        data_dir=args.data_dir,
        lookback_hours=args.lookback_hours,
        long_veto_threshold=args.long_veto_threshold,
        short_veto_threshold=args.short_veto_threshold,
        fetch_workers=args.fetch_workers,
    )

    injected = _parse_injected(args.test_landmine) if args.test_landmine else None
    allow_short = bool(args.allow_short or args.short_ratio > 0)
    new_sig, rep = screener.run_and_save(
        signal_path=args.signal_path,
        out_signal_path=args.out_signal,
        report_path=args.report_path,
        allow_short=allow_short,
        short_ratio=args.short_ratio,
        short_k=args.short_k,
        max_single_short=args.max_single_short,
        gross_cap_one=not args.keep_long_100,
        dsa_light_gate=args.dsa_light_gate,
        strict_no_chase_bias=args.dsa_no_chase_bias,
        overwrite_latest=args.overwrite_latest,
        injected_news=injected,
    )

    print("\n================ Pre-Trade Risk Veto & DSA Sentiment Summary ================")
    ml = rep.get("dsa_market_light")
    if ml:
        print(
            f"DSA MarketLight: {ml['score']}/100 [{ml['status'].upper()} / {ml['temperature_label']}] "
            f"(广度={ml['breadth_score']}, 指数={ml['index_score']}, 极端比={ml['extreme_score']})"
        )
    print(
        f"Signal Date   : {rep['signal_date']} | Model: {rep['llm_model']} | Elapsed: {rep['elapsed_sec']}s\n"
        f"Long Exposure : {new_sig['long_exposure']:6.2%} | Short Exposure: {new_sig['short_exposure']:6.2%} "
        f"(Cap <= {MAX_SHORT_RATIO:.0%}) | Net: {new_sig['net_exposure']:+6.2%}"
    )
    if rep["vetoed_longs"]:
        print("\n[VETOED LONGS - 多头排雷剔除]:")
        for v in rep["vetoed_longs"]:
            print(f"  - {v['symbol']:<6} risk={v['risk_score']}/10 [{v['category']}] {v['reason_zh']} | {v['trigger_title'][:70]}")
    else:
        print("\n[VETOED LONGS]: 0 (当前多头持仓均无重大实质性利空)")

    if rep["replaced_longs"]:
        print("\n[REPLACED LONGS - 顺位安全递补]:")
        for r in rep["replaced_longs"]:
            print(f"  + {r['symbol']:<6} risk={r['risk_score']}/10 ({r['reason_zh']})")

    if rep["selected_shorts"]:
        print("\n[SELECTED SHORTS - 空头组合 (总计 <= 30%)]:")
        for s in rep["selected_shorts"]:
            w = new_sig["weights"].get(s["symbol"], 0.0)
            print(
                f"  * {s['symbol']:<6} {w:+6.2%} | risk={s['risk_score']}/10 squeeze={s['squeeze_score']}/10 | {s['reason_zh']}"
            )


if __name__ == "__main__":
    main()
