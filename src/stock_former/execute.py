"""Send the latest StockFormer weights to Interactive Brokers (dry-run by default)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from .config import SFConfig


def load_signal(cfg: SFConfig, signal_file: str = "weights_latest.json") -> Dict:
    path = Path(cfg.data_dir) / signal_file
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `signal` or `train` first")
    return json.loads(path.read_text())


def execute(
    cfg: SFConfig,
    ib_port: int = 4002,
    budget: float = 100_000.0,
    dry_run: bool = True,
    allow_live: bool = False,
    order_type: str = "limit",
    client_id: int = 26,
    pretrade_veto: bool = False,
    allow_short: bool = False,
    short_ratio: float = 0.0,
    lookback_hours: int = 72,
) -> Dict:
    from ..trading.ib_manager import IBAccount, IBManager
    from .pretrade_veto import MAX_SHORT_RATIO, PreTradeRiskFilter, enforce_short_cap

    if pretrade_veto:
        screener = PreTradeRiskFilter(data_dir=cfg.data_dir, lookback_hours=lookback_hours)
        signal, _ = screener.run_and_save(
            allow_short=bool(allow_short or short_ratio > 0),
            short_ratio=short_ratio,
            short_k=cfg.short_k,
        )
    else:
        vetoed_path = Path(cfg.data_dir) / "weights_vetoed_latest.json"
        signal = load_signal(cfg, "weights_vetoed_latest.json" if (allow_short and vetoed_path.exists()) else "weights_latest.json")

    if allow_short or short_ratio > 0:
        cap = min(max(float(short_ratio), MAX_SHORT_RATIO if allow_short and short_ratio == 0 else 0.0), MAX_SHORT_RATIO)
        weights = enforce_short_cap(signal["weights"], max_short_ratio=cap)
    else:
        weights = {k: float(v) for k, v in signal["weights"].items() if float(v) > 0}

    short_sum = sum(abs(v) for v in weights.values() if v < 0)
    if short_sum > MAX_SHORT_RATIO + 1e-4:
        raise SystemExit(f"Safety abort: short exposure {short_sum:.1%} exceeds 30% hard cap!")

    if not weights:
        print(f"Signal {signal['date']} is 100% cash (risk-off) — no orders to place.")
        return {"orders_plan": {"sell": [], "buy": []}, "orders_submitted": 0, "orders": []}

    account = IBAccount(name="sf", host="127.0.0.1", port=ib_port, client_id=client_id)
    mgr = IBManager([account])
    try:
        try:
            info = mgr.get_account_info()
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                f"Cannot connect to IB at 127.0.0.1:{ib_port} ({exc}).\n"
                "1) Open TWS / IB Gateway and log in\n"
                "2) File > Global Configuration > API > Settings\n"
                "3) Enable 'ActiveX and Socket Clients', port 4002 (paper) / 4001 (live), trusted IP 127.0.0.1\n"
                "4) Re-run this command"
            ) from exc
        print(
            f"IB account {info['account_number']}  netliq ${float(info['equity']):,.2f}  "
            f"paper={info['is_paper']}  port={ib_port}"
        )
        if not account.is_paper and not allow_live:
            raise SystemExit(
                f"Refusing to trade a NON-PAPER account on port {ib_port}.\n"
                "Use IB Gateway paper (port 4002) or pass --allow-live to confirm real orders."
            )
        plan = mgr.execute_portfolio_rebalance(
            weights,
            account_name=account.name,
            dry_run=dry_run,
            capital_budget=budget,
            preserve_unlisted=True,
            order_type=order_type,
            time_in_force="day",
        )
        sells = plan.get("orders_plan", {}).get("sell", [])
        buys = plan.get("orders_plan", {}).get("buy", [])
        mode = "DRY-RUN" if dry_run else "LIVE SUBMISSION"
        print(
            f"\n[{mode}] signal date {signal['date']}  budget ${budget:,.0f}  "
            f"holdings {len(weights)}  cash {signal.get('cash', 0):.1%}"
        )
        for item in sells + buys:
            print(
                f"  {item['side'].upper():<4} {item['symbol']:<7} {item['order_qty']:>6} sh "
                f"@ ~${item['ref_price']:>9.2f}  (target {item['target_shares']:>6} sh, "
                f"weight {item['target_weight']:.1%})"
            )
        if not sells and not buys:
            print("  No rebalance needed (already on target).")
        if dry_run:
            print("\nDry-run only. Re-run with --execute to submit these orders.")
        return plan
    finally:
        mgr.disconnect()
