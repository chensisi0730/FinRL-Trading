#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四大市场（SP500 / NASDAQ / NYSE / DJIA）10年日线(1d) & 小时线(1h)回测 + IB 模拟盘自动交易系统。

用法示例：
1. 运行四大市场日线 + 小时线完整10年回测并预览 IB 模拟盘调仓计划（不实际下单）：
   python scripts/run_top20_backtest_and_ib_paper.py --market all --timeframe both --trade-market sp500 --budget 100000

2. 将策略信号实际提交到 IB 模拟盘（默认分配 $100,000 策略预算，保护账户原有其他持仓）：
   python scripts/run_top20_backtest_and_ib_paper.py --market sp500 --timeframe both --budget 100000 --execute

3. 查看当前 IB 模拟盘挂单或一键撤销未成交挂单：
   python scripts/run_top20_backtest_and_ib_paper.py --status-only
   python scripts/run_top20_backtest_and_ib_paper.py --cancel-all
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.trading.ib_manager import IBAccount, IBManager


FILES_1D = {
    "sp500": PROJECT_ROOT / "data" / "top20_10y" / "sp500_top20_10y.csv",
    "nasdaq": PROJECT_ROOT / "data" / "top20_10y" / "nasdaq_top20_10y.csv",
    "nyse": PROJECT_ROOT / "data" / "top20_10y" / "nyse_top20_10y.csv",
    "djia": PROJECT_ROOT / "data" / "top20_10y" / "djia_top20_10y.csv",
}

FILES_1H = {
    "sp500": PROJECT_ROOT / "data" / "top20_1h" / "sp500_top20_1h.csv",
    "nasdaq": PROJECT_ROOT / "data" / "top20_1h" / "nasdaq_top20_1h.csv",
    "nyse": PROJECT_ROOT / "data" / "top20_1h" / "nyse_top20_1h.csv",
    "djia": PROJECT_ROOT / "data" / "top20_1h" / "djia_top20_1h.csv",
}

SUMMARY_OUT_DIR = PROJECT_ROOT / "data" / "backtest_ib_summary"


def load_price_matrix(csv_path: Path, time_col: str, min_coverage_ratio: float = 0.7) -> pd.DataFrame:
    """加载日线或小时线 CSV 并转换为对齐的宽表价格矩阵。"""
    use_cols = [time_col, "ticker", "adj_close", "close"]
    df = pd.read_csv(csv_path, usecols=lambda c: c in use_cols)
    val_col = "adj_close" if "adj_close" in df.columns else "close"
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.drop_duplicates(subset=[time_col, "ticker"], keep="last")

    pivot = df.pivot(index=time_col, columns="ticker", values=val_col).sort_index()
    # 过滤上市时间过短的新股，保证 10 年回测期有效覆盖
    min_valid = int(len(pivot) * min_coverage_ratio)
    valid_cols = [c for c in pivot.columns if pivot[c].notna().sum() >= min_valid]
    if len(valid_cols) < 5:
        valid_cols = [c for c in pivot.columns if pivot[c].notna().sum() >= min(500, len(pivot))]

    pivot = pivot[valid_cols].ffill().dropna(how="any")
    return pivot


def calc_metrics(equity: pd.Series, bars_per_year: float, market: str, timeframe: str, strategy: str) -> Dict[str, Any]:
    """计算标准化绩效指标（支持日线 252 与小时线 252*7=1764 年化因子）。"""
    rets = equity.pct_change().dropna()
    n_bars = len(rets)
    years = n_bars / bars_per_year if bars_per_year > 0 else 0.0
    total_ret = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    ann_vol = float(rets.std() * np.sqrt(bars_per_year))
    sharpe = float((rets.mean() * bars_per_year) / ann_vol) if ann_vol > 0 else 0.0
    dd = equity / equity.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    return {
        "Market": market.upper(),
        "Timeframe": timeframe,
        "Strategy": strategy,
        "Start": str(equity.index[0]),
        "End": str(equity.index[-1]),
        "Bars": int(len(equity)),
        "Total_Return": total_ret,
        "CAGR": cagr,
        "Ann_Volatility": ann_vol,
        "Sharpe": sharpe,
        "Max_Drawdown": max_dd,
        "Calmar": calmar,
        "Final_Equity": float(equity.iloc[-1]),
    }


def backtest_matrix(
    prices: pd.DataFrame,
    market: str,
    timeframe: str,
    top_n: int = 10,
    initial_capital: float = 1_000_000.0,
    cost_rate: float = 0.001,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, float]]:
    """
    向量化+调仓步进回测引擎（支持 1d 与 1h）：
    - 1d: 126 交易日（约半年）动量选 Top-N，每月末调仓
    - 1h: 210 小时（约30个交易日）动量选 Top-N，每周末（或每35根小时K线）调仓
    """
    if timeframe == "1d":
        lookback = 126
        bars_per_year = 252.0
        rebal_dates = set(prices.resample("ME").last().index)
    else:
        lookback = 210  # 约 30 个交易日的小时线动量
        bars_per_year = 252.0 * 7.0  # 美股常规交易时段每日约 7 根 1h K线
        # 每 35 根小时线（约每周）调仓一次
        rebal_dates = set(prices.index[lookback::35])

    ret_mat = prices.pct_change().fillna(0.0).to_numpy()
    mom_df = prices.pct_change(lookback)
    mom_mat = mom_df.to_numpy()
    idx_list = prices.index
    cols = list(prices.columns)
    n_rows, n_cols = ret_mat.shape
    eff_top_n = min(top_n, n_cols)

    def _sim(is_momentum: bool) -> pd.Series:
        cap = initial_capital
        w = np.zeros(n_cols, dtype=np.float64)
        curve = np.empty(n_rows, dtype=np.float64)

        for i in range(n_rows):
            r_vec = ret_mat[i]
            w_sum = w.sum()
            if w_sum > 0:
                port_r = float(np.dot(w, r_vec))
                cap *= 1.0 + port_r
                drifted = w * (1.0 + r_vec)
                d_sum = drifted.sum()
                if d_sum > 0:
                    w = drifted / d_sum

            dt = idx_list[i]
            if dt in rebal_dates:
                m_vec = mom_mat[i]
                valid_mask = ~np.isnan(m_vec)
                if valid_mask.sum() >= eff_top_n:
                    if is_momentum:
                        valid_idx = np.where(valid_mask)[0]
                        top_sub = valid_idx[np.argsort(m_vec[valid_idx])[-eff_top_n:]]
                        new_w = np.zeros(n_cols, dtype=np.float64)
                        new_w[top_sub] = 1.0 / eff_top_n
                    else:
                        new_w = np.full(n_cols, 1.0 / n_cols, dtype=np.float64)

                    turnover = float(np.abs(new_w - w).sum()) / 2.0
                    cap *= 1.0 - turnover * cost_rate
                    w = new_w

            curve[i] = cap

        return pd.Series(curve, index=idx_list)

    strat_name = f"Momentum_Top{eff_top_n}_{timeframe.upper()}"
    bench_name = f"EqualWeight_{timeframe.upper()}"

    eq_mom = _sim(True).rename(strat_name)
    eq_bench = _sim(False).rename(bench_name)

    curves = pd.concat([eq_mom, eq_bench], axis=1)
    metrics = [
        calc_metrics(eq_mom, bars_per_year, market, timeframe, strat_name),
        calc_metrics(eq_bench, bars_per_year, market, timeframe, bench_name),
    ]

    latest_mom = mom_df.iloc[-1].dropna()
    selected = latest_mom.nlargest(eff_top_n).index.tolist()
    target_weights = {sym: round(1.0 / len(selected), 4) for sym in selected}

    return curves, metrics, target_weights


def export_ml_weights(target_weights: Dict[str, float]):
    """导出最新策略权重至 data/ml_weights.csv，兼容 src/trading/trade_executor.py 直接读取。"""
    today_str = datetime.now().strftime("%Y-%m-%d")
    rows = [{"date": today_str, "gvkey": sym, "weight": w} for sym, w in target_weights.items()]
    out_path = PROJECT_ROOT / "data" / "ml_weights.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def print_ib_status(ib_mgr: IBManager):
    """打印 IB 模拟盘账户资金、持仓与挂单详情。"""
    info = ib_mgr.get_account_info()
    positions = ib_mgr.get_positions()
    open_orders = ib_mgr.get_open_orders()

    print(f"IB 账户编号      : {info['account_number']} (模拟盘: {info['is_paper']})")
    print(f"总净值 (NetLiq)  : ${float(info['equity']):,.2f}")
    print(f"可用资金 (Avail) : ${float(info['available_funds']):,.2f}")
    print(f"购买力 (BuyPower): ${float(info['buying_power']):,.2f}")
    print(f"现金余额 (Cash)  : ${float(info['cash']):,.2f}")

    print(f"\n当前持仓 ({len(positions)} 只):")
    if not positions:
        print("  (无持仓)")
    for p in positions:
        print(
            f"  - {p['symbol']:<6} | 数量: {float(p['qty']):>8.1f} | "
            f"现价: ${float(p['current_price']):>8.2f} | 市值: ${float(p['market_value']):>11,.2f} | "
            f"未实现盈亏: ${float(p['unrealized_pl']):>10,.2f}"
        )

    print(f"\n当前活动挂单 ({len(open_orders)} 笔):")
    if not open_orders:
        print("  (无活动挂单)")
    for o in open_orders:
        lmt_str = f" @ ${o['limit_price']:.2f}" if o["limit_price"] else ""
        print(
            f"  - Order #{o['order_id']} | {o['side'].upper():<4} {o['quantity']:>6.0f} {o['symbol']:<6} "
            f"({o['order_type'].upper()}{lmt_str}, {o['tif']}) -> 状态: {o['status']}"
        )


def main():
    parser = argparse.ArgumentParser(description="四大市场 10年日线/小时线回测 + IB 模拟盘自动交易")
    parser.add_argument("--market", choices=["sp500", "nasdaq", "nyse", "djia", "all"], default="all", help="回测市场（默认 all）")
    parser.add_argument("--timeframe", choices=["1d", "1h", "both"], default="both", help="回测周期（默认 both: 1d+1h）")
    parser.add_argument("--trade-market", choices=["sp500", "nasdaq", "nyse", "djia"], default="sp500", help="用于生成 IB 模拟盘信号的市场（默认 sp500）")
    parser.add_argument("--trade-timeframe", choices=["1d", "1h"], default="1h", help="用于生成 IB 模拟盘信号的周期（默认 1h）")
    parser.add_argument("--top-n", type=int, default=10, help="动量选股数量（默认 10）")
    parser.add_argument("--ib-port", type=int, default=4002, help="IB 端口（4002=Gateway模拟盘, 7497=TWS模拟盘）")
    parser.add_argument("--budget", type=float, default=100000.0, help="分配给本次模拟盘策略的资金预算（默认 $100,000）")
    parser.add_argument("--order-type", choices=["market", "limit"], default="limit", help="下单类型（默认 limit 限价单）")
    parser.add_argument("--execute", action="store_true", help="是否实际向 IB 模拟盘提交订单（默认仅预览调仓计划）")
    parser.add_argument("--status-only", action="store_true", help="仅查看 IB 模拟盘账户与挂单状态")
    parser.add_argument("--cancel-all", action="store_true", help="撤销 IB 模拟盘所有未成交挂单")
    args = parser.parse_args()

    ib_mgr = IBManager([IBAccount(name="ib_paper", host="127.0.0.1", port=args.ib_port, client_id=25)])

    if args.status_only or args.cancel_all:
        try:
            if args.cancel_all:
                cnt = ib_mgr.cancel_all_orders()
                print(f"已向 IB 模拟盘发送全局撤单请求（撤单前活动挂单数: {cnt}）。\n")
            print_ib_status(ib_mgr)
        finally:
            ib_mgr.disconnect()
        return

    SUMMARY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    markets_to_run = ["sp500", "nasdaq", "nyse", "djia"] if args.market == "all" else [args.market]
    # 确保 trade_market 被包含以便拿到目标权重
    if args.trade_market not in markets_to_run:
        markets_to_run.append(args.trade_market)

    tfs_to_run = ["1d", "1h"] if args.timeframe == "both" else [args.timeframe]
    if args.trade_timeframe not in tfs_to_run:
        tfs_to_run.append(args.trade_timeframe)

    all_metrics: List[Dict[str, Any]] = []
    signals_store: Dict[Tuple[str, str], Dict[str, float]] = {}

    print("================================================================================")
    print("  第一部分：10 年历史数据回测（双边交易成本 0.1%，初始资金 $1,000,000）")
    print("================================================================================")

    for mkt in markets_to_run:
        for tf in tfs_to_run:
            csv_file = FILES_1D[mkt] if tf == "1d" else FILES_1H[mkt]
            t_col = "date" if tf == "1d" else "datetime"
            prices = load_price_matrix(csv_file, t_col)
            curves, m_list, weights = backtest_matrix(prices, mkt, tf, top_n=args.top_n)
            curves.to_csv(SUMMARY_OUT_DIR / f"{mkt}_{tf}_equity_curve.csv")
            all_metrics.extend(m_list)
            signals_store[(mkt, tf)] = weights

    df_summary = pd.DataFrame(all_metrics)
    summary_csv = SUMMARY_OUT_DIR / "backtest_1d_1h_summary.csv"
    df_summary.to_csv(summary_csv, index=False)

    disp = df_summary.copy()
    for pct_col in ["Total_Return", "CAGR", "Ann_Volatility", "Max_Drawdown"]:
        disp[pct_col] = disp[pct_col].map(lambda x: f"{x:.2%}")
    disp["Sharpe"] = disp["Sharpe"].map(lambda x: f"{x:.3f}")
    disp["Calmar"] = disp["Calmar"].map(lambda x: f"{x:.3f}")
    disp["Final_Equity"] = disp["Final_Equity"].map(lambda x: f"${x:,.0f}")

    show_cols = [
        "Market",
        "Timeframe",
        "Strategy",
        "Bars",
        "Total_Return",
        "CAGR",
        "Ann_Volatility",
        "Sharpe",
        "Max_Drawdown",
        "Calmar",
        "Final_Equity",
    ]
    print(disp[show_cols].to_string(index=False))
    print(f"\n回测汇总表已保存至: {summary_csv}")

    chosen_weights = signals_store[(args.trade_market, args.trade_timeframe)]
    weights_file = export_ml_weights(chosen_weights)
    print(f"最新调仓信号 ({args.trade_market.upper()} - {args.trade_timeframe.upper()}) 已导出至: {weights_file}")

    print("\n================================================================================")
    print(f"  第二部分：IB 模拟盘交易连接与调仓 ({args.trade_market.upper()} {args.trade_timeframe.upper()} Top-{args.top_n}, 预算 ${args.budget:,.0f})")
    print("================================================================================")

    try:
        print_ib_status(ib_mgr)

        plan_res = ib_mgr.execute_portfolio_rebalance(
            chosen_weights,
            dry_run=not args.execute,
            capital_budget=args.budget,
            preserve_unlisted=True,
            order_type=args.order_type,
            time_in_force="day",
        )

        sells = plan_res["orders_plan"]["sell"]
        buys = plan_res["orders_plan"]["buy"]
        print(f"\n策略调仓计划 (预算: ${args.budget:,.2f}, 保护非策略原有持仓: True, 订单类型: {args.order_type.upper()}):")
        for item in sells + buys:
            print(
                f"  [{item['side'].upper():<4}] {item['symbol']:<6} | "
                f"当前: {item['current_shares']:>5} -> 目标: {item['target_shares']:>5} | "
                f"下单: {item['order_qty']:>5} 股 @ 参考价 ${item['ref_price']:>8.2f} "
                f"(约 ${item['est_notional']:>9,.2f}, 权重 {item['target_weight']:.1%})"
            )

        if args.execute:
            log_dir = PROJECT_ROOT / "logs" / "orders"
            log_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_path = log_dir / f"ib_rebalance_{ts}.json"
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "timestamp": ts,
                        "account": plan_res["account"],
                        "market": args.trade_market,
                        "timeframe": args.trade_timeframe,
                        "budget": args.budget,
                        "order_type": args.order_type,
                        "orders_plan": plan_res["orders_plan"],
                        "orders_submitted": [o.__dict__ for o in plan_res["orders"]],
                    },
                    f,
                    indent=2,
                    default=str,
                )

            print(f"\n[已提交 IB 模拟盘] 共提交 {plan_res['orders_submitted']} 笔订单（日志: {log_path}）:")
            for o in plan_res["orders"]:
                print(f"  -> Order #{o.order_id}: {o.side.upper()} {o.quantity:.0f} {o.symbol} ({o.order_type.upper()}) | 状态: {o.status}")

            print("\n提交后 IB 模拟盘实时活动挂单核验:")
            for o in ib_mgr.get_open_orders():
                lmt_str = f" @ ${o['limit_price']:.2f}" if o["limit_price"] else ""
                print(
                    f"  - Order #{o['order_id']} | {o['side'].upper():<4} {o['quantity']:>5.0f} {o['symbol']:<6} "
                    f"({o['order_type'].upper()}{lmt_str}) -> IB状态: {o['status']}"
                )
        else:
            print("\n提示：当前为预览模式 (dry-run)。添加 --execute 即可将上述订单实际发送至 IB 模拟盘。")
    finally:
        ib_mgr.disconnect()


if __name__ == "__main__":
    main()
