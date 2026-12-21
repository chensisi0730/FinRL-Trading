# rl_portfolio — GPU 组合分配流水线

GPU 原生（RTX 5090 / CUDA 12.8 / bf16）的 ETF 组合分配系统：
**趋势闸门 × 12 个月动量 Top-K**，可选神经网络残差；支持滚动样本外回测与 IBKR 自动调仓。

## 设计（为什么不是"纯端到端 DRL"）

在本仓库的 ETF 池（2010 起、20 只长历史 ETF）上实测：

| 方案 | 样本外 CAGR | Sharpe | 最大回撤 |
|---|---|---|---|
| SPY 买入持有 | 14.2% | 0.78 | -33.7% |
| QQQ 买入持有 | 19.3% | 0.85 | -35.1% |
| 纯端到端 NN（Sharpe/对数增长目标） | 4–13% | 0.2–0.8 | -30%~-16% |
| **本系统：趋势闸门 + 12M 动量 Top-2** | **12.4–13.0%** | **0.79–0.82** | **-15.8%** |

结论：日频 ETF 上，端到端策略容易被噪声/换手成本吞掉；**结构化先验（趋势 + 动量）** 的样本外表现最稳。
因此本项目把先验固化为网络结构的一部分，并保留可学习的闸门/残差开关，而不是让网络从零学起。

网络结构（`model.py`）：

1. 每资产时序卷积编码器（共享权重）
2. 跨资产 Transformer 注意力（相对强弱）
3. **冻结的 12 个月动量锚点**（`trend_skip`，权重 `[0,0,0,0,0,1]`，对应未裁剪的 z(ret252)）
4. **Top-K 稀疏 softmax**（`top_k=2`，`temp=0.3`）
5. **趋势闸门**：SPY **且** QQQ 同时站上 MA200 才持有风险资产（`use_learned_gate=False` 时为纯规则；打开后为规则×学习闸门的 0.9–1.0 叠加）
6. 权重 EMA 平滑（`smooth=0.3`）压低换手

## 命令

```bash
# 1) 下载数据（20 只 ETF，2010 至今；Yahoo 429 时自动经 r.jina.ai 回退）
python3 scripts/run_rl_portfolio.py download --proxy http://127.0.0.1:7890

# 2) 滚动样本外训练（2018–2025 逐年扩展窗口）+ 最终模型 + 最新信号
python3 scripts/run_rl_portfolio.py train --epochs 60 --batch-size 1024 \
        --objective log_growth --smooth 0.3 --top-k 2

# 3) 复用已保存结果按不同费率复算
python3 scripts/run_rl_portfolio.py backtest --cost-bps 5

# 4) 只重算最新信号（加载 final_model.pt，不训练）
python3 scripts/run_rl_portfolio.py signal --smooth 0.3

# 5) 提交到 IBKR（默认 dry-run，只预览）
python3 scripts/run_rl_portfolio.py execute --dry-run --budget 100000 --ib-port 4002
# 实际下单（模拟盘）
python3 scripts/run_rl_portfolio.py execute --execute --budget 100000 --ib-port 4002
# 实盘账户需要显式确认
python3 scripts/run_rl_portfolio.py execute --execute --allow-live --ib-port 4001 --budget 20000
```

参数：`--objective log_growth|sharpe|utility`、`--top-k`、`--smooth`、`--cost-bps`、`--epochs`、`--hidden`、`--compile`、`--quick`。

### 个股 20 年日线模式（`--stocks`）

默认用 20 只 ETF（2010 至今）。加 `--stocks` 切换为 **499 只个股 20 年日线**（`data/top500_20y_daily/top500_combined_20y_daily.csv`，2006-12-11 ~ 至今），并叠加 `data/sp500_historical_constituents.csv` 历史成分股过滤（防生存者偏差：股票只能在其真实处于标普 500 期间被选入）。

```bash
# 个股 20 年日线训练（默认 Top-25、batch 64、输出到 rl_portfolio_stocks/）
python3 scripts/run_rl_portfolio.py train --stocks --epochs 60 --objective log_growth --smooth 0.3 --top-k 25
```

- 个股池无 SPY/QQQ：`beta/corr` 基准改用**等权市场收益**；趋势闸门所需的市场状态（SPY/QQQ vs MA200）从 `data/rl_portfolio/prices.parquet` 单独读取（2010 前为 NaN，退化为 risk-off）。
- `eligible` 掩码（有价格 + 满 252 日历史 + 标普 500 在册）每日传入模型，Top-K 选择时把非 eligible 股票分数置 `-inf`。
- 个股池 499 只比 ETF 池大 25 倍，`[B×N, H, T]` 中间激活很大，默认 `batch_size=64`（ETF 模式仍 1024）；`--top-k` 默认 25（ETF 模式默认 2）。
- 输出目录 `src/strategies/output/rl_portfolio_stocks/`（不覆盖 ETF 版 `rl_portfolio/`）。

实测（8 折 2018–2025，扣 10bps）：**CAGR 26.37% / Sharpe 0.80 / MaxDD -43.52%**，对照 SPY 14.17%/-33.72%、QQQ 19.25%/-35.12%、等权个股 10.06%/-23.86%。个股版年化约为 ETF 版（12.41%）两倍，但最大回撤也深约 2.8 倍（个股波动远大于 ETF）。

## 输出

- `data/rl_portfolio/prices.parquet` — 行情缓存
- `data/rl_portfolio/weights_latest.json` — 最新目标权重（含 cash）
- `src/strategies/output/rl_portfolio/oos_metrics.csv` / `oos_returns.csv` / `oos_equity.png` — 样本外报告
- `src/strategies/output/rl_portfolio/final_model.pt` — 最终模型（state_dict + 配置）

## 重要说明

- **不保证收益**。样本外区间包含 2018Q4、2020 熔断、2022 熊市；换手成本按 10bps（保守）或 5bps（接近 IBKR 实际）计。
- 当前 2026-12-08 信号为 **100% 现金**：SPY(724.36) 与 QQQ(649.73) 均低于 MA200(732.84/684.77)，触发 risk-off。
- `execute` 默认只预览；非 paper 端口（4001/7496）必须加 `--allow-live`。IB 端口：Gateway 模拟 4002、TWS 模拟 7497、实盘分别为 4001/7496。
- 数据源：直连 Yahoo 被 429 限流时自动走 `r.jina.ai` 转发；代理可用 `--proxy` 指定。
