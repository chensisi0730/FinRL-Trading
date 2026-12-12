# StockFormer — RTX 5090 横截面 Transformer 选股流水线

针对本机 **NVIDIA GeForce RTX 5090（32 GB / Blackwell sm_120 / TDP 575 W）** 设计的 GPU 原生标普 500 横截面选股模型：
**PatchTST 时序编码（逐股 64 日）+ 横截面 Transformer（约 500 只股票同日互注意力）+ IC/ListNet 多任务排序损失 + 3 种子集成**。

## 为什么选择横截面 Transformer 而非传统 PPO/A2C

1. **吃满 RTX 5090 Tensor Core**：全量面板张量常驻显存（零 CPU DataLoader 拷贝），单步同时处理 `64 个交易日 × 499 只股票 × 17 个 Patch Token ≈ 54.3 万 Token` 的 bf16 稠密矩阵乘与 Flash/SDPA 注意力。
2. **外生市场下的高信噪比监督**：日频行情为外生过程，传统策略梯度（PPO）靠标量奖励试探估计梯度方差极大；横截面排序每天由约 250–350 只合格成分股同时提供相对强弱监督信号，样本效率高几个数量级。
3. **严格防前视与缓解幸存者偏差**：
   - 每个日期 `t` 仅纳入当日在 `data/sp500_historical_constituents.csv` 中的标普 500 历史成分股（且上市满 252 日）。
   - `t` 日收盘出信号，`t+1` 收盘建仓（1 日执行延迟），预测 `t+1 -> t+22`（21 日主标签）与 `t+1 -> t+6`（5 日辅助标签）的截面秩高斯化收益。
   - 2015–2026 逐年扩展窗口 Walk-Forward，训练/验证/测试之间留出 **22 个交易日隔离带** 防止跨期标签泄漏。

## RTX 5090 实测吞吐与硬件利用率

> 环境：`/home/css/miniconda3/bin/python3`（PyTorch `2.7.0+cu128`，bf16 + TF32 + Flash SDPA + `torch.compile` + fused AdamW）

| 配置 | 稳态吞吐 | Busy GPU 利用率 | 平均 / 峰值功耗 | PyTorch 显存峰值（含桌面总显存） |
|---|---|---|---|---|
| `B=48, d=256, compile=False` | 2.54M tok/s | 98.7% | 469 W / 506 W | 14.08 GiB（30.5 GiB） |
| `B=64, d=256, compile=False` | 2.72M tok/s | 99.9% | 504 W / 523 W | 18.72 GiB（28.6 GiB） |
| **`B=64, d=256, compile=True`（生产默认）** | **3.52–3.59M tok/s** | **100%** | **533 W / 564 W** | **19.69 GiB（30.8 GiB）** |

全周期 12 个滚动年份 × 3 种子 + 最终 3 种子集成（共 **39 个 Transformer 模型**）在 RTX 5090 上约 **39 分钟** 全部训练完毕。

## 样本外回测表现（2015-01 至 2026-12，共 2,999 个交易日，双边扣费 10 bps）

调仓规则：每 5 个交易日调仓一次，等权持有 Top-K，带 `2×K` 排名缓冲（已持仓排名未跌出 `2K` 则继续持有以压低换手），所有基准在完全相同的历史成分股池、调仓频率和费率规则下对比：

| 策略 / 基准 | 总收益 | 年化收益 (CAGR) | 年化波动 | Sharpe | Sortino | 最大回撤 | 日均双边换手 |
|---|---|---|---|---|---|---|---|
| **StockFormer Top-15（扣 10bps）** | — | **25.45%** | 24.42% | **1.05** | **1.36** | -47.23% | 4.94% |
| **StockFormer Top-25（默认，扣 10bps）** | **+911.45%** | **21.46%** | 23.68% | **0.94** | **1.20** | -47.40% | 4.24% |
| **StockFormer Top-40（扣 10bps）** | — | **20.29%** | 22.40% | **0.94** | **1.19** | -44.63% | 3.52% |
| 同规则 12-1 动量 Top-25（扣 10bps） | +462.39% | 15.62% | 26.97% | 0.67 | 0.83 | -38.46% | 2.66% |
| 同池合格成分股等权（0 成本） | +488.63% | 16.06% | 17.69% | 0.93 | 1.13 | -38.31% | — |
| SPY 买入持有（0 成本） | +335.81% | 13.17% | 17.61% | 0.79 | 0.97 | -33.72% | — |

- **复现性（reproducibility）**：默认训练是 `bf16` + `TF32` + `Flash Attention` 反向的原子累加，**不是逐位确定**的，同一命令重跑年化会有约 `±1` 个百分点的波动（2026-12-11 实测重跑为 20.49% / Sharpe 0.91，IC 均值反而 0.0345；数据与成分股口径均未变）。上表数字应理解为区间，需要严格复现请加 `--deterministic --no-compile`（详见 `readme_zh.md` 第十节）。
- **样本外截面预测力**：2015–2026 共 12 个年份中 **11 年测试集 IC 为正**，12 年均值 `+0.0335`（其中 2017 `+0.0637`、2024 `+0.0611`、2025 `+0.0618`、2026 `+0.0496`）。
- **头部单调性**：Top-15（25.45%）> Top-25（21.46%）> Top-40（20.29%）> Top-50（18.80%）> 同池等权（16.06%），表明截面排序 Alpha 在扣除 10bps 交易成本后依然显著且单调。

## 情绪因子消融（sentiment ablation，2015–2026 样本外）

`--sentiment` 四档都用同一套滚动样本外规则（Top25 多头、2×K 缓冲、5 日调仓、10 bps）跑完后对比（每档约 40 分钟 / RTX 5090）：

| 模式 | F+M | 测试集 IC | IC t 值 | CAGR | Sharpe | MaxDD | 换手 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `off`（纯量价基线） | 20+6 | **0.033** | **4.79** | **21.46%** | **0.94** | -47.40% | 4.24% |
| `dsa` | 24+9 | 0.023 | 2.99 | 19.64% | 0.86 | -46.30% | 4.75% |
| `news` | 25+6 | 0.016 | 1.77 | 19.60% | 0.86 | -49.19% | 4.41% |
| `all` | 29+9 | 0.025 | 2.20 | 19.01% | 0.84 | -46.27% | 4.51% |

- **结论：情绪因子对日频截面 alpha 是稀释而非增益**，基线在 Top15/Top25 × 多头/70/30 多空四种口径下全部第一；`dsa` 的个股因子与现有量价特征高度共线，`news` 的日频噪声最大（12 年只有 7 年 IC 为正）。
- 重新生成对比表：`python3 scripts/compare_sentiment_modes.py --top-k 25`（复用各目录 `oos_scores.npy`，秒级）。
- 详细分析、分年差异与复现步骤见 `readme_zh.md` 第五节。

## 常用命令

> 注意：系统默认 `/usr/bin/python3` 未装 PyTorch，请统一使用 `/home/css/miniconda3/bin/python3`。

```bash
PY=/home/css/miniconda3/bin/python3

# 1) 从本地 data/top500_20y_daily 构建 GPU 面板缓存 data/stock_former/panel.npz（约 6 秒）
$PY scripts/run_stockformer.py prepare

# 2) 快速冒烟验证（2 个年份，单种子，约 1 分钟）
$PY scripts/run_stockformer.py walkforward --quick --out-dir src/strategies/output/stock_former_smoke

# 3) RTX 5090 吞吐与显存基准扫描
$PY scripts/run_stockformer.py tune

# 4) 完整 2015–2026 Walk-Forward + 最终集成模型训练 + 最新信号输出
$PY scripts/run_stockformer.py all --compile --out-dir src/strategies/output/runs/$(date +%Y%m%d)_off

# 4b) 严格可复现跑法（关 TF32 与图编译，两次产物 md5 一致；会慢 5%–20%）
$PY scripts/run_stockformer.py all --deterministic --no-compile --out-dir src/strategies/output/runs/$(date +%Y%m%d)_repro

# 5) 仅加载已训练的 final_model.pt 重算最新目标持仓权重
$PY scripts/run_stockformer.py signal --top-k 25

# 6) 在已保存的 OOS 分数上秒级切换组合参数复算（如趋势闸门、费率、Top-K）
$PY scripts/run_stockformer.py rebacktest --top-k 15 --cost-bps 10
$PY scripts/run_stockformer.py rebacktest --trend-gate --gate-exposure 0.5

# 7) 提交调仓计划至 IBKR（默认 dry-run 只预览；模拟盘端口 4002/7497）
$PY scripts/run_stockformer.py execute --dry-run --budget 100000 --ib-port 4002
$PY scripts/run_stockformer.py execute --execute --budget 100000 --ib-port 4002
```

## 产物路径

- `data/stock_former/panel.npz` — 特征与标签面板缓存（`5015 × 499 × 20`）
- `data/stock_former/weights_latest.json` — 最新交易日目标权重与前 40 名截面得分
- `src/strategies/output/stock_former/final_model.pt` — 最终 3 种子集成模型权重
- `src/strategies/output/stock_former/fold_ic.csv` — 各年度验证集 / 测试集 IC 与 ICIR（`val_ic` 为单种子早停口径，`val_ic_ens` 为集成分数口径，与 `test_ic` 可比）
- `src/strategies/output/stock_former/run_manifest.json` — 运行快照：git 哈希（含 `-dirty`）、`deterministic` / `compile` 开关、GPU 与 torch 版本、面板形状与起止日期、完整 `config`、各阶段指标
- `src/strategies/output/stock_former/history/<YYYYmmdd_HHMMSS>/` — 覆盖前自动备份的上一版产物（防"重跑覆盖掉已验证模型"）
- `src/strategies/output/stock_former/oos_metrics.csv` / `oos_yearly.csv` / `oos_equity.png` — 样本外绩效表、分年收益与净值回撤图
- `src/strategies/output/stock_former/gpu_tune_benchmark.csv` — RTX 5090 吞吐调优实测表
