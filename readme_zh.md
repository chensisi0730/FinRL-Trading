# FinRL-Trading 中文操作与日常管理指南

本文档汇总了本项目 **四大市场（标普 500、纳斯达克、纽交所、道琼斯）前 20 市值股票 10 年日线/小时线数据管理、历史回测、IB（Interactive Brokers）模拟盘接入及全自动定期买卖系统** 的日常管理命令与说明。

---

## 一、IB 全自动定期买卖日常管理命令

核心守护脚本：`scripts/ib_auto_trader.py`  
默认连接本地 **IB Gateway 模拟盘端口 `4002`**（若使用 TWS 模拟盘，可加 `--ib-port 7497`）。

### 1. 查看系统与账户实时状态（最常用）
一键查看后台守护进程运行状态、策略托管股票账本、IB 模拟盘实时净值/购买力、当前持仓与未成交挂单：
```bash
/Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py status
```

### 2. 查看自动交易实时运行日志
```bash
tail -f logs/ib_auto_trader.log
```

### 3. 启动后台全自动定期买卖守护进程
默认配置：每个美股交易日开盘后 5 分钟（**美东时间 `09:35`**，自动适配冬令时/夏令时），自动增量同步最新 `1h` K 线 $\rightarrow$ 重算 `SP500 Top-10` 动量权重 $\rightarrow$ 自动市价卖出淘汰股、买入新晋股（分配预算 `\$100,000`）：
```bash
/Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start \
  --cadence daily \
  --market sp500 \
  --timeframe 1h \
  --top-n 10 \
  --budget 100000 \
  --order-type market \
  --ib-port 4002
```

**常用参数切换示例：**
- **按周调仓（`weekly`）+ 纳斯达克标的池（`nasdaq`）**：
  ```bash
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py stop
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start --cadence weekly --market nasdaq --timeframe 1h --budget 100000
  ```
- **按小时调仓（`hourly`，盘中每小时自动检查）**：
  ```bash
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py stop
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start --cadence hourly --market sp500 --timeframe 1h --budget 100000
  ```
- **改用限价单（`limit`）并调整最小微调过滤阈值为 `\$500`**：
  ```bash
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start --cadence daily --order-type limit --min-trade-value 500
  ```

### 4. 停止后台自动买卖守护进程
```bash
/Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py stop
```

### 5. 手动立即触发一次完整自动买卖闭环
- 仅在美股开盘时段内执行：
  ```bash
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py run-once
  ```
- 盘前/休市时段强制立即更新行情并挂开盘单（`--force`）：
  ```bash
  /Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py run-once --force --market sp500 --timeframe 1h --budget 100000 --order-type market
  ```

### 6. macOS 开机自启管理（可选 `launchd`）
需确保本地 IB Gateway 已开启并登录模拟盘：
```bash
# 安装并启动开机自启服务
cp scripts/com.finrl.ib_auto_trader.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.finrl.ib_auto_trader.plist

# 卸载开机自启服务
launchctl unload ~/Library/LaunchAgents/com.finrl.ib_auto_trader.plist
```

---

## 二、10 年历史回测与手动模拟盘调仓命令

核心回测与手动调仓脚本：`scripts/run_top20_backtest_and_ib_paper.py`

### 1. 一键运行四大市场 × 双周期（10 年日线 `1d` + 10 年小时线 `1h`）全量回测（仅预览，不下单）
```bash
/Users/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py \
  --market all \
  --timeframe both \
  --trade-market sp500 \
  --trade-timeframe 1h \
  --budget 100000
```

### 2. 指定单一市场回测并实际提交调仓订单至 IB 模拟盘
```bash
# 预览调仓计划（dry-run，不实际下单）
/Users/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py \
  --market nasdaq --timeframe 1d --trade-market nasdaq --trade-timeframe 1d --budget 100000

# 确认无误后加 --execute 实际向 IB 模拟盘提交订单
/Users/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py \
  --market nasdaq --timeframe 1d --trade-market nasdaq --trade-timeframe 1d --budget 100000 --order-type market --execute
```

### 3. 单独查看 IB 账户挂单或一键撤销全部未成交挂单
```bash
# 仅查询 IB 模拟盘账户净值、持仓与活动挂单
/Users/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --status-only

# 一键撤销 IB 模拟盘所有未成交活动挂单
/Users/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --cancel-all
```

---

## 三、数据下载与历史补齐命令

1. **下载/更新四大市场（NASDAQ、NYSE、DJIA、S&P 500）前 20 市值股票 10 年日线数据（`1d`）**
   ```bash
   /Users/css/miniconda3/bin/python3 scripts/download_top20_marketcap_10y.py
   ```
2. **下载最近 730 天 1 小时线数据（Yahoo Finance 免费接口）**
   ```bash
   /Users/css/miniconda3/bin/python3 scripts/download_top20_marketcap_1h.py
   ```
3. **通过本地 IB Gateway 补齐完整 10 年 1 小时线历史数据（`1h`）**
   ```bash
   /Users/css/miniconda3/bin/python3 scripts/backfill_1h_from_ib.py
   ```

---

## 四、目录结构与安全机制说明

### 核心文件与数据路径
| 路径 | 说明 |
| :--- | :--- |
| `src/trading/ib_manager.py` | IB TWS / IB Gateway 交易管理适配器（兼容 `TradeExecutor`） |
| `scripts/ib_auto_trader.py` | 全自动定期增量行情同步与买卖轮动守护进程 |
| `scripts/run_top20_backtest_and_ib_paper.py` | 四大市场日线/小时线 10 年回测与手动调仓工具 |
| `scripts/sync_to_server.sh` | 一键 rsync 同步本仓库到 `dmin@172.16.200.184:/home/dmin/gen-ego-world/ib/FinRL-Trading/data`（默认排除 `data/`、`.env`、日志；`--only <路径>` 可只传指定项） |
| `data/top20_10y/` | 四大市场前 20 市值股票 10 年日线数据及元数据 `metadata_top20_summary.csv` |
| `data/top20_1h/` | 四大市场前 20 市值股票 10 年 1 小时线数据 |
| `data/backtest_ib_summary/` | 10 年回测绩效总表 `backtest_1d_1h_summary.csv` 与各市场净值曲线 |
| `data/ib_auto_trader_state.json` | 自动交易器持久化账本（托管股票池、上次调仓周期与历史记录） |
| `logs/ib_auto_trader.log` | 自动交易守护进程运行日志 |
| `logs/orders/` | 每次调仓下单的详细 JSON 审计日志 |

### 自动化交易安全保护机制
1. **原有独立持仓隔离**：自动交易器通过 `data/ib_auto_trader_state.json` 严格记录由本策略建仓托管的股票集合（`managed_symbols`）。账户中原有的非本策略持仓会被标记为 `[原有独立持仓]`，轮动调仓时**绝不会被误卖**。
2. **独立资金预算控制**：默认仅按 `--budget`（如 `\$100,000`）计算策略目标股数，不会动用整个账户全部购买力满仓加杠杆。
3. **防重复下单与旧单清理**：同一周期（`daily` / `weekly` / `hourly`）仅触发一次调仓，且每次下单前会自动精准清理策略池内的残留未成交旧挂单。
4. **微调摩擦过滤**：对于仍在目标持仓池内、且仓位偏差金额小于 `--min-trade-value`（默认 `\$300`）的股票，自动跳过微调，减少无谓碎股交易手续费与滑点。

---

## 五、StockFormer 情绪因子开关（`--sentiment`，情绪模式）使用方法

StockFormer（本项目横截面选股变换器神经网络）内置一个**情绪因子消融开关（ablation switch，即"逐项增删特征、对比看效果"的对照实验开关）**：`--sentiment`。

**这个开关不只是推理时用**：`prepare`（构建面板）、`walkforward`（滚动样本外训练与回测）、`train`（训练最终模型）、`all`（全流程）、`signal`（推理出最新选股信号）**全都会读取它**，但训练/回测阶段与推理阶段的注意事项并不相同。

> 实现原理：面板缓存 `data/stock_former/panel.npz` 只构建一次，开关在**读入面板之后于内存中筛选/拼接特征列**（`src/stock_former/data.py` 的 `apply_sentiment_switch`）。因此在四种模式之间来回切换**不需要重建面板**，可秒级对比。

### 1. 四档情绪模式与输入维度对照

| 模式 | 股票时序特征 `F` | 市场特征 `M` | 新增内容 |
| :--- | :---: | :---: | :--- |
| `off`（关闭） | 20 | 6 | **纯量价基线（baseline，基准模型）** |
| `dsa`（DSA 情绪） | 24 | 9 | +4 只个股量价情绪因子 +3 大盘"红绿灯"因子（Market Light，市场温度计） |
| `news`（新闻情绪） | 25 | 6 | +5 只 LLM（大语言模型）新闻情绪因子 |
| `all`（全量） | 29 | 9 | +5 新闻情绪 +4 DSA 个股情绪 +3 大盘情绪 |

- `dsa` 的 4 只个股因子：`dsa_bias_ma5`（5 日均线乖离率，防追高）、`dsa_ma_alignment`（均线多空排列）、`dsa_vol_sentiment`（量价情绪）、`dsa_profit_chip60`（60 日获利盘占比，筹码结构）。
- `dsa`/`all` 的 3 只大盘因子：`dsa_mkt_light`（大盘红绿灯评分）、`dsa_mkt_breadth`（涨跌家数宽度）、`dsa_mkt_extreme`（涨跌极端度）。
- `news` 的 5 只新闻因子：`news_sent_ema5`（新闻情绪 5 日指数均线）、`news_sent_mom`（新闻情绪动量）、`news_vol_z`（新闻热度 Z 分数，标准化热度）、`news_tail_neg5`（尾部负面情绪）、`news_coverage20`（20 日新闻覆盖度）。

### 2. 做消融对比（训练 + 回测阶段）

此阶段的目的是**训练并验证不同特征组合的效果**。`--sentiment` 决定喂给神经网络的输入维度，**务必配合不同的 `--out-dir`（输出目录）隔离产物**，否则后跑的模式会覆盖先跑的模型与绩效表：

```bash
PY=/home/css/miniconda3/bin/python3   # 本机路径；macOS 上请改成 /Users/css/miniconda3/bin/python3

# ① 纯量价基线（20+6）
$PY scripts/run_stockformer.py walkforward --sentiment off  --out-dir src/strategies/output/stock_former

# ② DSA 情绪增强（24+9）
$PY scripts/run_stockformer.py walkforward --sentiment dsa  --out-dir src/strategies/output/stock_former_dsa

# ③ 新闻情绪增强（25+6）
$PY scripts/run_stockformer.py walkforward --sentiment news --out-dir src/strategies/output/stock_former_news

# ④ 全量情绪（29+9）
$PY scripts/run_stockformer.py walkforward --sentiment all  --out-dir src/strategies/output/stock_former_all
```

训练最终集成模型（或直接用 `all` 一次跑完"滚动回测 + 最终集成 + 最新信号"）：

```bash
# 只训练最终 3 种子集成模型（训练结束会自动顺带输出一份最新信号）
$PY scripts/run_stockformer.py train --sentiment dsa --compile --out-dir src/strategies/output/stock_former_dsa

# 全流程（推荐：滚动样本外回测 + 最终集成训练 + 最新信号）
$PY scripts/run_stockformer.py all --sentiment dsa --compile --out-dir src/strategies/output/stock_former_dsa
```

查看本次实际生效的维度（关键自检点，日志第一行会打印）：

```
Panel: D=... N=499 F=24 M=9 sentiment=dsa avg_elig=...
```

- `F=20 M=6` 对应 `off`；`F=24 M=9` 对应 `dsa`；`F=25 M=6` 对应 `news`；`F=29 M=9` 对应 `all`。
- **如果传了 `--sentiment dsa` 但日志仍显示 `F=20 M=6`**，说明情绪特征文件缺失，见下方第 4 小节。

### 3. 做模型推理（`signal`，生成最新选股信号）

推理同样支持 `--sentiment`，**但要求输入维度 ≥ 模型训练时的维度**。最稳妥的做法是**训练与推理完全一致**：

```bash
# 推理纯量价基线模型（默认目录 src/strategies/output/stock_former，需要 F=20, M=6）
$PY scripts/run_stockformer.py signal --sentiment off

# 推理情绪增强模型（src/strategies/output/stock_former_dsa，需要 F=24, M=9）
$PY scripts/run_stockformer.py signal --sentiment dsa --out-dir src/strategies/output/stock_former_dsa

# 新闻情绪模型（需要 F=25, M=6）
$PY scripts/run_stockformer.py signal --sentiment news --out-dir src/strategies/output/stock_former_news

# 全量情绪模型（需要 F=29, M=9）
$PY scripts/run_stockformer.py signal --sentiment all --out-dir src/strategies/output/stock_former_all
```

**向下兼容（backward compatible）规则**（见 `src/stock_former/model.py` 的 `forward`）：

- `if x.shape[-1] > self.n_features: x = x[..., :self.n_features]` —— 特征比模型多时**自动截断多余列**。所以 20 维基线模型遇到 `--sentiment dsa` 也能跑（多出来的 4+3 维被裁掉，结果与 `off` 等价）。
- 反过来不成立：用 `--sentiment off`（只有 20 维）去推理 24 维的情绪模型，会因缺少 4 维特征在 `embed`（`nn.Linear` 输入层）形状不匹配处**直接报错**。
- 一句话铁律：**推理维度 ≥ 训练维度；宁可多传，不可少传；对齐一致最安全。**

### 4. 前置依赖：`news`/`all` 模式需要新闻特征文件

`dsa` / `news` / `all` 模式依赖 `data/stock_former/news_features.npz`，由 `scripts/build_news_sentiment_features.py` 生成：

```bash
# 采集并打分最近 30 天新闻（针对最新候选池），会调用本地 qwen3.8 模型
$PY scripts/build_news_sentiment_features.py --from-weights --days 30

# 复用本地 SQLite 缓存离线重建 GPU 特征张量（不发网络请求、不重复打分）
$PY scripts/build_news_sentiment_features.py --skip-fetch --skip-score
```

**注意**：该文件缺失时程序**不会报错退出**，只会打印 `warning: ... news_features.npz not found ...` 并"只用已有通道"，此时 `dsa` 实际退化成 `20+6`、`all` 退化成 `20+6`，但日志里的 `sentiment=` 仍显示 `dsa`/`all`——**等于白做消融实验，务必用 `F`/`M` 数值核对**。

### 5. 其他等价写法与优先级

| 参数 / 环境变量 | 作用 |
| :--- | :--- |
| `--sentiment off\|dsa\|news\|all` | 推荐写法，一次性指定模式 |
| `--with-sentiment` | 开启情绪因子，模式取 `.env` 里的 `SF_SENTIMENT_MODE`（默认 `dsa`） |
| `--no-sentiment` | 强制关闭，等价 `--sentiment off` |
| `--with-news` | 等价 `--sentiment all` |
| `SF_USE_SENTIMENT_FACTORS` / `SF_SENTIMENT_MODE`（`.env`） | 全局默认开关；**命令行参数优先级更高**，会覆盖 `.env` |

### 6. 一键生成四模式对比表（`scripts/compare_sentiment_modes.py`）

四档模式各跑完 `walkforward` 后，用这个脚本把它们放在**同一把尺子**下比较：它不重新训练，只读各目录已保存的样本外打分 `oos_scores.npy`，再按完全相同的组合规则（Top-K、`2×K` 排名缓冲、5 日调仓、10 bps 双边费用、可选 70/30 多空）重算绩效，几秒出结果：

```bash
# 默认对比 off / dsa / news / all 四个标准目录，Top25 多头
$PY scripts/compare_sentiment_modes.py --top-k 25

# Top15 多头 + 70/30 多空（空头比例硬顶 30%）
$PY scripts/compare_sentiment_modes.py --top-k 15 --short-ratio 0.3

# 只比其中两档 / 自定义目录
$PY scripts/compare_sentiment_modes.py --dir off=src/strategies/output/stock_former \
    --dir dsa=src/strategies/output/stock_former_dsa
```

输出列包含：**截面预测力**（`IC_mean` 年均测试集 IC（信息系数，衡量排序能力）、`IC_t` 显著性 t 值、`IC_pos_years` IC 为正的年份数、`ICIR`（IC 信息比，衡量稳定性））与**组合绩效**（`CAGR` 年化、`Sharpe`、`Sortino`、`MaxDD` 最大回撤、`Calmar`、`WinRate` 胜率、`Turnover` 日均换手），同时存一份 CSV 到 `data/stock_former/sentiment_ablation.csv`（各缩写释义见文末附录）。

### 7. 四档模式消融实测结果（2015–2026 样本外，扣 10 bps）

> 表内缩写（IC、ICIR、CAGR、Sharpe、Sortino、Calmar、MaxDD、bps 等）见文末「附录：术语与缩写对照（Glossary）」。

四档各跑一遍 `all`（滚动样本外 + 最终 3 种子集成），RTX 5090 每档约 40 分钟。对比口径完全一致：历史成分股池、`2×K` 排名缓冲、5 日调仓、双边 10 bps。

**Top25 多头（默认组合口径）**

| 模式 | 维度 | 年均测试集 IC | IC t 值 | IC 为正年份 | CAGR（年化） | Sharpe | MaxDD（最大回撤） | 日均换手 | 总收益 |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`off`（基线）** | 20+6 | **0.033** | **4.79** | **11/12** | **21.46%** | **0.94** | -47.40% | 4.24% | **+911.45%** |
| `dsa` | 24+9 | 0.023 | 2.99 | 10/12 | 19.64% | 0.86 | -46.30% | 4.75% | +744.87% |
| `news` | 25+6 | 0.016 | 1.77 | 7/12 | 19.60% | 0.86 | -49.19% | 4.41% | +741.93% |
| `all` | 29+9 | 0.025 | 2.20 | 9/12 | 19.01% | 0.84 | -46.27% | 4.51% | +693.14% |

**换 Top-K 与多空口径的稳健性检查**（CAGR / Sharpe / MaxDD）

| 模式 | Top15 多头 | Top25 多空 70/30 | Top15 多空 70/30 |
| :--- | :--- | :--- | :--- |
| `off`（基线） | **25.45% / 1.05 / -47.23%** | **12.17% / 0.84 / -27.63%** | **14.78% / 0.96 / -27.43%** |
| `dsa` | 18.98% / 0.80 / -49.77% | 9.75% / 0.68 / -26.46% | 9.47% / 0.63 / -29.24% |
| `news` | 20.04% / 0.85 / -52.94% | 7.08% / 0.51 / -34.20% | 7.41% / 0.51 / -37.48% |
| `all` | 19.31% / 0.82 / -43.81% | 8.24% / 0.59 / -28.49% | 8.48% / 0.58 / -26.57% |

**分年 IC 的差异主要来自 2023 年**（也是情绪档掉队的核心原因）：

| 年份 | `off` | `dsa` | `news` | `all` |
| :--- | ---: | ---: | ---: | ---: |
| 2023 分年 IC | +0.027 | -0.015 | -0.034 | -0.031 |
| 2023 分年收益 | +22.1% | +9.3% | +2.9% | +12.9% |

**结论**

1. **纯量价基线仍然最强**：`off` 在 IC（0.033，t 值 4.79）、年化、Sharpe、换手（4.24% 最低，摩擦成本最小）四项同时占优，四种组合口径（Top15/Top25 × 多头/70/30 多空）全部第一。
2. **情绪因子是"稀释"而非"增益"**：加入后 IC 从 0.033 降到 0.016–0.025，Sharpe 从 0.94 降到 0.84–0.86，且换手普遍上升 0.2–0.5 个百分点（因子更新更快，触发更多调仓）。
3. **`dsa` 的四只个股因子与现有量价特征严重共线**（5 日均线乖离、均线排列、量价情绪、获利盘占比，本质都是价格与成交量的再变换），网络已有动量和波动特征，边际信息几乎为零。
4. **`news` 的新闻情绪日频噪声最大**：IC 仅 1.77 的 t 值、只有 7/12 年为正，主要败在 2020、2023、2025 三年；新闻覆盖度不均（`news_coverage20`）导致截面可比性差。
5. **`all` 没有出现"1+1>2"**：把两类情绪因子叠加只换回一点回撤改善（Top15 的 MaxDD 从 -47.23% 收窄到 -43.81%），代价是年化少 6 个百分点。

**实践建议**：生产默认继续用 `--sentiment off`（即默认目录 `src/strategies/output/stock_former`）；情绪档模型保留作**风控旁路**用途（例如 `all` 档回撤略小，可在高波动期做组合层权重混合），不建议直接替换主模型。

复现命令：

```bash
$PY scripts/compare_sentiment_modes.py --top-k 25
$PY scripts/compare_sentiment_modes.py --top-k 15
$PY scripts/compare_sentiment_modes.py --top-k 25 --short-ratio 0.3
```

### 8. 一句话总结

- **比效果（训练 + 回测）**：`walkforward --sentiment <模式> --out-dir <不同输出目录>`
- **出信号（推理）**：`signal --sentiment <与该模型训练时一致的模式> --out-dir <对应模型目录>`
- **结果核对**：看日志首行 `F=`/`M=` 数值，以及 `data/stock_former/weights_latest.json` 里的 `sentiment_mode` / `n_features` / `n_market` 字段（该文件每次推理都会**覆盖写入**，只反映最近一次运行；各模式的模型与绩效表则分别保存在各自的 `--out-dir` 下）。

---

## 六、三台主机硬件档位与 10B+（百亿参数）模型一键切换（`--hw`）

系统内置跨主机硬件档位开关 `--hw`（也可在 `.env` 中设置 `SF_HW_PROFILE=auto`），方便在 **`RTX 5090 32G`、`PRO 5000 72G`、`4 卡 H100 80G（320G 总显存）`** 三台电脑间无缝切换模型规模：

### 1. 日线（`1d`）与 1 小时线（`1h`）各档位模型规模对照

> 档位表中的 `DataParallel`（数据并行）、`FSDP FULL_SHARD`（完全分片数据并行）、`torchrun`（多进程启动器）、梯度检查点、梯度累积等缩写，见文末「附录：术语与缩写对照（Glossary）」。

| 档位参数 (`--hw`) | 适用电脑 | 日线 (`1d`) 参数量 | 小时线 (`1h`) 参数量 | 并行与显存优化机制 |
| :--- | :--- | :---: | :---: | :--- |
| `5090` | `RTX 5090` 32G（单卡） | `4.05M` (`d=256, 3+2层`) | `12.65M` (`d=384, 4+3层`) | 单卡 + `torch.compile`（图编译加速） |
| `pro5000` | `PRO 5000` 72G（单卡） | `12.62M` (`d=384, 4+3层`) | `85.81M` (`d=768, 8+4层`) | 单卡大窗口 + `torch.compile` |
| `h100x4` | 4 卡 `H100` 80G（320G） | `31.86M` (`d=512, 6+4层`) | `202.81M` (`d=1024, 12+4层`) | 单命令 `DataParallel`（4卡数据并行） |
| `h100x4_1b` | 4 卡 `H100` 80G（320G） | `1.21B`（12.1 亿参数） | `1.21B` (`d=2048, 20+4层`) | `torchrun` + `FSDP FULL_SHARD` + 梯度检查点 |
| `h100x4_10b` | 4 卡 `H100` 80G（320G） | `10.09B`（100.9 亿参数） | `10.09B` (`d=4096, 44+6层`) | `torchrun` + `FSDP FULL_SHARD` + 梯度累积 `2×8` |
| `auto` | 自动探测当前主机显卡 | 自动匹配 | 自动匹配 | 按可见卡数与单卡显存自动选择甜区档位 |

---

## 七、StockFormer 1 小时线（`1h`）高频训练与多空交易流水线

核心入口：`scripts/run_stockformer_1h.py`（底层由低耦合模块 `src/stock_former/data_1h.py` 与 `src/stock_former/distributed.py` 驱动）。

- **跨数据源时间戳自动对齐**：自动合并 `data/top500_20y_1h/tickers/*_1h.csv`（或汇总表 `top500_combined_1h_20y.csv`），将 `IBKR`（盈透证券整点 `15:00 UTC`）与 `Yahoo Finance`（雅虎财经半点 `15:30 UTC`）统一映射为美东常规交易时段（`09:30 ~ 15:30 ET`）每天 **7 根标准小时 K 线**，并以 `patch=7`（即每 1 个词元完整编码 1 个交易日的日内 7 小时轨迹）送入神经网络。

### 1. 构建 1 小时线面板（新下载完 `data/top500_20y_1h/` 后执行一次）
```bash
PY=/home/css/miniconda3/bin/python3

# 自动并发读取 data/top500_20y_1h/tickers/*_1h.csv，生成 data/stock_former_1h/panel_1h.npz
$PY scripts/run_stockformer_1h.py prepare
```

### 2. 在三台不同电脑上启动小时线模型训练
```bash
# ① 在 RTX 5090 (32G) 或 PRO 5000 (72G) 上自动识别显卡做滚动回测 + 最终模型训练
/home/css/miniconda3/bin/python3 scripts/run_stockformer_1h.py all --hw auto --sentiment dsa \
  --batch-dates 24 \
  --grad-accum 2 \
  --checkpointing
  
# ② 在 4 卡 H100 (80G×4) 上单命令启动 202.8M 模型 4 卡并行训练
$PY scripts/run_stockformer_1h.py all --hw h100x4 --sentiment dsa --out-dir src/strategies/output/sf_1h_h100

# ③ 在 4 卡 H100 (320G 总显存) 上用 FSDP（完全分片数据并行）训练 1.21B 或 10.09B（超百亿参数）大模型
torchrun --nproc_per_node=4 scripts/run_stockformer_1h.py train --hw h100x4_1b --sentiment dsa --out-dir src/strategies/output/sf_1h_1b
torchrun --nproc_per_node=4 scripts/run_stockformer_1h.py train --hw h100x4_10b --sentiment dsa --out-dir src/strategies/output/sf_1h_10b
```

### 3. 小时线多空信号推理与 IBKR（盈透证券）模拟盘执行（做空硬上限 3 成）
```bash
# 生成 7 成做多 + 3 成做空（空头比例硬封顶 30%）的小时线最新权重
$PY scripts/run_stockformer_1h.py signal --sentiment dsa --short-ratio 0.30 --short-k 6

# 联动盘前大模型重大利空排雷 + IB 模拟盘（端口 4002）预览调仓单
$PY scripts/run_stockformer_1h.py execute --pretrade-veto --allow-short --short-ratio 0.30 --dry-run --budget 100000 --ib-port 4002
```

---

## 八、实盘下单前大模型重大利空排雷与多空风控（`scripts/run_pretrade_risk_filter.py`）

在向 `IBKR`（盈透证券）提交调仓订单前，可通过本地 `qwen3.8` 大模型实时抓取并审查目标持仓近 `72` 小时新闻、散户社区舆情及 `DSA` 大盘红绿灯指标：

```bash
# 审查最新目标持仓：自动剔除重大实质利空股并顺位安全递补，构建 70% 多头 + 30% 空头组合
$PY scripts/run_pretrade_risk_filter.py --allow-short --short-ratio 0.30 --short-k 6

# 可选叠加：大盘红灯（<40分）自动降仓保护 + 5日均线乖离率超 10% 防追高拦截
$PY scripts/run_pretrade_risk_filter.py --allow-short --short-ratio 0.30 --dsa-light-gate --dsa-no-chase-bias 10.0
```
审查结果与四维信号归因报告默认落盘至 `data/stock_former/weights_vetoed_latest.json` 与 `data/stock_former/pretrade_veto_report.json`。

---

## 附录：术语与缩写对照（Glossary）

### 1. 数据划分与统计检验

| 术语 | 中文释义 |
| :--- | :--- |
| **Walk-forward（滚动样本外）** | 按年份逐年向前推进：每年只用该年之前的数据训练、在该年做样本外测试，模拟"当时真实能做出来的模型" |
| **Fold（折）** | 滚动验证中的单个年份切片，本项目 2015–2026 共 12 折 |
| **Train / Validation / Test（训练 / 验证 / 测试集）** | 训练集拟合权重；验证集做早停（挑最优轮次）；测试集只评分、绝不参与训练 |
| **Expanding window（扩张窗口）** | 训练窗口起点固定、终点逐年后移（数据越用越多），区别于固定长度的滑动窗口 |
| **Gap（隔离带）** | 训练/验证/测试之间空出的 22 个交易日，防止标签跨越边界造成信息泄漏 |
| **Look-ahead bias（前视偏差）** | 不小心用到未来才可得的信息，会让回测虚高 |
| **Survivorship bias（幸存者偏差）** | 只用"今天仍存活的股票"回测历史，系统性高估收益 |
| **Point-in-time（时点成分）** | 用"当日真实"的指数成分股名单，而非今天的名单 |
| **Horizon（预测期）** | 预测的持有期长度，本项目主标签 21 个交易日、辅助标签 5 个交易日 |
| **Rank-gauss（秩高斯化）** | 把当日个股收益按排名换算成正态分布分数，剔除尺度与极端值影响，只保留截面相对强弱 |
| **IC（Information Coefficient，信息系数）** | 预测打分与真实收益的截面相关系数，衡量"排序能力"，0.03 以上在日频已属可观 |
| **ICIR（IC Information Ratio）** | 日均 IC ÷ IC 波动率，衡量排序能力的稳定性（类似 Sharpe 的思想） |
| **t 值（t-statistic）** | 均值除以标准误，粗略判断 IC 是否显著不为 0（>2 通常认为显著） |
| **OOS（Out-of-Sample，样本外）** | 训练时从未见过的数据上的表现，是唯一可信的绩效来源 |
| **Ablation（消融实验）** | 逐项增删某个特征或模块，对比看它到底有没有贡献 |
| **Baseline（基线）** | 不含待测改动的对照模型，本项目为纯量价 20+6 维 |
| **Collinearity（共线性）** | 新特征与已有特征高度相关，导致边际信息几乎为零 |

### 2. 模型与训练

| 术语 | 中文释义 |
| :--- | :--- |
| **Transformer（变换器）** | 以自注意力（self-attention）为核心的神经网络结构 |
| **Cross-sectional（横截面）** | 同一天把所有股票放在一起比较（而非只看单只股票的时间序列） |
| **Patch / PatchTST（时间片）** | 把连续若干根 K 线拼成一个"词元"，缩短序列长度、提高计算效率 |
| **Token / 词元** | 网络的最小输入单元；本项目 1 个词元 = `patch` 根 K 线的拼接 |
| **d_model（隐层维度）** | 网络内部特征向量宽度，决定模型容量（`d=256` 即 256 维） |
| **层数 `t_layers` / `x_layers`** | 时序编码层数 / 横截面注意力层数 |
| **Head（注意力头）** | 多头注意力中的并行子空间数量 |
| **Epoch（轮次）** | 把训练集完整过一遍算一个 epoch |
| **Batch（批次）** | 一次前向/反向处理的样本量；本项目按"交易日"计（`batch_dates=64` 即一次 64 天 × 全池股票） |
| **Seed（随机种子）** | 固定随机数生成器以保证可复现；多种子训练出的模型互相独立 |
| **Ensemble（集成）** | 多个模型预测取平均（本项目对打分做截面标准化后平均），降低方差 |
| **Early stopping（早停）** | 验证集指标连续若干轮不改善就停止训练，防止过拟合 |
| **Gradient accumulation（梯度累积）** | 多步反向累积梯度后再更新一次，等效放大批次以绕开显存限制 |
| **Gradient checkpointing（梯度检查点）** | 只存部分中间结果、反向时重算，用算力换显存 |
| **bf16 / fp32（半精度 / 单精度浮点）** | bf16 显存与算力开销约为 fp32 一半，精度略低但训练足够 |
| **SDPA / Flash Attention** | PyTorch 内置的高效注意力算子实现（显存占用随长度近似线性） |
| **torch.compile（图编译）** | 把 Python 前向编译成融合内核，本项目在 5090 上提速约 30% |
| **DataParallel（数据并行）** | 单进程把同一批数据切到多卡、各卡算完再汇总梯度 |
| **FSDP FULL_SHARD（完全分片数据并行）** | 把参数、梯度、优化器状态全部切分到各卡，可训练单卡放不下的超大模型 |
| **torchrun（多进程启动器）** | PyTorch 官方分布式启动命令，`--nproc_per_node=4` 表示起 4 个进程对应 4 张卡 |
| **OOM（Out Of Memory，显存溢出）** | 显存不够报错，通常把 `--batch-dates` 减半即可 |

### 3. 组合构建与绩效指标

| 术语 | 中文释义 |
| :--- | :--- |
| **Top-K（前 K 名）** | 按模型打分取截面排名最靠前的 K 只股票等权持有 |
| **Hold buffer（排名缓冲）** | 已持仓股票只要没跌出 `2×K` 名就继续持有（本项目 `hold_buffer=2`），压低换手 |
| **Rebalance（调仓）** | 按固定周期（本项目 5 个交易日）重建目标持仓 |
| **Turnover（换手率）** | 单日买卖名义金额占组合的比例，越高摩擦成本越大 |
| **bps（Basis Point，基点）** | 万分之一，`10 bps = 0.10%`（本项目按单边费率、双边计入成本） |
| **CAGR（复合年化增长率）** | 把总收益折算成每年平均复利增速 |
| **Ann_Vol（年化波动率）** | 日收益标准差 × √252 |
| **Sharpe（夏普比率）** | 超额收益 ÷ 波动率，衡量单位风险的收益 |
| **Sortino（索提诺比率）** | 只把下行波动当风险（比 Sharpe 更贴近实际感受） |
| **Calmar（卡玛比率）** | 年化收益 ÷ 最大回撤绝对值，衡量"回撤性价比" |
| **MaxDD（Maximum Drawdown，最大回撤）** | 净值从历史最高点回落的最大幅度 |
| **WinRate（胜率）** | 盈利日占比 |
| **L/S（Long/Short，多空）** | 一部分资金做多、一部分做空；本项目空头硬上限 30%（70/30） |
| **Exposure（敞口 / 仓位）** | 实际投入的资金比例，其余为现金 |

### 4. 数据源、情绪与交易

| 术语 | 中文释义 |
| :--- | :--- |
| **IBKR（Interactive Brokers，盈透证券）** | 本项目使用的券商，本地已有账户 |
| **IB Gateway / TWS（盈透网关 / 交易工作站）** | 连接 IBKR 的客户端程序；模拟盘端口 `4002`（Gateway）/ `7497`（TWS），实盘 `4001`/`7496` |
| **Paper trading（模拟盘）** | 用虚拟资金按真实行情撮合，用于验证策略 |
| **Market / Limit order（市价单 / 限价单）** | 以对手价立即成交 / 指定价格挂单撮合 |
| **Dry-run（空跑预览）** | 只打印调仓计划、不发真实订单（本项目默认行为） |
| **Slippage（滑点）** | 理论与实际成交价的偏差，属于隐性成本 |
| **DSA（Daily Stock Analysis，日频情绪分析）** | 开源情绪因子项目，本项目移植了其大盘"温度计"与个股量价情绪因子 |
| **Market Light（大盘红绿灯）** | DSA 的大盘温度打分（0–100 分，≥60 绿灯、40–59 黄灯、<40 红灯） |
| **LLM（Large Language Model，大语言模型）** | 本项目用本地 `qwen3.8` 给新闻打情绪分 |
| **EMA（Exponential Moving Average，指数移动平均）** | 越近的数据权重越大的平滑方式，如 `news_sent_ema5` |
| **F / M（特征维度）** | `F` = 每只股票的时序特征数，`M` = 当日市场级特征数；`off`=20+6、`dsa`=24+9、`news`=25+6、`all`=29+9 |
