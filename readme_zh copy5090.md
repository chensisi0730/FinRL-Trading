# FinRL-Trading 中文操作与日常管理指南

本文档汇总了本项目 **四大市场（标普 500、纳斯达克、纽交所、道琼斯）前 20 市值股票 10 年日线/小时线数据管理、历史回测、IB（Interactive Brokers）模拟盘接入及全自动定期买卖系统** 的日常管理命令与说明。

> 本文件是 **本机 RTX 5090（31.3 GiB 单卡）定制版**：解释器、路径、硬件档位、训练与后台命令均按本机实测改写。涉及 `PRO 5000` / `4 卡 H100`（`h100x4`、1.21B、10.09B）的内容属于另外两台机器，已标注为「其他机器参考」，在本机执行会 OOM（显存溢出）。
>
> 相关文档：`RTX PRO 5000`（72G 单卡）见 **`readme_zh_pro5000.md`**；H100 多卡的完整命令见 **`readme_zh_h100.md`**；数据/策略/回测/复现性等通用流程见 **`readme_zh.md`**。

---

## 〇、运行环境（本机 RTX 5090 / 32G 单卡）

本机环境已就绪，**不需要新建 conda 环境**：直接用 Miniconda base 解释器 `/home/css/miniconda3/bin/python3`（Python 3.13.13 + torch 2.7.0+cu128），已适配 RTX 5090 的 `sm_120`（Blackwell，英伟达新一代架构）算力，`bf16`（半精度浮点）可用。

```bash
# 本机固定用这个解释器（下文所有 $PY 均指它）
PY=/home/css/miniconda3/bin/python3
$PY -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# 实测输出：2.7.0+cu128 12.8 True

$PY -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory/2**30,1),'GiB', torch.cuda.is_bf16_supported())"
# 实测输出：NVIDIA GeForce RTX 5090 31.3 GiB True
```

本机软硬件基线（2026-12 实测）：

| 项目 | 实际值 |
| :--- | :--- |
| 显卡 | 单张 `NVIDIA GeForce RTX 5090`，31.3 GiB 显存，算力 `sm_120` |
| 内存 / 仓库路径 | 62 GB / `/home/css/work/agent/FinRL-my/FinRL-Trading` |
| Python | 3.13.13（`/home/css/miniconda3/bin/python3`） |
| PyTorch | 2.7.0+cu128（CUDA 12.8），`torch.cuda.is_bf16_supported() = True` |
| 训练档位 | 固定 `--hw 5090`（或 `--hw auto`，在本机会自动识别为 `5090`） |
| 实测吞吐 | 日线 `batch_dates=64` + `torch.compile`：约 `3.3–3.6M tok/s`，GPU 利用率 100%，功耗约 `500 W`，显存峰值约 `19–31 GiB` |

> 说明 1：系统自带的 `/usr/bin/python3` **没有装 torch**，跑本仓库任何脚本都会 `ImportError`，务必用上面的 `PY`。
> 说明 2：本机 conda 里**没有** `finrl` 环境（现有的是 `isaaclab` 等），不需要按旧文档 `conda create -n finrl`；base 环境已验证可直接训练 StockFormer。
> 说明 3：`scripts/run_stockformer_1h.py prepare` 在本机实测通过（8285 根 1h × 495 只，`F=24 / M=11`）。
> 说明 4（单卡唯一硬约束）：32G 显存只够跑 `--hw 5090` 档（日线 `d=256 / 4.05M`，小时线 `d=384 / 12.65M`）。`pro5000`（72G）与 `h100x4*`（4×80G）档在本文仅作**其他机器参考**，在本机运行会 `CUDA out of memory`（显存溢出）。
> 说明 5（真遇到 OOM 的调整顺序）：先 `--batch-dates` 减半 → 再加 `--checkpointing`（激活重计算，用算力换显存）→ 最后 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（减少显存碎片）。**不要为了省显存去改 `--hw` 档位**，那会同时改变模型结构，实验不再可比。

---

## 一、IB 全自动定期买卖日常管理命令

核心守护脚本：`scripts/ib_auto_trader.py`  
默认连接本地 **IB Gateway 模拟盘端口 `4002`**（若使用 TWS 模拟盘，可加 `--ib-port 7497`）。

### 1. 查看系统与账户实时状态（最常用）
一键查看后台守护进程运行状态、策略托管股票账本、IB 模拟盘实时净值/购买力、当前持仓与未成交挂单：
```bash
/home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py status
```

### 2. 查看自动交易实时运行日志
```bash
tail -f logs/ib_auto_trader.log
```

### 3. 启动后台全自动定期买卖守护进程
默认配置：每个美股交易日开盘后 5 分钟（**美东时间 `09:35`**，自动适配冬令时/夏令时），自动增量同步最新 `1h` K 线 $\rightarrow$ 重算 `SP500 Top-10` 动量权重 $\rightarrow$ 自动市价卖出淘汰股、买入新晋股（分配预算 `\$100,000`）：
```bash
/home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start --cadence daily --market sp500 --timeframe 1h --top-n 10 --budget 100000 --order-type market --ib-port 4002
```

**常用参数切换示例：**
- **按周调仓（`weekly`）+ 纳斯达克标的池（`nasdaq`）**：
  ```bash
  /home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py stop
  /home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start --cadence weekly --market nasdaq --timeframe 1h --budget 100000
  ```
- **按小时调仓（`hourly`，盘中每小时自动检查）**：
  ```bash
  /home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py stop
  /home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start --cadence hourly --market sp500 --timeframe 1h --budget 100000
  ```
- **改用限价单（`limit`）并调整最小微调过滤阈值为 `\$500`**：
  ```bash
  /home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start --cadence daily --order-type limit --min-trade-value 500
  ```

### 4. 停止后台自动买卖守护进程
```bash
/home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py stop
```

### 5. 手动立即触发一次完整自动买卖闭环
- 仅在美股开盘时段内执行：
  ```bash
  /home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py run-once
  ```
- 盘前/休市时段强制立即更新行情并挂开盘单（`--force`）：
  ```bash
  /home/css/miniconda3/bin/python3 scripts/ib_auto_trader.py run-once --force --market sp500 --timeframe 1h --budget 100000 --order-type market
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
/home/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --market all --timeframe both --trade-market sp500 --trade-timeframe 1h --budget 100000
```

### 2. 指定单一市场回测并实际提交调仓订单至 IB 模拟盘
```bash
# 预览调仓计划（dry-run，不实际下单）
/home/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --market nasdaq --timeframe 1d --trade-market nasdaq --trade-timeframe 1d --budget 100000

# 确认无误后加 --execute 实际向 IB 模拟盘提交订单
/home/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --market nasdaq --timeframe 1d --trade-market nasdaq --trade-timeframe 1d --budget 100000 --order-type market --execute
```

### 3. 单独查看 IB 账户挂单或一键撤销全部未成交挂单
```bash
# 仅查询 IB 模拟盘账户净值、持仓与活动挂单
/home/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --status-only

# 一键撤销 IB 模拟盘所有未成交活动挂单
/home/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --cancel-all
```

---

## 三、数据下载与历史补齐命令

1. **下载/更新四大市场（NASDAQ、NYSE、DJIA、S&P 500）前 20 市值股票 10 年日线数据（`1d`）**
   ```bash
   /home/css/miniconda3/bin/python3 scripts/download_top20_marketcap_10y.py
   ```
2. **下载最近 730 天 1 小时线数据（Yahoo Finance 免费接口）**
   ```bash
   /home/css/miniconda3/bin/python3 scripts/download_top20_marketcap_1h.py
   ```
3. **通过本地 IB Gateway 补齐完整 10 年 1 小时线历史数据（`1h`）**
   ```bash
   /home/css/miniconda3/bin/python3 scripts/backfill_1h_from_ib.py
   ```
4. **下载前 500 市值股票 20 年 1 小时线（`scripts/download_top500_1h_20y.py`）**
   ```bash
   bash scripts/run_download_watchdog.sh                                            # 看门狗守护下载，卡死自动重启
   pkill -f run_download_watchdog.sh; sleep 1; pkill -f download_top500_1h_20y.py   # 彻底停止（必须先停看门狗）
   cat data/top500_20y_1h/progress_state.json                                       # 查看断点与失败记忆
   ```
   - **断点续跑 + 卡死记忆**：进度写入 `data/top500_20y_1h/progress_state.json`，含 `last_index`（已处理到的下标）、`inflight`（处理中的标的）、`fail`（累计失败次数）。进程被看门狗杀掉时 `inflight` 不清空，下次启动即刻归因为该标的失败，斩断“同一只股票反复卡死”的死循环；累计失败达 2 次本轮直接跳过。**删掉该文件即可重置全部记忆。** 注意 `last_index` 在“回补前面的缺口”时会回退，**判断真实进度请扫描 `tickers/*_1h.csv` 的最早日期，不要只看 `last_index`**。
   - **IP 会话冲突**：日志出现 `Trading TWS session is connected from a different IP address` 时，所有历史数据请求会返回空，标的会被误记为失败。此错误源于同一账户在别处建立了 TWS 会话（手机 App、另一台电脑、代理切换出口 IP），需强杀 4002 端口占用进程后由 IBC 重新登录；恢复后应清空 `fail` 中的误判项，避免它们二次失败被永久跳过。
   - **交易所回退**：SMART 路由按当前 `primaryExchange` 查历史数据，交易所变更过的老股票（如 MAR 从 NYSE 转 NASDAQ）只能拿到近年数据。现按 `SMART → NYSE → NASDAQ` 依次尝试，数据不足 500 根就换下一个。
   - **看门狗阈值**：`STALL_SECONDS=600`（10 分钟无产出即杀掉重启）；`START_GRACE=900` 让启动后前 15 分钟不判定，避免首只预热被误杀。产出计数同时认可“完成”与“未获取到更早数据”，防止连续失败被误判为卡死。
   - **单只时间预算**：`MAX_SECONDS_PER_TICKER=480`（8 分钟），跨交易所共享，超限即带已有数据落盘；配套 `REQ_TIMEOUT=30`、`REQ_ATTEMPTS=1`、`MAX_EMPTY_STREAK=2`，把单只最坏耗时从 21 分钟压到 8 分钟。
   - **IBC 无人值守登录**：Gateway 被杀后，原 `open -a` + osascript 在脱离终端的后台会话里拿不到 GUI 权限，会反复失败并卡等人手登录。已安装 IBC 3.24.2 到 `~/ibc`，复用 Gateway 自带 JRE（符号链接 `~/ibc/jre` 规避路径中的空格），登录配置在 `~/ibc/config.ini`（凭据读自 `~/ibgateway_login.json`，paper 模式，端口 4002，2FA 无限等待）。`scripts/ensure_ib_gateway.sh` 现优先调用 `~/ibc/gatewaystartmacos.sh`，失败才回退旧 GUI 方式。**登录成败以 API 真实连通（能连上并返回账户）为判据，而不是端口监听**——Gateway 卡在登录界面时 4002 照样监听，只等端口会误判为成功；杀网关必须按 4002 端口占用者定位 PID，`pgrep -f "IB Gateway 10.51.app"` 匹配不到实际的 java 进程，会导致旧进程一直占端口、IBC 报 `process is already running` 的死锁。实测杀掉 Gateway 后约 51 秒自动完成重启与登录。

---

## 四、目录结构与安全机制说明

### 核心文件与数据路径
| 路径 | 说明 |
| :--- | :--- |
| `src/trading/ib_manager.py` | IB TWS / IB Gateway 交易管理适配器（兼容 `TradeExecutor`） |
| `scripts/ib_auto_trader.py` | 全自动定期增量行情同步与买卖轮动守护进程 |
| `scripts/run_top20_backtest_and_ib_paper.py` | 四大市场日线/小时线 10 年回测与手动调仓工具 |
| `scripts/sync_to_server.sh` | 一键 rsync 同步到 H100 服务器 `dmin@172.16.200.184:/home/dmin/gen-ego-world/ib/FinRL-Trading`（**远端是仓库根，不带 `/data`**；**本机 5090 单卡训练不需要**，只在跨机传数据/代码时用；默认排除 `data/`、`.env`、日志、`._*` 碎片，`--only <路径>` 只传指定项并保留相对路径） |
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
PY=/home/css/miniconda3/bin/python3   # 本机 5090 固定解释器（Python 3.13 + torch 2.7.0+cu128）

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
$PY scripts/compare_sentiment_modes.py --dir off=src/strategies/output/stock_former --dir dsa=src/strategies/output/stock_former_dsa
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

## 六、硬件档位切换（`--hw`）——本机固定用 `5090` 档

本机是**单张 RTX 5090 / 31.3 GiB**，只能用 `--hw 5090`（或 `--hw auto`，会自动识别为 `5090`）。下表其余档位（`pro5000` 72G、`h100x4*` 4×80G）属于另外两台机器，**在本机运行会 OOM**（显存溢出），列在这里是为了看懂日志与文档里的参数量口径：

系统内置跨主机硬件档位开关 `--hw`（也可在 `.env` 中设置 `SF_HW_PROFILE=auto`）：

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

> 本机请**显式写 `--hw 5090`**：`auto` 在只有一张 5090 时也会解析成 `5090`，但显式写可以避免以后插卡 / 换机时档位漂移，实验之间才可比。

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

### 2. 在本机 5090 上启动小时线模型训练

大模型训练动辄数小时到数十小时，**必须用 `nohup ... > 日志 2>&1 &` 挂到后台**：`nohup`（no hang up，忽略挂断信号）让进程不理会 SSH 断连 / 笔记本合盖时终端发来的 `SIGHUP`（挂断信号），否则网络抖一下训练就白跑。同时把标准输出与标准错误一起重定向到 `logs/` 下的日志文件，事后可直接喂给 `plot_train_curves.py` 画曲线。

> **复制方式**：下面每条都是**一整行**，请整行复制（别只复制中间几行）。多行 `\` 续行容易被粘贴截断，导致 `--` 参数丢失或 `$PY` 未定义而报 `unrecognized arguments: --`。命令里已经写死解释器绝对路径，不依赖任何变量。

```bash
mkdir -p logs

# ① 本机主力：小时线 DSA 情绪档（已实测训练成功：OOS 年化 23.50% / Sharpe 1.03）
#    --date-tag：输出落到 stock_former_1h_YYYYMMDD/，不覆盖生产目录；想直接覆盖生产目录就删掉它
nohup /home/css/miniconda3/bin/python3 scripts/run_stockformer_1h.py all --hw 5090 --sentiment dsa --batch-dates 24 --grad-accum 2 --checkpointing --date-tag > logs/sf_1h_5090_dsa_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_5090_dsa.pid

# ② 纯量价对照（off = 20 个量价特征 + 8 个市场特征，不含 DSA 情绪）
nohup /home/css/miniconda3/bin/python3 scripts/run_stockformer_1h.py all --hw 5090 --sentiment off --batch-dates 24 --grad-accum 2 --checkpointing --out-dir src/strategies/output/sf_1h_5090_off > logs/sf_1h_5090_off_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_5090_off.pid

# ③ 只训最终 3 种子集成（跳过滚动回测，最快拿到可推理的 final_model.pt）
nohup /home/css/miniconda3/bin/python3 scripts/run_stockformer_1h.py train --hw 5090 --sentiment dsa --batch-dates 24 --grad-accum 2 --checkpointing > logs/sf_1h_5090_train_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_5090_train.pid
```

> **H100 多卡命令请到 H100 那台机器执行**：`--hw h100x4`（202.8M，`DataParallel` 数据并行，必须加 `--checkpointing`）、`--hw h100x4_1b`（1.21B，`torchrun --nproc_per_node=N` + `FSDP FULL_SHARD` 完全分片数据并行）、`--hw h100x4_10b`（10.09B）。这些档位在 31.3 GiB 单卡上**必然 OOM**（显存溢出），本机不要尝试；原命令模板见 `readme_zh.md` 第七节。

后台任务管理与监控：

```bash
# 1) 实时看进度：每轮打印 loss / val IC / tok/s / 单卡峰值显存
tail -f logs/sf_1h_5090_dsa_$(date +%Y%m%d).log

# 2) GPU 监控：5090 满载约 100% 利用率、约 500–560 W、显存峰值 20–31 GiB
nvidia-smi
watch -n 5 nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv

# 3) 进程存活检查：单卡只有 1 个 python 进程（不是 torchrun 的多 rank）
ps aux | grep run_stockformer_1h.py | grep -v grep

# 4) 正常停止
kill $(cat logs/sf_1h_5090_dsa.pid)

# 5) 兜底清理（确认没有其它实验在跑再用）
pkill -f run_stockformer_1h
```

**异常判断**：`tail -f` 长时间（超过单轮耗时）无新行、进程消失、或日志出现 `OOM` / `CUDA error` / `Traceback` 即为异常中断。中断后先看 `run_manifest.json` 与 `history/` 里的快照判断损失了多少，再决定是否重跑（单卡 5090 不做断点续训，`--resume` 属于 H100 多卡流程）。

> 若训练机还会被更强制的断开策略杀会话（如运维定时清理空闲终端），把 `nohup` 换成 `setsid nohup ...` 让进程脱离当前会话（session）即可；代价是 PID 文件里的号可能不是最终进程号，清理时改用 `pkill -f`。

> **输出目录按日期命名**：`--date-tag` 不带值时追加当天日期 `_YYYYMMDD`（如 `sf_1h_1b_20261211`），也可传自定义标签（`--date-tag exp1` → `sf_1h_1b_exp1`），目录已带日期后缀时不重复追加；`signal` / `rebacktest` / `execute` 不用写日期，会自动定位同名目录下**最新**的日期目录。

### 3. 小时线的输入维度与已训练档位（与日线维度不同，勿混用）

小时线 `dsa` 档的维度是 **`24+11`**，与第五节日线 `dsa` 的 `24+9` **不是同一组数字**，差异来自市场特征多出的两个"时刻周期编码"：

| 模式 | 股票时序 `F` | 市场 `M` | 组成 |
| :--- | :---: | :---: | :--- |
| `off`（小时线基线） | 20 | 8 | 20 个 1h 量价特征 + 6 个市场特征 + `hour_sin` / `hour_cos`（当日 7 根小时线的时刻周期编码） |
| `dsa`（小时线 DSA 情绪） | 24 | 11 | `off` + 4 个 DSA 个股情绪因子 + 3 个 DSA 大盘"红绿灯"（Market Light，市场温度计）因子 |

- 4 个 DSA 个股因子：`dsa_bias_ma5`（5 小时均线乖离率，防追高）、`dsa_ma_alignment`（均线多空排列）、`dsa_vol_sentiment`（量价情绪）、`dsa_profit_chip60`（获利盘占比，筹码结构）。由 `src/stock_former/dsa_sentiment.py` 的 `compute_dsa_gpu_stock_factors` 在 GPU 上算出，再做截面 Z 分数（横截面标准化），与其余特征一起以 `float16` 存入 `data/stock_former_1h/panel_1h.npz`。
- 3 个 DSA 大盘因子：`dsa_mkt_light`（大盘红绿灯评分）、`dsa_mkt_breadth`（涨跌家数宽度）、`dsa_mkt_extreme`（涨跌极端度）。
- 情绪开关在**读入面板之后按列名筛选**（`data_1h.py` 的 `load_panel_1h`），所以 `off` / `dsa` 切换不需要重建面板。
- **自检点**：启动日志第一行应为 `Panel-1H: D=... N=... F=24 M=11 sentiment=dsa`；若显示 `F=20 M=8`，说明 `--sentiment dsa` 未生效（`.env` 里的全局开关被命令行覆盖失败，或面板被旧缓存覆盖）。

> **两套 DSA 产物别混淆**：日线 `dsa` → `src/strategies/output/stock_former_dsa/`（`F=24 M=9`、`lookback=64 patch=4`、主标签 21 天、12 折 2015–2026，年化 19.64% / Sharpe 0.86）；小时线 `dsa` → `src/strategies/output/stock_former_1h/`（`F=24 M=11`、`lookback=140 patch=7`、主标签 35 根 1h、5 折 2022–2026，年化 23.50% / Sharpe 1.03）。判据：看 `final_model.pt` 里的 `config["timeframe"]` 与 `n_market`（`9`=日线、`11`=小时线）。

本机已训练成功的那一个 1h `dsa` 模型（产物在 `src/strategies/output/stock_former_1h/`），配置如下：

| 项目 | 实际值 |
| :--- | :--- |
| 训练命令 | `scripts/run_stockformer_1h.py all --hw auto --sentiment dsa --batch-dates 24 --grad-accum 2 --checkpointing`（`auto` 在本机解析为 `5090`） |
| 硬件 / 精度 | 单卡 `RTX 5090` 32G，`bf16` + `torch.compile`（图编译），激活检查点（activation checkpointing）开启 |
| 网络结构 | `d_model=384`，`4` 层时序 + `3` 层横截面，`heads=8`，`lookback=140`（20 个交易日），`patch=7`（1 个词元 = 1 个交易日的 7 根 1h），**12.65M 参数/种子 × 3 种子集成** |
| 标签与调仓 | 主标签 35 根 1h（5 个交易日）、辅助标签 7 根（1 个交易日）；每 7 根 1h 调仓一次（等于每日一次） |
| 面板范围 | 2021-01-13 ~ 2026-12-08，共 8285 根 1h，495 只股票（1h 数据仅从 2021 年起，故只有 2022–2026 五折） |
| 样本外绩效（净 10bps） | 年化 **23.50%**、Sharpe **1.03**、MaxDD **-18.4%**、平均换手 2.53% |

训练链路：`walk_forward`（按年滚动，训练窗口扩张，`gap = horizon + 1 = 36` 根隔离带防标签泄漏）→ `train_final`（末尾 1764 根 1h 作验证集，3 种子集成）→ 落盘 `final_model.pt`（内含 `config` 与 `n_features=24 / n_market=11`）→ `latest_signal` 输出最新目标权重。

### 4. 小时线多空信号推理与 IBKR（盈透证券）模拟盘执行（做空硬上限 3 成）
```bash
# 生成 7 成做多 + 3 成做空（空头比例硬封顶 30%）的小时线最新权重
$PY scripts/run_stockformer_1h.py signal --sentiment dsa --short-ratio 0.30 --short-k 6

# 联动盘前大模型重大利空排雷 + IB 模拟盘（端口 4002）预览调仓单
$PY scripts/run_stockformer_1h.py execute --pretrade-veto --allow-short --short-ratio 0.30 --dry-run --budget 100000 --ib-port 4002
```

### 5. 训练曲线可视化（loss / val IC）

`scripts/plot_train_curves.py` 直接解析训练日志里的 `loss ... val IC ...` 行（单卡 `[final s0] ep 01` 与 FSDP `[FSDP ep 01]` 两种格式都支持），输出双栏图：上栏 **Train loss（训练损失，越低越好）**，下栏 **Val IC（验证集信息系数，越高越好）**，并自动圈出每个种子（seed）的最优轮次（epoch）。

```bash
# 默认读 logs/sf_1h_train.log，输出同目录 sf_1h_train_curves.png
$PY scripts/plot_train_curves.py

# 指定日志与输出路径
$PY scripts/plot_train_curves.py logs/sf_1h_train.log --out figs/sf_1h_curves.png

# 多份日志叠加对比（例如不同 --hw 档位 / 不同情绪模式）
$PY scripts/plot_train_curves.py logs/a.log logs/b.log --out figs/cmp.png
```

实测（`logs/sf_1h_train.log`，H100×4、`d=1024`、12+4 层、3 种子）：

| 种子 | 训练轮次 | 最优 val IC | 最优轮次 | 末轮 loss |
| :--- | ---: | ---: | ---: | ---: |
| s0 | 8 | +0.0159 | 3 | +0.0687 |
| s1 | 9 | +0.0224 | 4 | +0.0348 |
| s2 | 8 | +0.0205 | 3 | +0.0258 |

读图要点：loss 一路单调下降，但 val IC 在第 3~4 轮见顶后回落，属于典型的**过拟合（overfitting，训练集越学越好、验证集反而变差）**信号，说明早停（early stopping，验证指标连续若干轮不改善就停止）已按预期生效，也解释了小时线模型 `epochs` 不必设得很大。

### 6. 1.21B FSDP 实测记录（H100 机器，本机 5090 训不了该规模）

2026-12-11 首次在 3 卡 H100 上跑通 FSDP FULL_SHARD + 梯度检查点（日志 `logs/sf_1h_1b_dsa_20261211.log`，档位 `--hw h100x4_1b`，`d=2048`、20+4 层、`lookback=224`、`patch=7`）：

| 指标 | 数值 |
| :--- | :--- |
| 参数量 | 1,213,245,442（1.21B） |
| 有效批大小 | `eff_B = batch_dates 16 × world_size 3 × grad_accum 2 = 96` 个时间步 |
| 吞吐 | 0.18M tok/s |
| 单卡峰值显存 | 50.7 GiB / 79.2 GiB |
| 实际轮次 | 6 / 14（第 6 轮触发早停 `patience=5`） |
| 最优 val IC | **+0.0224，出现在第 1 轮** |
| 耗时 | 约 60 分钟 |
| 产物 | `final_model.pt`，4.85 GB |

两个必须知道的现象：

1. **最优轮次落在第 1 轮**：`ep01 IC=0.0224` 之后 ep02~ep06 全部更低（0.0054 / 0.0162 / 0.0164 / 0.0120 / 0.0183），而训练 loss 从 `+0.3515` 一路降到 `-0.1922`。训练集充分拟合、验证集零增益，属于「过拟合 + 模型容量相对样本量过大」的组合信号——495 只股票 × 6284 个训练时间步，摊到 1.21B 参数明显偏少，`d=2048` 的容量冗余。要改善优先降学习率（`--lr 2e-5`，默认 `8e-5`）并提高 `weight_decay`，其次才是加长历史；单纯加大 `--epochs` 没有意义，早停会先停。（**2026-12-12 更正**：此判断被 40 轮续训推翻，见下方「续训」记录——充分训练后 best IC 达 0.0343。）
2. **落盘阶段出现过一次 OOM 告警**：`[rank2] ... trying to allocate 8564768768 bytes (free: 6141050880)`，发生在 rank-0 汇总全量 `state_dict` 的 all-gather 阶段；靠 `FullStateDictConfig(offload_to_cpu=True, rank0_only=True)` + `limit_all_gathers=True` 重试后仍成功保存。可暂不处理，但保存期间不要并行跑其它吃显存的任务。

> **推理必须带 `--hw h100x4_1b`**：`load_final()` 用 checkpoint 里存的 `config` 还原网络结构（不受命令行影响），但 `lookback=224` 的滑窗切片取自命令行 `cfg`，档位填错会形状不匹配。`--hw` 里的 `x4` 只是档位代号，3 卡同样适用。

### 7. 日线（`1d`）与小时线（`1h`）是分离的吗？

**结论：数据、面板、模型、信号、绩效五层完全分离，只有「模型结构 + 训练/回测/执行代码 + 成分股与基准数据」是共用的。**

| 层次 | 日线 `1d` | 小时线 `1h` | 是否共用 |
| :--- | :--- | :--- | :---: |
| 原始数据 | `data/top500_20y_daily/top500_combined_20y_daily.csv` | `data/top500_20y_1h/tickers/*_1h.csv`（或汇总表） | 分离 |
| 面板缓存 | `data/stock_former/panel.npz`（约 127 MB） | `data/stock_former_1h/panel_1h.npz`（约 240 MB） | 分离 |
| 面板构建代码 | `src/stock_former/data.py` 的 `build_panel` | `src/stock_former/data_1h.py` 的 `build_panel_1h` | 分离 |
| 模型权重 | `src/strategies/output/stock_former*/final_model.pt` | `src/strategies/output/stock_former_1h*/`、`sf_1h_*/` | 分离 |
| 最新信号 | `data/stock_former/weights_latest.json` | `data/stock_former_1h/weights_latest.json` | 分离 |
| 绩效表 | 各 `--out-dir` 下 | 各 `--out-dir` 下 | 分离 |
| 时间尺度参数 | `horizon=21` 天、`aux_horizon=5`、`lookback=64`、`patch=4`、5 日调仓 | `horizon=35` 根（5 个交易日）、`aux_horizon=7`（1 日）、`lookback=224`、`patch=7`、7 根=1 日调仓 | 分离 |
| 情绪模式 | `off` / `dsa` / `news` / `all`（`news` 需 `data/stock_former/news_features.npz`） | 仅 `off` / `dsa`（DSA 因子由小时面板在 GPU 现算） | 部分 |
| 网络结构 | `src/stock_former/model.py` 的 `StockFormerNet` | 同一个类，仅超参不同 | **共用** |
| 训练 / 回测 / 信号逻辑 | `src/stock_former/train.py`（`walk_forward` / `train_final` / `latest_signal`） | 同一套函数 | **共用** |
| 分布式 / 下单执行 | `distributed.py`（FSDP）、`execute.py`（IBKR） | 同 | **共用** |
| 成分股过滤 / 基准 | `data/sp500_historical_constituents.csv`、`data/rl_portfolio/prices.parquet`（SPY） | 同 | **共用** |

实践含义：

1. **两者不可混用**：日线模型只能吃日线面板（每样本 1 根日 K），小时线模型只能吃小时面板（每样本 7 根日内 K 线）。虽然 `dsa` 模式下两者股票特征数都是 `F=24`，但特征含义（日频 vs 小时频）与市场特征数（`M=9` vs `M=11`，小时线多了时钟特征）都不同，硬套会在 `embed`（输入层）维度不匹配处报错或得到无意义结果。
2. **互不覆盖**：两个流水线默认目录不同，`prepare` 也不会互相重建面板；只有显式把 `--data-dir` / `--out-dir` 指到同一路径才会冲突（此时可用 `--date-tag` 再隔离一层）。
3. **升级要注意双跑**：改了 `model.py` / `train.py` 的通用逻辑，日线与小时线模型都需要重新训练；只改 `data.py` 或 `data_1h.py` 则只影响对应周期。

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

## 九、QA（常见问题问答）

### Q1：IC 是什么？日志里的 `val IC` 怎么解读？

**IC（Information Coefficient，信息系数）** 是量化选股里衡量「预测与真实结果相关性」的核心指标，一句话概括：**衡量模型打分"准不准"**。

- 模型对每只股票输出一个分数（`score`，越高越看好）；
- 真实结果是这些股票**未来一段时间的涨幅**（本项目标签 `y` = 未来收益的排序）；
- IC 就是「模型分数」与「未来收益排名」之间的**皮尔逊相关系数（Pearson correlation）**，范围 `-1 ~ +1`：`+1` 完全正相关（预测完美）、`0` 无关（纯靠猜）、`-1` 完全负相关（反着做才对）。

本项目标签是**未来收益的秩高斯化（rank-gaussianised forward return）**，不直接用涨幅绝对值，而是把「未来收益在同一天所有股票里的排名」转成标准正态分布（见 `src/stock_former/data.py` 的 `_rank_gauss`），所以本项目的 IC 具体指「模型分数」与「未来收益排名」的相关性。训练损失里 `-_masked_ic(...)` 的负号就是「最小化负 IC = 最大化 IC」。

**`val IC` 经验参考值：**

| IC 水平 | 含义 |
|---|---|
| 0.00 ~ 0.03 | 基本无效（噪声） |
| 0.03 ~ 0.05 | 有微弱信号 |
| 0.05 ~ 0.10 | 有意义的选股能力 |
| > 0.10 | 较强信号 |

补充：IC 是**截面（横截面，cross-sectional）相关性**，衡量「同一天里哪些股票相对更好」，决定的是**选股排序能力**，不是择时能力（判断整体涨跌）。

**IC 与中长线选股：**

IC 完全适用于中长线选股，关键在理解「IC 的预测周期由 `horizon`（标签的前向收益窗口）决定」。IC 只回答「选谁」，不回答「何时进出」——这个结论对中长线同样成立，甚至更重要。

- `horizon` 决定 IC 的"评价周期"：现在日线 `horizon=21`（约 1 个月），衡量「打分 vs 未来 21 天收益排名」；做**中长线选股**就把 `horizon` 调到目标持有周期，如 `60`（季度）或 `120`（半年），调完后 IC 衡量的就是「打分 vs 未来 60/120 天收益排名」，照样是横截面排序指标，只是排序的评价周期变长。
- 中长线选股的本质依然是「把未来半年涨幅靠前的挑出来」，这正是横截面 IC 最擅长度量的东西。

中长线选股落地注意 4 点：

1. **IC 绝对值整体偏低是正常的**：周期越长，未来收益越受宏观/行业/事件噪声干扰，可预测性下降。中长线 IC 到 `0.03~0.05` 已算不错，别拿短线的 `0.10` 去要求它。
2. **有效样本变少、需更长回看**：`horizon=120` 每个样本要"看得见未来 120 天"，样本被截掉很多，`lookback`（回看窗口）也要相应加大，否则样本不足、易过拟合。
3. **`rebalance_days`（再平衡/调仓周期）同步拉长**：中长线不该频繁调仓，否则信号与成本对不上，`horizon=60` 配合 `rebalance_days=60` 才自洽。
4. **择时交给趋势闸门（trend gate）**：IC/打分负责「选股排序」，`trend_gate`（趋势闸门，SPY 相对 MA200 判牛熊）负责「整体该不该上仓位」，两者已解耦。中长线选股时择时更重要——熊市里再好的排序也扛不住系统性下跌。

中长线调参示例（日线）：

```bash
$PY scripts/run_stockformer.py train --hw 5090 --horizon 60 --lookback 126 --rebalance-days 60
```

### Q2：`signal` 报 `FileNotFoundError: final_model.pt`？

`signal`（推理最新信号）需要先有训练好的模型，而 `final_model.pt` 只在训练完成后由 `train_final` 保存。执行顺序必须是：`prepare`（建面板）→ `train`/`all`（训练并保存模型）→ `signal`（加载模型推理）。缺了训练一步就会报文件不存在。

### Q3：训练报 `CUDA out of memory` 怎么办？

分两种情形，见第〇章说明 4/5/6：

1. **显存被其它进程占满**：本机只有 1 张 RTX 5090（31.3 GiB），若同时开着 Streamlit 面板、IB Gateway 或其它推理进程，可用显存可能低于 18 GiB，此时 `config.auto_fit_free_vram()` 会自动把 `batch_dates` 减半并打开 `--checkpointing`。先 `nvidia-smi` 查看占用，必要时关掉其它进程。
2. **`batch_dates` 过大**：本机 5090 档日线默认 `batch_dates=64`、小时线默认 `64`；实测小时线用 `24`（配 `--grad-accum 2`）更稳。提到 `80` 以上会 OOM——`src/strategies/output/stock_former/gpu_tune_benchmark.csv` 里 `batch_dates=80` 与 `d_model=320` 两行就是 OOM 记录（`M_tok_s=0`、`peak_GiB=-1`）。解决：减到 `48`/`32` + `--checkpointing`（激活重计算）+ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（减少显存碎片）。
3. **训练能跑、验证才 OOM**：验证 `_val_ic` → `predict` 在单卡（GPU 0）推理，而 `predict` 默认推理块是 `batch_dates*2`（比训练每卡样本大数倍），导致验证阶段显存溢出。已修复：`src/stock_former/train.py` 的 `predict` 默认推理块改为 `min(32, batch_dates)`。

### Q4：`h100x4`（H100 多卡档）的 `epochs` 是多少？能改吗？

`h100x4` 的 1 小时线配置默认 `epochs=18`、`ensemble=3`（3 个种子）。要改可用 `--epochs 数字` 覆盖。注意有早停（early stopping）机制 `patience=5`：验证 IC 连续 5 个 epoch 不涨就提前停，实际跑的 epoch 可能少于设定值。

### Q4.5：如何强制训满 N 轮 / 断点续训？（H100 FSDP 流程）

`h100x4_1b`（1h）档位已把默认 `epochs` 提到 `40`、`patience=40`（`patience ≥ epochs` 时等价于关闭早停）。两个新增开关：

- `--patience N`：早停耐心值；`--patience 0` 或 `≥ epochs` 时禁用早停，强制训满 `--epochs` 轮。
- `--resume`：从 `--out-dir` 下的 `final_model.pt` 断点续训（恢复 best 权重 + 已完成轮数 `epochs_done`）；checkpoint 缺失或无 `state_dicts` 时自动回退为从头训练。

续训示例（**必须指向已含 checkpoint 的目录**，且 `--hw`/`--sentiment` 与上次一致，否则形状不匹配）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 scripts/run_stockformer_1h.py train --hw h100x4_1b --sentiment dsa --out-dir src/strategies/output/sf_1h_1b_20261211 --resume --epochs 40 --patience 40
```

> 续训时 `--out-dir` 直接给带日期的目录（如 `sf_1h_1b_20261211`），不要再叠加 `--date-tag`（那会生成新日期目录、找不到旧 checkpoint）。

### Q5：如何后台训练、避免误触 Ctrl+C 中断？

前台跑一旦误按 `Ctrl+C`（`KeyboardInterrupt`）就前功尽弃。用 `nohup` 挂到日志（注意先 `mkdir -p logs`，否则日志重定向会因目录不存在而 `Exit 1`）：

```bash
cd /home/css/work/agent/FinRL-my/FinRL-Trading
mkdir -p logs
# 本机：直接用 base 环境的解释器，不需要 conda activate
nohup /home/css/miniconda3/bin/python3 scripts/run_stockformer_1h.py train --hw 5090 --sentiment dsa --batch-dates 24 --grad-accum 2 --checkpointing --out-dir src/strategies/output/sf_1h_5090_train --date-tag > logs/sf_1h_5090_train_$(date +%Y%m%d).log 2>&1 &
tail -f logs/sf_1h_5090_train_$(date +%Y%m%d).log   # 实时看进度

# H100 多卡写法（在 H100 机器上执行，本机会 OOM）：
# nohup env CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True #   python scripts/run_stockformer_1h.py train --hw h100x4 --sentiment dsa #   --out-dir src/strategies/output/sf_1h_h100 --date-tag --batch-dates 64 --checkpointing #   > logs/sf_1h_train.log 2>&1 &
```

### Q6：`torch.AcceleratorError: CUDA error: invalid device ordinal`？（H100 多卡）

典型触发：显式限制了可见卡数，却仍按 4 个进程启动：

```bash
# ✗ 只暴露 3 张卡，却让 torchrun 起 4 个进程
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=4 scripts/run_stockformer_1h.py train --hw h100x4_1b ...
```

`torchrun` 会给每个进程分配 `LOCAL_RANK=0..3`，而 `torch.cuda.set_device(3)` 在只有 3 张可见卡（编号 0/1/2）时就越界，报 `invalid device ordinal`。两种正确写法：

```bash
# ① 暴露 4 张卡
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 scripts/run_stockformer_1h.py train --hw h100x4_1b --sentiment dsa --out-dir src/strategies/output/sf_1h_1b --date-tag

# ② 只用 3 张卡（FSDP FULL_SHARD 会把参数/梯度/优化器状态分片，1.21B 在 3×80G 上仍可训练）
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 scripts/run_stockformer_1h.py train --hw h100x4_1b --sentiment dsa --out-dir src/strategies/output/sf_1h_1b --date-tag
```

**铁律：`--nproc_per_node` 必须等于 `CUDA_VISIBLE_DEVICES` 里的卡数。** 现在 `init_distributed()` 会先做这项校验，直接打印上面两条修正命令，而不是只抛底层 `AcceleratorError`（显存仍不够时再减 `--batch-dates`）。

---

## 十、结果复现性（reproducibility）：为什么同一命令重跑年化会差 1 个百分点

`StockFormer` 的默认训练**不是逐位可复现（bit-wise reproducible）**的：`bf16` 混合精度、`TF32`、以及 `Flash Attention` / `Memory-Efficient Attention` 反向里的原子累加，其内核选择与归约顺序每次都可能不同，误差在反传中逐层放大，最终权重略有差异。

### 1. 实测：同一面板、同一命令，两次结果不同

2026-12-11 在本机（单卡 `RTX 5090`）重跑 `scripts/run_stockformer.py all --compile`，与 2026-12-09 那一次对比（面板同为 5015 个交易日 × 499 只、末日期同为 2026-12-08，历史成分股表 `git diff` 为 0 行改动，即**数据与口径没有变**）：

| 指标 | 2026-12-09 那次 | 2026-12-11 重跑 |
| :--- | ---: | ---: |
| 年化（CAGR） | 21.46% | **20.49%** |
| Sharpe | 0.94 | **0.91** |
| MaxDD | -47.40% | **-48.70%** |
| 日均换手 | 4.24% | **4.07%** |
| 12 年平均测试集 IC | 0.0335 | **0.0345** |

**注意 IC 反而略高而年化略低**：这说明差异不是"模型变差"或"数据泄漏变化"，而是**截面排序的细微抖动 + 排名缓冲触发不同的换手路径**，被 12 年复利放大。

### 2. 差异是否显著：不显著

12 年样本上年化收益的标准误约 `23.4% / √12 ≈ 6.8` 个百分点，`1` 个百分点的差异完全落在抽样噪声内；Sharpe 差 `0.03` 同理。所以请把 `21.46% / 0.94` 理解为"约 20.5%–21.5% / 0.91–0.94"这一个区间，而不是一个可逐位重复的常数。

### 3. 需要严格复现时的做法

新增开关 `--deterministic`（实现为独立模块 `src/stock_former/determinism.py`，只切全局标志，默认不启用，不影响生产训练速度）：

```bash
# 严格复现：关闭 TF32、启用确定性内核、关掉 torch.compile（融合内核不保证逐位一致）
$PY scripts/run_stockformer.py walkforward --deterministic --no-compile --out-dir src/strategies/output/runs/$(date +%Y%m%d)_repro

# 小时线同理
$PY scripts/run_stockformer_1h.py all --deterministic --no-compile --sentiment dsa --out-dir src/strategies/output/runs/$(date +%Y%m%d)_1h_repro
```

实测（`--quick`，2 折 × 2 轮 × 单种子）：连续两次 `--deterministic --no-compile` 产出的 `oos_metrics.csv` 与 `oos_returns.csv` **md5 完全一致**；而只加 `--deterministic`（宽松模式，注意力反向仍走非确定路径）两次仍不同。代价是关闭 TF32 与确定性注意力后端，吞吐约降 `5%–20%`。

### 4. 生产纪律：不要直接覆盖已验证目录

`all` / `train` / `walkforward` 都会**原地覆盖** `--out-dir` 下的 `final_model.pt`、`oos_scores.npy`、`oos_metrics.csv`、`fold_ic.csv`（`src/strategies/output/` 未被 git 跟踪，覆盖后**无法回滚**）。2026-12-11 的重跑就是这样把 12-09 的旧模型与 21.46% 绩效表覆盖掉的。

推荐流程（`--date-tag` 与自动快照双保险）：

1. 训练时直接加 `--date-tag`：输出目录自动变成 `src/strategies/output/stock_former_20261211`（不带值 = 当天日期，`--date-tag exp1` 用自定义标签，目录已带日期则不重复追加）；
2. 万一仍写进同一个目录，`archive_existing` 会把上一版自动备份到 `history/<时间戳>/`（见 5.1），不会再有"覆盖后无法回滚"；
3. 用 `scripts/compare_sentiment_modes.py`，或直接读 `oos_metrics.csv` 与 `run_manifest.json` 做横向对比；
4. 确认优于现役模型后，再手工把 `final_model.pt` 复制进生产目录（`src/strategies/output/stock_former/`）并同步更新文档里的绩效数字。

### 5. 已落地的两项工程化改进（实验可比 + 集成 IC 口径）

#### 5.1 每次运行自动快照：`run_manifest.json` + `history/`

- **防覆盖**：`walkforward` / `train` / `all` 在写 `--out-dir` 之前，会先把上一版产物（`final_model.pt`、`fold_ic.csv`、`oos_metrics.csv`、`oos_returns.csv`、`oos_yearly.csv`、`oos_scores.npy`、`oos_turnover.csv`、`oos_equity.png`）复制到 `<out>/history/<YYYYmmdd_HHMMSS>/`。2026-12-11 那次"旧模型被原地覆盖、无法回滚"的事故不会再有。
- **可追溯**：同时写 `run_manifest.json`，记录 `git` 短哈希（工作区有未提交改动时带 `-dirty`）、`deterministic` / `compile` 开关、Python / torch / CUDA 版本、GPU 型号、面板形状与起止日期、`n_features` / `n_market`、完整 `config`，以及分阶段指标（`stages.walkforward`、`stages.train_final`）。
- **判据**：比较同一目录下两次运行前，先看 `run_manifest.json` 里的 `git` 与 `deterministic` 是否相同；不同则不是"同条件重跑"，指标差异不能归因于模型。

#### 5.2 验证集 IC 改用集成分数（新增 `val_ic_ens` 列）

- **旧口径问题**：`val_ic` = 每个种子各自"早停最优轮"的验证 IC 再取平均——单模型打分 + 经过早停挑选，与测试集 IC（集成平均分数）口径不一致，因此系统性偏高（本次实测高 `+0.025`）。
- **新口径**：`val_ic_ens` 用**集成平均分数**在验证集上重算 IC，与 `test_ic` 完全同口径，可直接横向对比。
- `fold_ic.csv` 现为 `year, val_ic, val_ic_ens, test_ic, test_icir`；两列都保留，历史结果仍可追溯。
- 说明：`val_ic` 仍用于记录早停过程（它能反映"单模型在验证集上的峰值"），但判断泛化能力请看 `val_ic_ens` 与 `test_ic`。

### 6. 附：`val IC` 只有 0.03–0.06，为什么年化能有 20%

- **IC 的量纲天然很小**：它是"截面相关系数（cross-sectional correlation）"，日频 21 天收益的 IC 能到 `0.03–0.05` 就已经是显著信号。本项目 12 折实测：测试集 IC 均值 `+0.0358`（`t = 5.28`，`11/12` 年为正），验证集 IC 均值 `+0.0608`（`t = 6.86`，`12/12` 年为正）。
- **年化来自"弱信号 × 头部集中 × 满仓 × 复利"**：组合日胜率 `54.35%`，只比抛硬币高 `4.35` 个百分点；但每年 250 个交易日、连续 12 年复利，弱优势会被放大成 `20%+` 年化。
- **单折 val IC 噪声极大**：一折验证集只有 252 天，IC 均值的标准误约 `0.009`，所以训练日志里 `+0.0478 → -0.0492 → -0.0034` 这种逐轮跳动基本是噪声；早停（early stopping）只是在"验证集上运气最好的那一轮"停手，不代表模型能力突跳。
- **val IC 系统性高于 test IC**：本次两者相差 `+0.025`，高出来的是早停选择偏差（用验证集挑轮次，验证集自然偏乐观），判断真实水平请看 test IC 与样本外组合绩效。
- **高年化 ≠ 强信号（重要）**：本次 Sharpe `0.926` 与同池等权 `0.931` 几乎持平，MaxDD `-48.5%` 明显深于等权 `-38.3%`，Calmar `0.429` vs `0.419`——说明 `20.85%` 年化里有相当一部分是**更高波动 / 更高 beta 的暴露**，不是纯 alpha。评价选股模型请优先看 Sharpe / Calmar / 信息比（IR）与分年稳定性，而不是年化。
- **IC 与年化并不同向**：三次重跑分别是 IC `0.0335 → 21.46%`、`0.0345 → 20.49%`、`0.0358 → 20.85%`，IC 升高而年化下降的组合同样存在，两者之间隔着"组合构建 + 换手路径 + 波动"这一层。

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
