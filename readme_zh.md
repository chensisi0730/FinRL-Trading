# FinRL-Trading 中文操作与日常管理指南

本文档汇总了本项目 **四大市场（标普 500、纳斯达克、纽交所、道琼斯）前 20 市值股票 10 年日线/小时线数据管理、历史回测、IB（Interactive Brokers）模拟盘接入及全自动定期买卖系统** 的日常管理命令与说明。

---

## 〇、Conda 环境创建（本机 H100 服务器）

本机 Miniconda 路径为 `/home/dmin/miniconda3`（旧文档里的 `/home/css/miniconda3` 与 macOS 的 `/Users/css/miniconda3` 在本机不存在）。本项目统一使用独立的 `finrl` 环境：

```bash
# 1. 创建环境（Python 3.11，符合 setup.py 的 >=3.11 要求）
source /home/dmin/miniconda3/etc/profile.d/conda.sh
conda create -n finrl python=3.11 -y
conda activate finrl

# 2. 安装与驱动匹配的 PyTorch（本机驱动 580.196.07 / CUDA 13.0）
#    官方源下载 nccl 极慢（约 0.2MB/s），改用清华镜像 + 复用系统已装的同版本二进制库：
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "torch==2.13.0"  # 先装 CPU 版主包（仅作占位）
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
cp -r /usr/local/lib/python3.10/dist-packages/nvidia "$SITE/"          # 复用 CUDA 运行时二进制（py3-none，与 Python 版本无关）
cp -r /usr/local/lib/python3.10/dist-packages/triton "$SITE/"
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --force-reinstall --no-deps \
    /tmp/pip-unpack-*/torch-2.13.0+cu130-cp311-*.whl                    # 替换为 cu130 主包（若本地缓存已被清理，用官方源重下）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple typing-extensions sympy networkx jinja2 fsspec filelock mpmath markupsafe

# 3. 安装项目依赖（finnhub 已从 PyPI 下架且代码未引用，xgb 单独装避免拉 cu12 nccl）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --no-deps xgboost
grep -vE "^(finnhub|xgboost|torch)" requirements.txt > /tmp/req.txt
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r /tmp/req.txt

# 4. 以后所有脚本统一用这个解释器（替换旧文档中的 PY 变量）
PY=/home/dmin/miniconda3/envs/finrl/bin/python
$PY -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
# 预期输出：2.13.0+cu130 True 8
```

> 说明 1：系统自带的 `/usr/bin/python3`（3.10）虽也装了 torch，但版本低于项目要求的 Python 3.11，且路径不稳定；建议始终用上面的 `finrl` 环境。  
> 说明 2：本文档下方各章节中的 `PY=/home/css/miniconda3/bin/python3` 是 macOS 历史路径，在本机请统一改为 `PY=/home/dmin/miniconda3/envs/finrl/bin/python`。  
> 说明 3：环境创建后已实测 `python scripts/run_stockformer_1h.py prepare` 成功（82.8 万根小时线 × 495 只股票，F=24 因子）。  
> 说明 4（共享 GPU 集群注意）：本机 8 张 H100 常被 vLLM（大语言模型推理引擎）等其它进程占用（`nvidia-smi` 可查）。`--hw h100x4` 会用 `nn.DataParallel`（数据并行）复制模型到**所有可见 GPU**，若其中某张卡被占满就会 `CUDA out of memory`（显存不足）。训练前先 `nvidia-smi` 确认空闲卡，用 `CUDA_VISIBLE_DEVICES=0,1,2` 只暴露空闲卡再启动。  
> 说明 5（`h100x4` 单卡显存不足的应对）：`h100x4` 的 `batch_dates=128` 是为 4 卡设计（DataParallel 每卡分到 32 个日期样本），若只暴露 3 张卡每卡分到约 43 个样本，训练激活值会逼近单卡 80 GiB 上限导致 OOM。解决：减小批量 `--batch-dates 64`，并加 `--checkpointing`（激活重计算，用时间换显存）与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（减少显存碎片）。示例：`CUDA_VISIBLE_DEVICES=0,1,2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_stockformer_1h.py train --hw h100x4 --sentiment dsa --batch-dates 64 --checkpointing`。  
> 说明 6（训练能跑、验证才 OOM 的坑）：`--batch-dates 64` 时训练能正常走（4 卡 DataParallel 每卡分到 16 个样本），但每个 epoch 结束的验证 `_val_ic` → `predict` 是在**单卡（GPU 0）**上推理，且 `predict` 的默认推理块是 `batch_dates * 2`（=128），比训练每卡样本大 8 倍，导致验证阶段 `CUDA out of memory`。已修复：`src/stock_former/train.py` 的 `predict` 默认推理块从 `min(128, batch_dates*2)` 改为 `min(32, batch_dates)`，单卡推理用安全小块。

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
PY=/home/dmin/miniconda3/envs/finrl/bin/python   # 本机路径；macOS 上请改成 /Users/css/miniconda3/bin/python3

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
PY=/home/dmin/miniconda3/envs/finrl/bin/python

# 自动并发读取 data/top500_20y_1h/tickers/*_1h.csv，生成 data/stock_former_1h/panel_1h.npz
$PY scripts/run_stockformer_1h.py prepare
```

### 2. 在三台不同电脑上启动小时线模型训练

大模型训练动辄数小时到数十小时，**必须用 `nohup ... > 日志 2>&1 &` 挂到后台**：`nohup`（no hang up，忽略挂断信号）让进程不理会 SSH 断连 / 笔记本合盖时终端发来的 `SIGHUP`（挂断信号），否则网络抖一下训练就白跑。同时把标准输出与标准错误一起重定向到 `logs/` 下的日志文件，事后可直接喂给 `plot_train_curves.py` 画曲线。

```bash
PY=/home/dmin/miniconda3/envs/finrl/bin/python
mkdir -p logs

# ① 在 RTX 5090 (32G) 或 PRO 5000 (72G) 上自动识别显卡做滚动回测 + 最终模型训练
nohup $PY scripts/run_stockformer_1h.py all --hw auto --sentiment dsa \
  --batch-dates 24 \
  --grad-accum 2 \
  --checkpointing \
  > logs/sf_1h_auto_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_auto.pid

# ② 在 H100 上训练 202.8M 模型（--hw h100x4 是「单进程 DataParallel」档，直接 $PY 跑，别配 torchrun）
#    batch_dates=128 是「总批」语义，脚本会自动按可见卡数缩到 96（3 卡时每卡 32 个样本）
#    必须加 --checkpointing（梯度检查点）：202M 的截面注意力激活很大，不开会 OOM（实测主卡 79G 溢出）
CUDA_VISIBLE_DEVICES=0,1,2 nohup $PY scripts/run_stockformer_1h.py train --hw h100x4 --sentiment off --checkpointing --out-dir src/strategies/output/sf_1h_h100 --date-tag > logs/sf_1h_h100_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_h100.pid

# ③ 在 H100 (80G×3 = 240G 总显存) 上用 FSDP（完全分片数据并行）训练 1.21B 或 10.09B（超百亿参数）大模型
#    --date-tag：输出目录自动追加当天日期（如 sf_1h_1b_20261211），多次实验互不覆盖
#    铁律：nproc_per_node = 尽量用满的卡数，且必须等于 CUDA_VISIBLE_DEVICES 里的卡数
CUDA_VISIBLE_DEVICES=0,1,2 nohup torchrun --nproc_per_node=3 scripts/run_stockformer_1h.py train --hw h100x4_1b --sentiment dsa --out-dir src/strategies/output/sf_1h_1b --date-tag > logs/sf_1h_1b_dsa_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_1b_dsa.pid

# 情绪因子消融对照（off = 只用 20 个价量特征，不含 DSA 情绪因子）
CUDA_VISIBLE_DEVICES=0,1,2 nohup torchrun --nproc_per_node=3 scripts/run_stockformer_1h.py train --hw h100x4_1b --sentiment off --out-dir src/strategies/output/sf_1h_1b --date-tag > logs/sf_1h_1b_off_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_1b_off.pid

# 超百亿参数（10.09B）：FSDP FULL_SHARD + 梯度检查点 + 极小单步批次
CUDA_VISIBLE_DEVICES=0,1,2 nohup torchrun --nproc_per_node=3 scripts/run_stockformer_1h.py train --hw h100x4_10b --sentiment dsa --out-dir src/strategies/output/sf_1h_10b --date-tag > logs/sf_1h_10b_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_10b.pid
```

后台任务管理与监控：

```bash
# 1) 实时看进度：每轮打印 loss / val IC / tok/s / 单卡峰值显存
tail -f logs/sf_1h_1b_dsa_20261211.log

# 2) GPU 监控：另开窗口确认利用率与功耗吃满（H100 应接近 700W）
nvidia-smi
watch -n 5 nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv

# 3) 进程存活检查：torchrun 应拉起「1 主进程 + N 个 rank」（3 卡即 4 个进程）
ps aux | grep run_stockformer_1h.py | grep -v grep

# 4) 正常停止：torchrun 收到 SIGTERM 会连带收起各 rank 子进程
kill $(cat logs/sf_1h_1b_dsa.pid)

# 5) 兜底清理（确认没有其它实验在跑再用）
pkill -f run_stockformer_1h
```

**异常判断**：`tail -f` 长时间（超过单轮耗时）无新行、进程数骤减（≠ `1 + N`）、或日志出现 `OOM` / `CUDA error` / `Traceback` 即为异常中断。中断后**不要重跑**，用 `--resume` 接着训（见 Q4.5），已训轮数存于 checkpoint 的 `epochs_done` 字段，不会从头再来。

> 若训练机还会被更强制的断开策略杀会话（如运维定时清理空闲终端），把 `nohup` 换成 `setsid nohup ...` 让进程脱离当前会话（session）即可；代价是 PID 文件里的号可能不是最终进程号，清理时改用 `pkill -f`。

> **输出目录按日期命名**：`--date-tag` 不带值时追加当天日期 `_YYYYMMDD`（如 `sf_1h_1b_20261211`），也可传自定义标签（`--date-tag exp1` → `sf_1h_1b_exp1`），目录已带日期后缀时不重复追加；`signal` / `rebacktest` / `execute` 不用写日期，会自动定位同名目录下**最新**的日期目录。

### 3. 小时线多空信号推理与 IBKR（盈透证券）模拟盘执行（做空硬上限 3 成）
```bash
# 生成 7 成做多 + 3 成做空（空头比例硬封顶 30%）的小时线最新权重
$PY scripts/run_stockformer_1h.py signal --sentiment dsa --short-ratio 0.30 --short-k 6

# 联动盘前大模型重大利空排雷 + IB 模拟盘（端口 4002）预览调仓单
$PY scripts/run_stockformer_1h.py execute --pretrade-veto --allow-short --short-ratio 0.30 --dry-run --budget 100000 --ib-port 4002
```

### 4. 训练曲线可视化（loss / val IC）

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

### 5. 1.21B FSDP 实测记录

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

> **2026-12-12 续训（已完成 40 轮）**：因首训欠拟合（仅 6 轮即被 `patience=5` 早停），改为 `--resume --epochs 40 --patience 40` 从 6 轮 best 权重续训满 40 轮（日志 `logs/sf_1h_1b_40ep_20261212.log`）。**最终 best val IC=+0.0343（第 32 轮）**，较首训 6 轮的 0.0224 提升约 53%，训练 loss 一路降到 `-0.7641` 且 val IC 后期稳定在 0.033 附近未回落——**证明首训的 `patience=5` 过早停止，1.21B 需要更多轮次收敛**。为此新增 `--resume`（断点续训）与 `--patience`（早停控制）两个开关，详见 Q4.5。

> **2026-12-12 数据扩容 + 48h 训练（进行中）**：1h 面板从 5 年（`D=8285`、`N=495`）扩容到 **20 年（`D=34970`、`N=499`，2007-01 ~ 2026-12）**，训练集从 6284 涨到 **32883（约 5.2 倍）**，补齐了「1.21B 参数数据不足」的短板。已从头重训（非 resume），`--epochs 55 --patience 55` ≈ 48 小时，输出目录 `sf_1h_1b_20261212`，日志 `logs/sf_1h_1b_20y_20261212.log`。

### 6. 202M（h100x4）三种子实测记录

同日用 `--hw h100x4`（`d=1024`、12+4 层、`ensemble=3`）在 3 卡 H100 上训练 202.8M 模型（日志 `logs/sf_1h_h100_20261211.log`）。**必须加 `--checkpointing`**，否则截面注意力激活会把主卡撑爆（实测无 ckpt 时 GPU 0 溢出 79 G）。单卡峰值 58.5 GiB，吞吐 0.71M tok/s，产物 `final_model.pt` 2.3 GB。

| 种子 | 最优 val IC | 最优轮次 | 实际轮次（早停） |
| :--- | ---: | ---: | ---: |
| s0 | +0.0129 | 6 | 11 |
| s1 | +0.0358 | 9 | 14 |
| s2 | +0.0270 | 8 | 13 |
| **三种子均值** | **+0.0252** | — | — |

结论：三种子均值 0.0252 高于 1.21B 版的 0.0224，且 s1 单种子做到 0.0358（第 9 轮才见顶，曲线健康）。印证「小时线上 495 股 × 5 年数据喂不饱 1B 参数，202M + 多种子集成是更划算的配置」。但 0.025 量级的截面 IC 仍偏弱，下一步提升应着眼**特征 / 标签 / 正则**（降 `--lr`、加 `weight_decay`、引入更强因子），而非堆参数或堆轮次。（**2026-12-12 更正**：1.21B 训满 40 轮后 best IC 达 0.0343，已反超 202M 三种子均值 0.0252、逼近 s1 单种子 0.0358，说明在充分训练下「堆轮次」依然有效，早停过激会错杀大模型。）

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
python scripts/run_stockformer.py train --horizon 60 --lookback 126 --rebalance-days 60
```

### Q2：`signal` 报 `FileNotFoundError: final_model.pt`？

`signal`（推理最新信号）需要先有训练好的模型，而 `final_model.pt` 只在训练完成后由 `train_final` 保存。执行顺序必须是：`prepare`（建面板）→ `train`/`all`（训练并保存模型）→ `signal`（加载模型推理）。缺了训练一步就会报文件不存在。

### Q3：训练报 `CUDA out of memory` 怎么办？

分两种情形，见第〇章说明 4/5/6：

1. **显存被其它进程占满**：本机 8 张 H100 常被 vLLM（大语言模型推理引擎）等进程占用，`--hw h100x4` 的 `nn.DataParallel`（数据并行）会复制模型到所有可见 GPU，撞上被占满的卡就 OOM。先 `nvidia-smi` 确认空闲卡，用 `CUDA_VISIBLE_DEVICES=0,1,2,3` 只暴露空闲卡。
2. **`batch_dates` 过大**：`h100x4` 的 `batch_dates=128` 按 4 卡设计，卡少时每卡样本变多。解决：`--batch-dates 64` + `--checkpointing`（激活重计算，用时间换显存）+ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（减少碎片）。
3. **训练能跑、验证才 OOM**：验证 `_val_ic` → `predict` 在单卡（GPU 0）推理，而 `predict` 默认推理块是 `batch_dates*2`（比训练每卡样本大数倍），导致验证阶段显存溢出。已修复：`src/stock_former/train.py` 的 `predict` 默认推理块改为 `min(32, batch_dates)`。

### Q4：`h100x4` 的 `epochs` 是多少？能改吗？

`h100x4` 的 1 小时线配置默认 `epochs=18`、`ensemble=3`（3 个种子）。要改可用 `--epochs 数字` 覆盖。注意有早停（early stopping）机制 `patience=5`：验证 IC 连续 5 个 epoch 不涨就提前停，实际跑的 epoch 可能少于设定值。

### Q4.5：如何强制训满 N 轮 / 断点续训？

`h100x4_1b`（1h）档位已把默认 `epochs` 提到 `40`、`patience=40`（`patience ≥ epochs` 时等价于关闭早停）。两个新增开关：

- `--patience N`：早停耐心值；`--patience 0` 或 `≥ epochs` 时禁用早停，强制训满 `--epochs` 轮。
- `--resume`：从 `--out-dir` 下的 `final_model.pt` 断点续训（恢复 best 权重 + 已完成轮数 `epochs_done`）；checkpoint 缺失或无 `state_dicts` 时自动回退为从头训练。

续训示例（**必须指向已含 checkpoint 的目录**，且 `--hw`/`--sentiment` 与上次一致，否则形状不匹配）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 scripts/run_stockformer_1h.py train \
  --hw h100x4_1b --sentiment dsa \
  --out-dir src/strategies/output/sf_1h_1b_20261211 \
  --resume --epochs 40 --patience 40
```

> 续训时 `--out-dir` 直接给带日期的目录（如 `sf_1h_1b_20261211`），不要再叠加 `--date-tag`（那会生成新日期目录、找不到旧 checkpoint）。

### Q5：如何后台训练、避免误触 Ctrl+C 中断？

前台跑一旦误按 `Ctrl+C`（`KeyboardInterrupt`）就前功尽弃。用 `nohup` 挂到日志（注意先 `mkdir -p logs`，否则日志重定向会因目录不存在而 `Exit 1`）：

```bash
cd /home/dmin/gen-ego-world/ib/FinRL-Trading
mkdir -p logs
source /home/dmin/miniconda3/etc/profile.d/conda.sh
conda activate finrl
nohup env CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/run_stockformer_1h.py train --hw h100x4 --sentiment dsa \
  --out-dir src/strategies/output/sf_1h_h100 --date-tag --batch-dates 64 --checkpointing \
  > logs/sf_1h_train.log 2>&1 &
tail -f logs/sf_1h_train.log   # 实时看进度
```

### Q6：`torch.AcceleratorError: CUDA error: invalid device ordinal`？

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
