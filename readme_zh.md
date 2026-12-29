# FinRL-Trading 中文操作与日常管理指南

本文档汇总了本项目 **四大市场（标普 500、纳斯达克、纽交所、道琼斯）前 20 市值股票 10 年日线/小时线数据管理、历史回测、IB（Interactive Brokers）模拟盘接入及全自动定期买卖系统** 的日常管理命令与说明。

> **文档分工（三份，别混用）**
>
> | 文档 | 内容 | 适用机器 |
> | :--- | :--- | :--- |
> | **`readme_zh.md`（本文件）** | 通用流程：数据下载、策略与情绪开关、组合回测、结果复现性、术语表 | 任意 |
> | `readme_zh copy5090.md` | 本机定制：单卡命令、本机实测基线、OOM 调整顺序 | `RTX 5090` 32G 单卡 |
> | `readme_zh_pro5000.md` | 单卡 72G：更大窗口（日线 `lb=80`、1h `lb=224`）、日线 5 种子集成 | `RTX PRO 5000` 72G 单卡 |
> | `readme_zh_h100.md` | 多卡训练：conda + torch 2.13 环境、`DataParallel` / `FSDP`、1.21B 实测、多卡排障 | `4×H100 80G` 服务器 |

---

## 〇、运行环境

本项目要求 **Python >= 3.11** + **PyTorch >= 2.0**，并按 `requirements.txt` 安装依赖；`torch` 必须与本机 CUDA 驱动匹配。

```bash
# 通用安装（在项目根目录执行）
pip install -r requirements.txt

# 若 finnhub 已下架 / xgboost 拉错 nccl，可按需排除后单独装：
grep -vE "^(finnhub|xgboost|torch)" requirements.txt > /tmp/req.txt
pip install -r /tmp/req.txt
```

两台机器的**具体**搭建方式不同（解释器路径、torch 版本、镜像与代理都不一样），请看对应文档：

| 机器 | 环境文档 | 要点 |
| :--- | :--- | :--- |
| 本机 `RTX 5090` 32G 单卡 | `readme_zh copy5090.md` 第〇章 | 直接用 base 环境 `/home/css/miniconda3/bin/python3`（Python 3.13 + torch 2.7.0+cu128），无需新建环境 |
| `4×H100 80G` 服务器 | `readme_zh_h100.md` 第一章 | `conda create -n finrl python=3.11` + torch 2.13.0+cu130（含清华镜像、复用已装 nvidia 二进制的步骤） |

> 共性提醒：系统自带的 `/usr/bin/python3` 通常没有 torch 或版本过低，跑本仓库脚本务必用对应文档指定的解释器；`$PY` 在本文各命令中统一指该解释器。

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
/Users/css/miniconda3/bin/python3 scripts/ib_auto_trader.py start --cadence daily --market sp500 --timeframe 1h --top-n 10 --budget 100000 --order-type market --ib-port 4002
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

### 7. IB 期货手工试单与权限体检（`scripts/ib_futures_trade.py`）

股票用 `Stock(SMART)`，期货必须是「真实清算所 + 合约月份」，两者不能混用，
所以这个脚本**独立于 `src/trading/ib_manager.py`**（后者只做股票，改它会把期货合约塞进股票主链路）。

```bash
PY=/home/css/miniconda3/bin/python3

# 1) 五项体检（合约链 / 行情订阅 / 历史深度 / 一手保证金 / 账户资金），不下单
$PY scripts/ib_futures_trade.py check --symbol MES

# 2) 报价 + 保证金/佣金/杠杆预估
$PY scripts/ib_futures_trade.py quote --symbol MES

# 3) 试单：默认 dry-run 只打印计划
$PY scripts/ib_futures_trade.py order --symbol MES --side buy --qty 1

# 4) 真下单（一手微型标普，限价让 0.5% 保证成交）
$PY scripts/ib_futures_trade.py order --symbol MES --side buy --qty 1 \
    --order-type limit --limit-offset-pct 0.5 --execute

# 5) 看持仓 → 平仓（平仓同样默认 dry-run）
$PY scripts/ib_futures_trade.py positions --symbol MES
$PY scripts/ib_futures_trade.py close --symbol MES --execute
```

- **端口自动探测**：优先读 `~/Jts/jts.ini` 的 `LocalServerPort`（本机实测是 **4000**，不是常见的 4002），
  并用同文件 `[Logon] tradingMode`（`p`=paper 模拟盘 / `l`=live 实盘）判断是不是真钱账户；
  非模拟盘必须显式加 `--allow-live`。
- **安全护栏**：`order`/`close` 不加 `--execute` 一律 dry-run；`--max-qty` 默认 5 张，防止手滑。
- **先拿微型合约练手**：`MES`（微型标普，乘数 5 美元/点，1 张保证金约 1.5k）、`MNQ`、`MYM`、`M2K`、`MGC`、`MCL`。
  标准合约 `ES`/`NQ` 一张保证金 1.5~3 万美元，别拿来试单。
- **期货与股票的四个关键差异**：① 没有「股」，`--qty` 是合约张数（contracts）；
  ② 可以做空，直接 `sell` 开仓，不需要借券（no borrow）；③ 有到期日，不能持有到第一通知日（first notice day），
  脚本默认「距到期不足 10 天自动跳下一月」（`--days-before-expiry`）；
  ④ 交易时段是 Globex 近 23 小时（周日至周五 18:00–17:00 美东），不是 9:30–16:00。
- **关于「先交易才能开放更多数据」**：IB 的历史数据深度**不由交易量决定**，由「市场数据订阅（Market Data Subscription）」
  和「合约链保留期（约 2 年）」决定；但确实有两条真实的联动：① 当月佣金达到豁免门槛后，
  非专业用户的行情订阅费可被豁免（相当于长期免费拿到该市场数据）；② 空账户/新账户的部分实时数据包需要先订阅才可用。
  所以「先下一笔」的正确价值是：**验证期货权限真的通了 + 产生佣金触发行情费豁免**，而不是解锁 20 年历史。

---

## 二、10 年历史回测与手动模拟盘调仓命令

核心回测与手动调仓脚本：`scripts/run_top20_backtest_and_ib_paper.py`

### 1. 一键运行四大市场 × 双周期（10 年日线 `1d` + 10 年小时线 `1h`）全量回测（仅预览，不下单）
```bash
/Users/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --market all --timeframe both --trade-market sp500 --trade-timeframe 1h --budget 100000
```

### 2. 指定单一市场回测并实际提交调仓订单至 IB 模拟盘
```bash
# 预览调仓计划（dry-run，不实际下单）
/Users/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --market nasdaq --timeframe 1d --trade-market nasdaq --trade-timeframe 1d --budget 100000

# 确认无误后加 --execute 实际向 IB 模拟盘提交订单
/Users/css/miniconda3/bin/python3 scripts/run_top20_backtest_and_ib_paper.py --market nasdaq --timeframe 1d --trade-market nasdaq --trade-timeframe 1d --budget 100000 --order-type market --execute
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
   - **GUI 回退填表的进程名坑**：IBC 直接拉起的 Gateway 进程名是 `java`（经 `.app` 打开才是 `JavaApplicationStub`），`scripts/ib_gateway_login.py` 原先写死后者在 IBC 场景下会找不到窗口、密码填不进去，卡在登录界面等人工。现已改为启动时自动识别两种进程名；且登录成败仍以 `ensure_ib_gateway.sh` 的「连通 + 真实返回历史数据」为准，登录界面卡住时看门狗只会一直打「等待 IB Gateway 登录」日志。
5. **下载多品种期货分钟线（`scripts/download_futures_5m.py`，支持 1m / 5m / 15m）**
   ```bash
   # 5 分钟 × 2 年（RTH 常规时段 / ETH 全时段）
   /Users/css/miniconda3/bin/python3 scripts/download_futures_5m.py --start 2024-12-01
   /Users/css/miniconda3/bin/python3 scripts/download_futures_5m.py --start 2024-12-01 --eth --out-dir data/futures_5m_eth

   # 15 分钟 × 20 年（单次请求上限 6 个月）
   /Users/css/miniconda3/bin/python3 scripts/download_futures_5m.py --bar-size "15 mins" --chunk-duration "6 M" \
       --start 2006-12-01 --eth --out-dir data/futures_15m_eth

   # 1 分钟 × 半年（单次请求上限 1 天）
   /Users/css/miniconda3/bin/python3 scripts/download_futures_5m.py --bar-size "1 min" --chunk-duration "1 D" \
       --start 2026-06-01 --eth --out-dir data/futures_1m_eth
   ```
   - **品种覆盖（36 个）**：股指（ES/NQ/YM/RTY）、能源（CL/NG/RB/HO/BZ）、金属（GC/SI/HG）、国债（ZB/ZN/ZF/ZT/UB/TN）、农产品（ZC/ZS/ZW/ZM/ZO/KE/DA）、牲畜（LE/HE）、微型合约（MES/MNQ/MYM/M2K/MGC/MHG/MBT/MET）、木材（LBR）。模拟账户实测 34 个可下，仅外汇期货（6E/6B）、VX、FC/ALI/SIL、SR3/SR1（SOFR）无合约定义，探测阶段自动跳过。
   - **粒度与回溯上限**：IB 的「单次请求时长上限」随粒度变细而缩短——5 分钟约 1 个月、15 分钟约 6 个月、1 分钟仅 1 天。脚本用 `--bar-size` + `--chunk-duration` 两个参数配合翻页，空页回退步长自动等于单次请求时长（按天翻页时空页容忍 3 次，以跳过周末与节假日）；每合约最大翻页数按窗口长度动态计算。
   - **硬限制：回溯深度受合约链约束**。IB 只保留约 2 年的历史合约定义，所以「15 分钟 × 20 年」实际拿不到 20 年：主力品种（NG/GC/CL/ZC）能到 2019~2020，多数 2022~2024，指数类（ES/NQ/YM/RTY）仅 2023 年起。这不是粒度问题，换更细的粒度不会更早。
   - **输出**：`data/futures_{5m,5m_eth,15m,15m_eth,1m,1m_eth}/tickers/{SYM}_{label}.csv` + 合并总表 `futures_combined_{label}.csv` + 元数据 `metadata_futures_{label}.csv`，列结构含 `contract_month` 合约段标记，时间轴 UTC 无时区，支持断点续传（窗口交易日覆盖率 ≥75% 判定已覆盖）。
   - **架构**：与 `download_index_futures_1h.py` 同套「逐月合约拼接」。**远月合约在非主力窗口没有分钟数据**（返回空属正常），必须取各合约临近到期的窗口拼接，不支持对连续合约指定终点回溯（错误 10339）。
   - **并行禁忌**：同一时刻只能有一个进程请求期货历史数据，否则后来者全被拒为 Error 200 `No security definition`（连主进程刚成功过的合约也一样）。多轮次下载必须用 `pgrep -f download_futures_5m` 串行排队，不要并发。
   - **会话冲突（Error 162）**：IB 只允许一个「交易类」会话，手机 App 或另一台电脑登录后，本地网关的历史行情会被全局封禁——表现为请求 90~180 秒无响应、返回 0 根，`reqContractDetails`（不依赖数据场）却正常。此时本地重登无效，必须让外部设备登出。
   - **⚠️ 数据场断裂（最常见，先查这个）**：若日志出现 `2103 Market data farm connection is broken:usfarm`、`2105 HMDS data farm connection is broken:ushmds`，说明网关连不上美国行情服务器，股票历史数据全超时、期货历史数据报 `Error 200 No security definition`（`reqContractDetails` 仍正常）。**根因通常是 Clash / Surge 等代理的 TUN 虚拟网卡劫持**——它把网关到 IB 美国数据场（4001 端口）的连接转给只支持 443 的代理节点，于是 `api.ibkr.com:443` 通、数据场全断。**处置：退出代理软件**（Clash 菜单 → 退出），重启网关后 `2106 HMDS data farm connection is OK:ushmds` 即恢复。同时网关不应配代理（`~/Jts/jts.ini` 的 `[Communication]` 段删掉 `HttpProxyHost`/`HttpProxyPort`，China 区直连 `mcgw1.ibllc.com.cn:4001` 即可）。判据口诀：`apachmds` OK 但 `ushmds` broken ⇒ 美国通道被劫持，不是账号问题。
   - **`ensure_ib_gateway.sh` 误杀坑**：其 `api_ok` 探活只给 40 秒，Gateway 冷启动到数据场就绪常需 1~3 分钟，会把刚登录成功的健康网关 SIGTERM 掉（IBC 日志会留下 `Login has completed` 紧接 `exit status 143` 的证据）。冷启动场景请直接调 `~/ibc/gatewaystartmacos.sh -inline` 并给足预热时间，别用该脚本判活。
   - **换月复权（比例式向后复权 / Ratio Back-Adjustment）**：原始拼接数据中 `adj_close == close`，换月点存在合约展期跳空（ES 约 1~3%、天然气 NG 高达 47%）。独立复权模块 `src/data/futures_roll_adjust.py` 保留原始 `open/high/low/close` 不变，仅基于换月比例因子 `new_open / previous_close` 从最新合约反向累乘重算 `adj_close`（最新 K 线 `adj_close == close`，严格幂等，且保证历史价格恒正）。`download_futures_5m.py` 与 `download_index_futures_1h.py` 已接入自动复权；存量数据可随时用以下命令预览或批量修复：
     ```bash
     /home/css/miniconda3/bin/python3 scripts/fix_futures_roll_adjustment.py --dry-run
     /home/css/miniconda3/bin/python3 scripts/fix_futures_roll_adjustment.py
     ```

6. **下载期货连续合约 20 年日线（`scripts/download_futures_daily_20y.py`）**

   ```bash
   # 全部 33 个品种，默认 2000-01-01 起（日线，Yahoo 数据源，不需要 IB 网关）
   /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py

   # 只下主力 8 个品种 / 指定区间 / 全量重建 / 走本地代理
   /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py --symbols ES,NQ,CL,GC,ZN,HG,SI,ZC
   /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py --start 2006-01-01
   /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py --fresh
   /home/css/miniconda3/bin/python3 scripts/download_futures_daily_20y.py --proxy http://127.0.0.1:7890
   ```

   - **与 IB 脚本的本质区别**：完全走 Yahoo（`ES=F` 这类连续合约），**不依赖 IB Gateway**，所以不受「合约定义只保留 2 年」和 pacing 限流约束，能直接拿到 20 年以上日线。
   - **实测覆盖（2026-12）**：33 个品种全部下载成功，共 178177 行。满 20 年（≥4500 行）的有 **24 个**：ES/NQ/YM/CL/NG/RB/HO/BZ/GC/SI/HG/PL/ZB/ZN/ZF/ZT/ZC/ZS/ZW/ZM/KE/ZO/LE/HE；历史不足的 9 个是上市较晚——RTY（2017-07）、MES/MNQ/MYM/M2K（2019-05）、MGC（2010-10）、UB（2010-01）、TN（2010-10）、LBR（2022-08）。`MHG`/`MBT`/`MET` 在 Yahoo 只有 1 行无效数据，`DA` 返回 404，已从默认清单剔除。
   - **⚠️ 未做换月复权（roll adjustment），这是最重要的一条**：Yahoo 连续合约是「拼接但未复权」，用 `ES=F / SPX` 基差逐年对照实测（2000 年 1.016、2015 年 0.994、2026 年 1.000）证明它始终是原始近月价，没有向后复权。因此**禁止直接使用 `close`/`adj_close` 的价格水平**做回归或排序，只应用收益率、21/63 日动量（跳空被摊薄）或自行比率回填。`adj_close` 列等于 `close`，仅为保持与 `data.py` 的列契约一致，不代表已复权。
   - **跳空严重程度**：股指类（ES/NQ/YM/RTY）换月窗口效应实测 0.99~1.01 倍，几乎可忽略；能源与农产品（CL/NG/ZC/ZS）升贴水大，跳空更明显，做这些品种的特征时务必只用动量。反面证据：`CL` 序列最低价 `-37.63`（2020-04-20 WTI 负油价），说明保留的是原始结算价。
   - **日历对齐**：期货含周日夜盘与节假日电子盘，行数（约 6600）多于股票日线（5029）。实测与股票日历交集占比 **99.9%**，但下游仍须 `reindex` 到股票交易日历再 `ffill(limit=3)`，参考 `src/stock_former/data.py` 中 SPY 的处理。
   - **用途定位**：期货只能进 `market` 通道（市场状态），**不能当个股特征塞进 `feats`**——`feats` 做的是每天 499 只股票的横截面 z-score，期货 24 小时交易、合约乘数不同、与股票不构成同一可比横截面，混进去会污染排序。

7. **下载 SEC EDGAR 8-K / 6-K 重大事件公告（`scripts/fetch_edgar_8k.py`，2004 年至今、官方免费、零大模型成本）**

   ```bash
   # 冒烟测试（3 只票，只统计不写库；探针运行只写 run_summary_probe.json，不会覆盖正式汇总）
   /home/css/miniconda3/bin/python3 scripts/fetch_edgar_8k.py --tickers AAPL,KO,MSFT --start 2015-01-01 --dry-run

   # 正式全量：标普 500 历史成分股 ∪ StockFormer 面板，含外国发行人的 6-K，2004 年至今
   /home/css/miniconda3/bin/python3 scripts/fetch_edgar_8k.py --start 2004-01-01 --include-6k

   # 只装 ticker→CIK 映射表，先看覆盖率（不下载任何公告）
   /home/css/miniconda3/bin/python3 scripts/fetch_edgar_8k.py --map-only

   # 增量补抓：只跑 CSV 里「一条记录都没有」的代码
   /home/css/miniconda3/bin/python3 scripts/fetch_edgar_8k.py --start 2004-01-01 --include-6k --only-missing

   # 抓 EX-99 新闻稿正文，并留空分数交给 qwen3.8 打分（只建议近 2–3 年，正文抓取请求量大）
   /home/css/miniconda3/bin/python3 scripts/fetch_edgar_8k.py --start 2024-01-01 --fetch-text --text-items 2.02,8.01 --no-rule-score
   /home/css/miniconda3/bin/python3 scripts/build_news_sentiment_features.py --skip-fetch

   # 只补正文（不重新遍历申报索引，可断点续跑、按时间段分批；已入库记录一次只抓正文）
   # --mark-unscored：把规则分为 0 的中性记录清空分数（交给 qwen3.8 按正文打分，硬事件规则分保留）
   /home/css/miniconda3/bin/python3 scripts/fetch_edgar_8k.py --text-only \
       --text-start 2024-01-01 --text-end 2026-12-14 --text-workers 4 --requests-per-second 8 --mark-unscored
   /home/css/miniconda3/bin/python3 scripts/build_news_sentiment_features.py --skip-fetch
   ```

   - **默认只落元数据，不落正文**：`articles` 表里 `title/summary` 是「item 编号 + 中文释义 + accession」，`url` 指向 SEC 上的申报首页（`primaryDocument`），`sentiment_score` 是 item 规则分——**公告正文默认不下载**（266642 条里 0 条含正文）。要正文需显式加 `--fetch-text` 或 `--text-only`；一条 8-K 需要 2 次请求（`index.json` 找 EX-99 附件 + 取附件正文），6-K 直接取 `primaryDocument` 只需 1 次。全量补 2004–2026 约 24 小时，近 3 年（2024–2026，约 3.4 万条）约 2–4 小时，建议分批（`--text-start/--text-end/--text-max`）。**送 LLM 打分时**：EDGAR 正文会先去掉 `EX-99.1 xxx.htm ... Exhibit 99.1` 开头套话，再截取前 **700 字符**（普通新闻仍为 160 字符），避免财报数字被 SEC 封面套话截掉；`--rebuild-features` 走 `news_features.build_news_features_for_panel` 重建 `news_features.npz`。

   - **为什么选 8-K**：8-K（Current Report，重大事件即时报告）是美股**唯一强制、结构化、免费**的事件披露渠道，事件发生后 4 个交易日内必须申报，且申报头部自带 **item 编号**（`2.02` 经营业绩、`2.01` 并购完成、`5.02` 高管变动、`1.03` 破产、`4.02` 财务重述、`3.01` 退市通知……）。**item 编号本身就是事件标签**，所以规则打分不需要大模型、零 token 成本，也没有版权问题。
   - **为什么还要 6-K**：6-K（Report of Foreign Private Issuer，外国私人发行人报告）是 ASML / AZN / BP / BTI / BUD / CCEP 这类 ADR 的披露表单，它们**只报 6-K 不报 8-K**；不开 `--include-6k` 这些公司 20 年里一条事件都没有。6-K 没有 item 编号，统一按中性事件 `foreign_6k` 入档（有 6.6 万条）。
   - **数据链路（全部官方接口）**：`company_tickers.json`（代码→CIK）→ 已退市代码用 EDGAR 公司检索 Atom 兜底 → `data.sec.gov/submissions/CIK##########.json`（仅含最近约 1000 条）→ 再顺 `filings.files[]` 继续拉 `-submissions-00N.json` 历史归档，**不拉归档文件就只能覆盖最近 5–8 年**。
   - **实测（2026-12，`--start 2004-01-01 --include-6k`）**：股票池 = 标普 500 历史 983 ∪ 面板 499 = **1124 个代码** → **866 家**解析出 CIK（258 个未解析，多为 2010 年前退市、EDGAR 已无代码记录，可写 `ticker_cik_override.csv` 人工补全）→ **864 家**命中，共 **266642 条**（8-K 200975 + 6-K 65667），2004–2026 每年 8400–13400 条；训练面板覆盖 **499/499**。落 `edgar_8k_filings.csv`（64 MB）并写入 `news_sentiment_cache.sqlite`（`source='sec_edgar_8k'`、`model='edgar_8k_items_rule_v1'`，库 309 MB）。全程 2361 次请求、约 42 分钟。
   - **时点口径（防前视）**：`acceptanceDateTime` 官方标 `Z` 但实际是**美东时间**，脚本按美东解析，再用 16:00 收盘规则算 `effective_date`（收盘后披露顺延下一交易日、周末顺延到周一），与 `llm_sentiment.align_to_trading_date` 完全同一口径。
   - **规则分只给方向明确的硬事件**：破产/退市通知/财务重述/重大减值/网络安全事件给强负面并置 `severe_negative`（全量 1377 条），并购完成、重大协议偏正面；`2.02` 业绩、`8.01` 其他事件与全部 6-K 不含涨跌方向，规则分给 0（中性低置信度），要方向就配 `--fetch-text` 抓 EX-99 新闻稿正文再交给 qwen3.8。
   - **限速与合规**：SEC 上限 10 请求/秒，默认 `--requests-per-second 5`；必须带可联系 `User-Agent`（读环境变量 `SEC_USER_AGENT`，默认值是带邮箱的占位串，**正式使用请改成自己的邮箱**）。脚本启动时会**自动加载仓库根目录 `.env`**（`override=False`，命令行 `export` 优先；系统 python3.10 没装 python-dotenv 时用内置极简解析兜底），所以把 `SEC_USER_AGENT=FinRL-Trading/1.0 (personal research; contact: 你的邮箱)` 写进 `.env` 即可，不用每次导出；也可用 `--user-agent "..."` 临时覆盖。
   - **覆盖率审计**：每次运行写 `coverage_audit.csv`（每代码的 CIK / 条数 / 最后日期 / `ok|thin|no_filing` 标记），零记录或 <20 条的代码直接列出，便于人工核对映射后写进 `ticker_cik_override.csv`。
   - **⚠️ 三个会「让数据量莫名其妙变小」的坑（都已修）**：
     1. **成分股表是快照表**：`sp500_historical_constituents.csv` 只到 2026-04-17，拿它当窗口上界会把快照日之后所有申报判成「已出指数」而丢掉；更糟的是有的代码窗口极窄（BUD 只有 2004–2008，而它的 6-K 全在 2016 年后），**按在册区间过滤事件会把真事件筛光**。现在默认**不按在册窗口过滤**（要开用 `--membership-window`），股票池也改为「标普 500 历史 ∪ 面板」，窗口只用来做跨表对齐。
     2. **官方映射会指向新设控股壳**：`company_tickers.json` 把 XOM 指到了 2026 年新设的 ExxonMobil Holdings Corp（仅 6 条 8-K），真正的 Exxon Mobil Corp 是 CIK 34088（328 条）。已写进 `ticker_cik_override.csv`，覆盖表优先级最高。
     3. **探针运行会覆盖产物**：早期版本的 `--tickers AAPL` 冒烟测试把 `run_summary.json` 和 `ticker_cik_map.csv` 刷成了单只股票版本（看起来像"只抓到 59 条"）。现在映射表**只增不覆盖**、探针运行写 `run_summary_probe.json`，且能自动从 `edgar_8k_filings.csv` 回收映射缓存。
   - **断点友好**：`ticker_cik_map.csv` 作为下次运行的缓存复用（兜底解析 258 个退市代码约 8 分钟，复用后秒过）；`refresh_raw_content` 保证重复运行只在拿到更长正文时覆盖，不会把已抓正文清空。
   - **SEC 大模型打分与特征对齐升级（2026-12-24）**：
     - `src/stock_former/sec_event_features.py` 已兼容大模型标签（`earnings` + 标题含 `2.02` 自动并入财报窗口、`mna` 与 `severe_positive=1` 并入空头防逼空利好催化、负面 `regulatory`/`legal` 并入治理风险），日线 `sec_event_features.npz` 与小时线 `sec_event_features_1h.npz` 已重建生效；
     - `src/stock_former/llm_sentiment.py` 新增 `clean_sec_filing_summary`（剥离 SEC 封面法律套话与 `Form 20-F/40-F` 复选框，保留实质 `文件描述` 与 `700` 字符核心正文）及 SEC 专用紧凑提示词 `SEC_COMPACT_BATCH_SYSTEM_PROMPT`（要求识破 PR 套话、严抓稀释/违约/指引下调）；
     - 后续本地模型空闲时，可用 `scripts/score_edgar_text.py --mark-rescore-zero --mark-rule-with-body --rebuild-features` 一键重打历史封面截断的 `0.0/general` 记录及已有正文的规则分记录（当前实测可升级 `39,936` 条，建议与 FNSPID 错峰运行）。

8. **灌入 FNSPID 历史金融新闻、去重并用 `.env` 本地大模型错峰批量打分（`scripts/import_news_archive.py` + `scripts/dedupe_news_cache.py` + `scripts/score_fnspid_news.py`）**
   ```bash
   # ① 全量灌入 22 GB FNSPID 归档（不按现有 499 股过滤、不截断每日条数，支持未来扩至 1000+ 股票池，约 14 分钟）
   /home/css/miniconda3/bin/python3 -u scripts/import_news_archive.py \
       --universe all --max-per-ticker-day 0 --no-dedupe --start 1999-01-01

   # ② 如曾多次用不同哈希模式重复灌库，可一键按 (source, ticker, effective_date, title) 安全去重（100% 保留已打分记录）
   /home/css/miniconda3/bin/python3 -u scripts/dedupe_news_cache.py --source fnspid

   # ③ 错峰串行打分（切忌同时启动多个打分进程抢占同一本地模型服务导致超时降速）：
   #    先收尾高信噪比 SEC EDGAR 8-K/6-K，再自动接力 FNSPID 499 股核心训练面板（每日每只股票优先打摘要最长的 2 条）
   nohup bash -c '
     /home/css/miniconda3/bin/python3 -u scripts/score_edgar_text.py \
       --batch-size 16 --llm-workers 2 --rebuild-features && \
     /home/css/miniconda3/bin/python3 -u scripts/score_fnspid_news.py \
       --source fnspid --universe panel --max-per-ticker-day 2 \
       --batch-size 20 --llm-workers 2 --rebuild-features
   ' >logs/news_llm_pipeline.log 2>&1 &

   # 随时按已打完的部分年份先重建 news_features.npz 用于训练（不中断后台打分）
   /home/css/miniconda3/bin/python3 scripts/build_news_sentiment_features.py --skip-fetch --skip-score --merge-panel
   ```
   - **全量灌库与去重实测（2026-12-21）**：扫描 `nasdaq_exteral_data.csv` 共 `15,549,299` 行，覆盖 **`8,540` 只美股代码**（`2007-01-03 ~ 2024-01-09`）；经 `scripts/dedupe_news_cache.py`（耗时 `32.1s`）清理历史两次不同哈希模式导入产生的 `962,675` 条重复行后，保留唯一 FNSPID 新闻 **`5,542,759` 条**（全部已打分记录零丢失）。其中当前 499 股训练面板覆盖 `1,255,271` 条唯一新闻，按 `--universe panel --max-per-ticker-day 2` 优先打分需处理 **`778,214` 条**（较全量 650 万条减少 **88%**，且剩余原始新闻均完整保留在 SQLite 供后续随时扩容补打）。
   - **本地模型加速与避坑**：`src/stock_former/llm_sentiment.py` 已针对私网/局域网 `OPENAI_BASE_URL` 自动关闭系统代理（避免 `HTTP_PROXY` 引发 `502 Bad Gateway`），修复了模型输出重复 JSON 代码块、紧凑模式布尔字符串解析边界以及 SQLite 连接文件描述符（FD）泄露（`_connect` 改为 `@contextmanager` 退出必关连接），并在 FNSPID 提示词中加入「主体相关性纪律」；同时在打分后处理（`llm_sentiment.apply_macro_headline_guard`）与特征构建侧（`news_features.compute_gpu_news_features`）双侧接入「大盘/板块综述防护规则」（对 `US STOCKS / GLOBAL MARKETS / Sector Update / Wall Street 涨跌 / S&P 500 收盘` 等综述强制 `event_tag='macro'`、清除 `severe` 标志、分数裁剪至 `±0.2`、置信度封顶 `0.25`，显式豁免「超/不及华尔街预期」「纳入/剔除标普 500」及 `sec_edgar_8k` 官方公告，历史已打分数据重建特征即生效）。实测 `.env` 本地 `deepseek-v4.1-flash` 独占端点 + 紧凑 JSON 下吞吐稳定在 **`~1.2–2.2 art/s`**（零超时），**切忌同时并发多个打分任务抢占同一端点**（双任务并发会导致频繁 120s 读超时、单任务吞吐腰斩至 `0.4–0.6 art/s`）。针对远端端点偶发断连/超时：`score_cached_unscored` 现对连接级失败（`ConnectTimeout/ReadTimeout/Max retries exceeded/Connection refused` 等，经 `_is_transient_endpoint_error` 识别）**不再逐条串行重试**，改为先记入延迟重试名单（`failed_ids`），主循环结束后用 `NewsSentimentCache.get_unscored_by_ids` 统一补打一次，连续 3 块失败即中止并留待下次运行，避免空转数小时；若候选页整页都被延迟名单占满且端点仍不可用，则指数退避（30s 起、上限 300s）后清空名单重试，避免端点恢复前主循环提前退出（旧版本曾因此提前结束一轮）。2026-12-29 模型端点确认版本号为 `deepseek-v4.1-flash-1214` 后，将 `.env` 的 `OPENAI_MODEL` 更新为该名称，并把**旧模型打分**的记录（SEC 8-K/6-K 的 LLM 打分 `44,725` 条 + 早期 `qwen3.8` 的 RSS 打分 `36` 条，共 `44,761` 条）备份到 SQLite 表 `articles_old_model_backup_20261229` 后清空，用 `scripts/score_edgar_text.py` 以新模型重新打分（`--rebuild-features` 自动刷新 `sec_event_features.npz` 与 `news_features.npz`）；`edgar_8k_items_rule_v1` 的 `221,917` 条硬事件规则分保留不动。

---

## 四、目录结构与安全机制说明

### 核心文件与数据路径
| 路径 | 说明 |
| :--- | :--- |
| `src/trading/ib_manager.py` | IB TWS / IB Gateway 交易管理适配器（兼容 `TradeExecutor`） |
| `scripts/ib_auto_trader.py` | 全自动定期增量行情同步与买卖轮动守护进程 |
| `scripts/run_top20_backtest_and_ib_paper.py` | 四大市场日线/小时线 10 年回测与手动调仓工具 |
| `scripts/sync_to_server.sh` | 一键 rsync 同步本仓库到 `dmin@172.16.200.184:/home/dmin/gen-ego-world/ib/FinRL-Trading`（**远端是仓库根，不带 `/data`**；默认排除 `data/`、`.env`、日志、`._*` 碎片；`--only <路径>` 可只传指定项并保留相对路径） |
| `scripts/download_futures_daily_20y.py` | 从 Yahoo 下载 33 个期货连续合约（`ES=F`、`CL=F`、`GC=F`…）日线，默认 2000-01-01 起，覆盖股票侧 2006-12 起点并多出约 6 年预热期；其中 24 个品种实测满 20 年 |
| `data/futures_daily/` | 期货日线输出：`tickers/{SYMBOL}.csv`、`futures_daily_combined.csv`、`metadata_futures_daily.csv`（含 `full_20y`、`roll_adjusted=false` 标记） |
| `data/top20_10y/` | 四大市场前 20 市值股票 10 年日线数据及元数据 `metadata_top20_summary.csv` |
| `data/top20_1h/` | 四大市场前 20 市值股票 10 年 1 小时线数据 |
| `data/backtest_ib_summary/` | 10 年回测绩效总表 `backtest_1d_1h_summary.csv` 与各市场净值曲线 |
| `data/ib_auto_trader_state.json` | 自动交易器持久化账本（托管股票池、上次调仓周期与历史记录） |
| `logs/ib_auto_trader.log` | 自动交易守护进程运行日志 |
| `logs/orders/` | 每次调仓下单的详细 JSON 审计日志 |

### 密钥与凭据管理（避免误传 GitHub）

- **密钥只放 `.env`**：仓库根目录 `.env` 已被 `.gitignore` 第 105 行忽略，永远不进版本库。本地大模型（qwen3.8）的接入参数统一写在这里：
  ```
  OPENAI_API_KEY=sk-xxxx
  OPENAI_BASE_URL=https://cline.ssdsadasfdasf.xyz/v1
  OPENAI_MODEL=qwen3.8
  OPENAI_REQUEST_TIMEOUT=45
  ```
- **代码不再硬编码密钥**：`src/config/settings.py` 的 `OpenAISettings.api_key` 默认为 `None`，`src/stock_former/llm_sentiment.py` 的 `DEFAULT_API_KEY` 为空字符串，两者都靠 `load_dotenv()` 从 `.env` 读取；缺 `.env` 则新闻情绪打分、盘前新闻排雷（`--pretrade-veto`）直接不可用，但不会报错中断主流程。
- **历史提交仍需清理**：密钥一旦被 commit 过，改文件并不能从 git 历史里抹掉（`git log -S"<密钥>"` 仍能查到你曾提交过）。**最稳妥的做法是去服务商后台吊销旧 Key、换发新 Key**，再更新本地 `.env`；只靠 `git rm` 或改动源码都无法补救。
- **不要提交 `.env`**：`git status` 里出现 `.env` 说明 `.gitignore` 被改坏了，务必先撤回再提交。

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
PY=<你的 Python 解释器>   # 5090: /home/css/miniconda3/bin/python3；H100: /home/dmin/miniconda3/envs/finrl/bin/python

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

### 2.5 叠加 `ZhuLinsen/daily_stock_analysis` 多策略选股因子（`--with-dsa-screening`）

本项目已将 [`ZhuLinsen/daily_stock_analysis`](https://github.com/ZhuLinsen/daily_stock_analysis) 仓库的**多策略选股打分引擎**（`src/services/screening/scorer.py` + `daily.py` + `us_momentum_quality` / `shrink_pullback` / `volume_breakout` 等策略）与**多因子量化分析引擎**（`src/quant_factors.py`）向量化封装为独立低耦合模块 `src/stock_former/dsa_screening_factors.py`，共 **18 个无未来函数（Lookahead-free）选股特征**：

- **10 个多策略选股打分与形态特征**：`dsa_screen_signal_score`（综合趋势信号分）、`dsa_screen_momentum_score`（防追高动量分）、`dsa_screen_reversal_score`（可控回调反转分）、`dsa_screen_activity_score`（量能活跃度分）、`dsa_screen_stability_score`（低波浅回撤防守分）、`dsa_screen_breakout_20_gap`（20 期唐奇安高点突破幅度）、`dsa_screen_pullback_ma20_gap`（相对 20 期均线回踩距离）、`dsa_screen_us_momentum_quality`（美股动量质量复合选股分）、`dsa_screen_shrink_pullback`（缩量回踩策略匹配分）、`dsa_screen_volume_breakout`（放量突破策略匹配分）。
- **8 个机构级量化因子**：`dsa_quant_bollinger_percent_b`（布林带 `%B` 位置）、`dsa_quant_bollinger_bandwidth`（布林带带宽压缩度）、`dsa_quant_vcp_contraction_ratio`（VCP 波动收缩比）、`dsa_quant_adx_signed_strength`（带多空方向的 Wilder ADX 趋势强度，兼顾做多与做空）、`dsa_quant_kdj_j_value`（KDJ 随机指标 J 值）、`dsa_quant_vwap_bias`（20 期成交量加权均价乖离率）、`dsa_quant_money_flow_index`（14 期资金流量指标 MFI）、`dsa_quant_composite_score`（多因子量化综合分）。

开启开关 `--with-dsa-screening` 后会在内存中自动拼接这 18 个特征（首次使用会自动计算并缓存 `dsa_screening_features.npz` / `dsa_screening_features_1h.npz`，不破坏原基线面板），亦可与 `--sentiment` 和 3 成做空上限（`--short-ratio 0.30`）自由组合：

```bash
# 日线：DSA 情绪 + 18 个选股策略因子（F=42, M=9）+ 多空 70%/30% 滚动训练与回测
$PY scripts/run_stockformer.py all --sentiment dsa --with-dsa-screening --short-ratio 0.30 --short-k 10 --compile --date-tag --out-dir src/strategies/output/stock_former_dsa_screen

# 小时线（1h）：同样支持 --with-dsa-screening（单卡 5090 / PRO5000 / 4×H100 通用）
$PY scripts/run_stockformer_1h.py all --hw auto --sentiment dsa --with-dsa-screening --short-ratio 0.30 --short-k 6 --date-tag --out-dir src/strategies/output/stock_former_1h_dsa_screen

# 也可通过 .env 全局开启：SF_USE_DSA_SCREENING_FACTORS=true（命令行 --no-dsa-screening 可随时覆盖关闭）
```

### 2.6 叠加 SEC EDGAR 8-K/6-K 独立事件条件特征通道（`--with-sec-events`）

为防止低频、高信噪比的美国证监会（SEC）重大事件公告被高频财经新闻水文稀释，本项目将 `source='sec_edgar_8k'`（266,642 条 2004–2026 全历史 8-K/6-K 公告）拆分为独立低耦合模块 `src/stock_former/sec_event_features.py`，输出 **8 条严格因果（无未来函数）的官方事件条件通道**：

- `sec_event_sentiment_ema5`（SEC 公告 5 日置信度加权净情绪）与 `sec_event_sentiment_ema20`（20 日中期事件漂移）
- `sec_severe_negative_decay5`（破产/退市/财务重述/重大减值等硬雷 5 日衰减冲击，兼顾做多排雷与 3 成做空催化）
- `sec_earnings_window_decay5`（Item 2.02 业绩公告 5 日衰减窗口，捕捉盈余公告后漂移 PEAD）
- `sec_positive_catalyst_decay10`（并购完成/重大协议/控制权变更等正面硬催化 10 日衰减）
- `sec_negative_governance_decay10`（重大协议终止/高管变动/审计师变更/重组/股权稀释等治理风险 10 日衰减）
- `sec_filing_intensity_20d`（近 20 日 SEC 公告密集度）与 `sec_days_since_filing_decay`（距最近一次公告的新鲜度指数衰减）

首次开启 `--with-sec-events` 会自动生成并缓存 `data/stock_former/sec_event_features.npz`（小时线自动映射至当日 7 根 K 线，缓存 `sec_event_features_1h.npz`），支持与 `--sentiment dsa` 和 `--with-dsa-screening` 自由叠加（全叠加维度 `F=50, M=9`）：

```bash
# 日线全特征组合（20量价 + 4 DSA情绪 + 18 选股策略 + 8 SEC独立事件 = F=50, M=9）+ 30% 做空上限
$PY scripts/run_stockformer.py all --sentiment dsa --with-dsa-screening --with-sec-events --short-ratio 0.30 --short-k 10 --compile --date-tag --out-dir src/strategies/output/stock_former_full_sec

# 小时线（1h）同样支持 --with-sec-events
$PY scripts/run_stockformer_1h.py all --hw auto --sentiment dsa --with-dsa-screening --with-sec-events --short-ratio 0.30 --short-k 6 --date-tag --out-dir src/strategies/output/stock_former_1h_full_sec

# 也可通过 .env 全局开启：SF_USE_SEC_EVENT_FACTORS=true（命令行 --no-sec-events 可随时覆盖关闭）
```

### 2.7 损失函数事件加权（`--event-weighted-loss`，Event-Weighted Loss）

除将 SEC 事件作为输入特征外，还可在训练期开启**损失函数事件加权**（独立低耦合模块 `src/stock_former/event_weighted_loss.py`，单卡、`DataParallel` 与 4×H100 `FSDP` 均原生支持）：

- **原理**：仅使用截止当前交易日 `t` 已公开的因果 SEC 事件衰减通道（零未来函数），为每只股票构造样本权重 `W[t, i] ∈ [1.0, max_weight]`：
  - 重大硬雷（`sec_severe_negative_decay5`，破产/退市/财务重述/重大减值）增益最大（`+2.0`），其次为财报窗口（`+0.8`）、正面硬催化（`+0.6`）与治理风险（`+0.5`）。
  - 同时作用于**加权横截面信息系数（Weighted IC）**与**双向列表排序损失（Bidirectional ListNet，默认 70% 顶部多头 + 30% 底部排雷/做空尾部）**，强迫模型既抓准财报/并购催化，又将爆雷股精准压向排序底部（服务多头排雷与 3 成做空篮子）。
- **完全解耦**：即使不开启 `--with-sec-events`（保持原输入维度 `F=20` 不变），也可单独开启 `--event-weighted-loss` 用 SEC 事件指导梯度训练；未开启时逐位退化回原始损失，零破坏原有基线。

```bash
# 推荐组合：DSA 情绪 + 18 选股策略 + 8 SEC 独立事件 + 事件加权损失 + 30% 做空上限
$PY scripts/run_stockformer.py all --sentiment dsa --with-dsa-screening --with-sec-events --event-weighted-loss --short-ratio 0.30 --short-k 10 --compile --date-tag --out-dir src/strategies/output/stock_former_event_loss

# 可微调超参：事件权重倍率（默认 1.0）、单股权重上限（默认 4.0）、底部空头尾部占比（默认 0.30）
$PY scripts/run_stockformer.py all --sentiment dsa --with-dsa-screening --with-sec-events --event-weighted-loss --event-loss-strength 1.0 --event-loss-max-weight 4.0 --event-loss-bottom-ratio 0.30 --short-ratio 0.30 --short-k 10 --compile --date-tag --out-dir src/strategies/output/stock_former_event_loss

# 小时线（1h）与 4×H100 FSDP 同样原生支持 --event-weighted-loss
$PY scripts/run_stockformer_1h.py all --hw auto --sentiment dsa --with-dsa-screening --with-sec-events --event-weighted-loss --short-ratio 0.30 --short-k 6 --date-tag --out-dir src/strategies/output/stock_former_1h_event_loss
```

### 2.8 多空门控条件（`--long-short-gate`，Eligibility Gate & Short Boost）

将 SEC 官方硬事件风控直接前移至组合构建层（独立低耦合模块 `src/stock_former/long_short_gate.py`，统一覆盖滚动样本外回测 `walkforward`、复用分数重回测 `rebacktest` 以及实盘最新信号 `signal`）：

- **做多硬排雷门控（Long Eligibility Veto）**：当股票近期突发 SEC 重大利空（破产 `1.03`、退市 `3.01`、财务重述 `4.02`、重大资产减值 `2.06` 等，`sec_severe_negative_decay5 >= 0.55`）时，强制排除出多头候选池；若已在多头持仓中则**无视持仓排名缓冲（`hold_buffer`）立即止损清仓**（默认不对正常高管变动施加多头扣分，避免误伤牛股）。
- **3 成空头共振催化（Short Resonance Boost）**：严格遵守做空敞口 `<= 30%` 红线；仅对**模型本身排在后 50% 的弱势股**（`z <= 0.0`）叠加 SEC 重大利空（默认 `+1.00` 倍标准差）或治理风险（默认 `+0.50`）空头优先级催化，避免盲空强势股。
- **防逼空门控（Anti-Squeeze Guard）**：禁止做空近期触发强正面催化（并购完成 `2.01`、控制权变更 `5.01`、叠加重大协议 `1.01`，`sec_positive_catalyst_decay10 >= 1.50`）的标的，防止空头撞上并购溢价暴涨。
- **实盘审计输出**：运行 `signal` 生成 `weights_latest.json` 时，会自动记录 `long_vetoed_tickers`（多头排雷拦截名单）与 `short_resonance_tickers`（空头共振催化入选名单）。

```bash
# 1. 秒级 A/B 对照：复用已保存的样本外得分 oos_scores.npy 对比开关多空门控（无需重训）
$PY scripts/run_stockformer.py rebacktest --short-ratio 0.30 --short-k 10 --out-dir src/strategies/output/stock_former
$PY scripts/run_stockformer.py rebacktest --short-ratio 0.30 --short-k 10 --long-short-gate --out-dir src/strategies/output/stock_former

# 2. 全功能顶配组合（DSA情绪 + 18选股因子 + 8 SEC事件 + 事件加权损失 + 多空门控 + 30% 做空上限）
$PY scripts/run_stockformer.py all --sentiment dsa --with-dsa-screening --with-sec-events --event-weighted-loss --long-short-gate --short-ratio 0.30 --short-k 10 --compile --date-tag --out-dir src/strategies/output/stock_former_full_gate

# 3. 也可通过 .env 全局开启：SF_USE_LONG_SHORT_GATE=true（命令行 --no-long-short-gate 可随时覆盖关闭）
```

### 2.9 架构条件调制（`--conditioning film|cross_attn|hybrid`，FiLM / 交叉注意力条件调制）

为让 `StockFormer` 在“市场牛熊切换”以及“个股平静期 vs 财报/并购/爆雷事件期”之间自动动态切换特征权重（而不仅靠原始单一加法偏置 `h + mkt`），本项目新增独立低耦合条件调制模块 `src/stock_former/conditioning.py`，支持四档模式（默认 `none` 严格兼容旧模型权重）：

| 模式 | 机制说明 | 适用场景 |
| :--- | :--- | :--- |
| `none`（默认） | 关闭条件调制，与原版 `StockFormer` 架构与权重完全一致 | 基准对照 / 加载历史旧权重 |
| `film` | **AdaLN-Zero 风格特征级线性调制（FiLM）**：由宏观市场状态 `mkt` + 个股 SEC/新闻事件 `cond` 动态生成通道缩放 $\gamma$、偏移 $\beta$ 与零初始化门控 $\alpha$ | 轻量高效，参数开销极低，适合快速切换量价/事件权重 |
| `cross_attn` | **多头条件交叉注意力（Cross-Attention）**：每只股票表征作为 Query，对「1 个市场机制槽 + `K` 个多视角事件记忆槽（默认 `K=4`）」执行 SDPA 交叉注意力检索 | 适合细粒度多事件语义交互 |
| `hybrid`（推荐） | **混合调制**：在每层横截面注意力之前，先经 `Cross-Attention` 检索事件记忆槽，再经 `FiLM` 做通道级动态重加权 | 全功能顶配组合，单卡 / `DataParallel` / 4×H100 `FSDP` 均原生支持 |

- **零初始化恒等映射（Zero-Init Identity）**：所有调制层的残差门控初始化为 0，训练第 0 步严格等价于原基线网络，不破坏原有学习率与收敛稳定性；
- **推理自动补齐**：使用 `signal` 加载启用了条件调制的 `final_model.pt` 时，会自动从检查点恢复 `conditioning_mode` 与 `cond` 事件上下文，无需手工核对维度。

```bash
# 全功能终极顶配（DSA情绪 + 18选股因子 + 8 SEC事件 + 事件加权损失 + 多空门控 + Hybrid 条件调制 + 30% 做空上限）
$PY scripts/run_stockformer.py all \
    --sentiment dsa --with-dsa-screening --with-sec-events \
    --event-weighted-loss --long-short-gate --conditioning hybrid \
    --short-ratio 0.30 --short-k 10 --compile --date-tag \
    --out-dir src/strategies/output/stock_former_hybrid

# 小时线（1h）与 4×H100 FSDP 同样支持 --conditioning film / cross_attn / hybrid
$PY scripts/run_stockformer_1h.py all --hw auto \
    --sentiment dsa --with-dsa-screening --with-sec-events \
    --event-weighted-loss --long-short-gate --conditioning hybrid \
    --short-ratio 0.30 --short-k 6 --date-tag \
    --out-dir src/strategies/output/stock_former_1h_hybrid
```

### 2.10 结构化财报预期差因子（`--with-earnings-surprise`，Earnings Surprise / PEAD）

针对 SEC 8-K 中 `2.02`（财报发布）默认“有事件、无方向”的痛点，本项目新增免费、零公关水分的**结构化财报预期差（实际 EPS vs 华尔街一致预期）**全历史采集脚本 `scripts/fetch_earnings_surprise.py` 与特征模块 `src/stock_former/earnings_surprise_features.py`：

- **数据口径（严格防未来函数）**：拉取 Yahoo Finance 过去 20+ 年季度财报预期差（含精确美东发布时间戳，16:00 盘后自动顺延至次一交易日），对极少数已退市/缺失标的自动由本地 `data/fundamental_data_full.csv` 做季节性随机游走兜底，输出 `data/earnings_surprise/earnings_surprise_history.csv`。
- **8 条严格因果 PEAD 通道（`EARNINGS_SURPRISE_FEATURES`）**：
  - `earnings_sue_latest`（最新一期标准化未预期盈余 SUE）
  - `earnings_surprise_pct_latest`（最新一期 EPS 超预期百分比）
  - `earnings_surprise_decay10`（财报后 10 日短期脉冲冲击）与 `earnings_surprise_decay45`（45 日中期 PEAD 漂移）
  - `earnings_beat_streak`（连续超预期/暴雷季度数）
  - `earnings_eps_yoy_growth`（EPS 同比增速）与 `earnings_eps_yoy_accel`（EPS 同比加速度/业绩拐点）
  - `earnings_days_since_decay`（距最近财报发布的新鲜度衰减）
- **协同架构调制**：开启 `--with-earnings-surprise` 并配合 `--conditioning hybrid` 时，这 8 条结构化财报预期差通道会自动并入 `FiLM / Cross-Attention` 的条件上下文分支（`C=16`），让模型直接按“华尔街真实预期差”动态切换权重！

```bash
# 1. 下载 / 增量刷新全量 20 年结构化财报预期差（支持断点续拉与 --refresh-recent）
$PY scripts/fetch_earnings_surprise.py --workers 6

# 2. 终极满配训练（F=58, M=9, cond=hybrid(C=16) + 30% 做空上限）
$PY scripts/run_stockformer.py all \
    --sentiment dsa --with-dsa-screening --with-sec-events --with-earnings-surprise \
    --event-weighted-loss --long-short-gate --conditioning hybrid \
    --short-ratio 0.30 --short-k 10 --compile --date-tag \
    --out-dir src/strategies/output/stock_former_full_pead
```

### 2.11 美国宏观与 VIX 市场状态特征（`--with-us-macro`）

针对大盘系统性波动与估值周期切换，新增独立宏观特征模块 `src/stock_former/us_macro_features.py`，自动读取 `data/us_macro/` 与 `data/vix_20year_hourly/vix_20year_1h.csv`，为日线（`1d`）与小时线（`1h`）面板提供 **13 条严格因果的市场宏观上下文通道（`US_MACRO_MARKET_FEATURES`）**，并同步接入 `FiLM / Cross-Attention` 条件调制分支：

- **VIX 恐慌指数（6 条，日线 CBOE 实时 / 小时线 IB RTH 对齐，0 天滞后）**：`macro_vix_level_log`、`macro_vix_return_5d`、`macro_vix_ma21_ratio`、`macro_vix_ma63_ratio`、`macro_vix_intraday_range`、`macro_vix_term_proxy`。
- **Shiller 标普 500 估值周期（4 条，月频，强制顺延 `+35` 天发布滞后）**：`macro_shiller_cape_log`、`macro_sp500_pe_log`、`macro_sp500_dividend_yield`、`macro_shiller_cape_yoy`。
- **美国宏观基本面（3 条，World Bank 年频，强制顺延 `+90` 天发布滞后）**：`macro_buffett_ratio_log`（巴菲特指数对数）、`macro_us_gdp_yoy_growth`（名义 GDP 同比增速）、`macro_buffett_ratio_delta`（巴菲特指数年度变化）。
- **标准化与防未来函数**：全部 13 条通道均采用严格因果的**扩展窗口（Expanding Window）标准化**并裁剪至 `[-5, 5]`，分别缓存于 `data/stock_former/us_macro_features.npz` 与 `data/stock_former_1h/us_macro_features_1h.npz`。
- **提高 VIX 与巴菲特指数训练权重（`src/stock_former/macro_regime_weighting.py`）**：默认 13~38 条宏观通道等权输入、且损失函数对平静日与高危日等权平均，容易稀释低频估值指标。新增严格因果的双层加权机制（支持日线 `1d`、小时线 `1h`、单卡/DataParallel/FSDP 及 PPO 强化学习分配器，默认关闭保持基线等价）：
  1. **特征通道增益**：`--vix-feature-weight`（缩放 6 条 VIX 通道）与 `--buffett-feature-weight`（缩放 2 条巴菲特指数通道），仅内存生效不改写磁盘缓存，推理 `signal` 时自动从 `final_model.pt` 同步还原；
  2. **宏观状态日期损失加权**：`--vix-loss-weight` 与 `--buffett-loss-weight`（硬封顶 `--macro-loss-max-weight`，均值归一化为 `1.0`），对高 VIX 恐慌/脉冲日与巴菲特指数极端估值/年度拐点日提高反向传播梯度权重（平静日 ~0.71–0.88，压力日 1.40–2.47）；
  3. **一键预设开关**：传 `--boost-vix-buffett` 等价于 `--with-us-macro --vix-feature-weight 2.0 --buffett-feature-weight 2.5 --vix-loss-weight 1.0 --buffett-loss-weight 1.0`。

```bash
# 日线（1d）提高 VIX 与巴菲特指数训练权重（F=58, M=22, 30% 做空上限 + 事件排雷 + 混合条件注入）
$PY scripts/run_stockformer.py all --hw 5090 \
    --sentiment dsa --with-dsa-screening --with-sec-events --with-earnings-surprise \
    --boost-vix-buffett --event-weighted-loss --conditioning hybrid --short-ratio 0.30 --long-short-gate \
    --batch-dates 48 --compile --out-dir src/strategies/output/runs/20261221_vix_buffett_boosted

# 日线（1d）叠加美国宏观与 VIX 市场状态特征全流程训练（F=58, M=22, cond=hybrid(C=16) + 30% 做空上限）
$PY scripts/run_stockformer.py all --hw 5090 \
    --sentiment dsa --with-dsa-screening --with-sec-events --with-earnings-surprise --with-us-macro \
    --event-weighted-loss --conditioning hybrid --short-ratio 0.30 --long-short-gate \
    --batch-dates 48 --compile --out-dir src/strategies/output/stock_former_full_macro_20261216

# 1 小时线（1h，20 年全面板 D=34970, N=499, F=58, M=24, cond=hybrid(C=16)）全流程训练
$PY scripts/run_stockformer_1h.py all --hw 5090 --compile --checkpointing \
    --batch-dates 24 --grad-accum 2 \
    --sentiment dsa --with-dsa-screening --with-sec-events --with-earnings-surprise --with-us-macro \
    --event-weighted-loss --long-short-gate \
    --conditioning hybrid --condition-tokens 16 \
    --out-dir src/strategies/output/stock_former_1h_full_macro_20261216
```

> 2026-12-16 RTX 5090 日线（`1d`）实测（2015–2026 样本外，扣 10bps 成本，30% 做空上限）：叠加 `--with-us-macro` 后，验证集集成平均 IC 由 `+0.0563` 提升至 **`+0.0630`**，最大回撤由 `-27.51%` 收敛至 **`-23.74%`**（Calmar 比率由 `0.46` 提升至 **`0.50`**），样本外净年化 `11.75%`、Sharpe `0.88`（对比同配置无宏观基线 `stock_former_full_pead_20261214`：净年化 `12.73%`、Sharpe `0.91`、MaxDD `-27.51%`）。
>
> 2026-12-21 RTX 5090 日线（`1d`）`--boost-vix-buffett` 实测（`runs/20261221_vix_buffett_boosted`，同为 `F=58, M=22, 30% 做空 + LSGate`，仅提高 VIX `2.0f/1.0l` 与巴菲特指数 `2.5f/1.0l` 权重，耗时 68.3 分钟）：12 年最大回撤进一步压低至 **`-17.27%`**（创日线全量实测新低，不到 `SPY -33.72%` 的一半），年化波动率 `12.72%`，2020 疫情年 **`+24.40%`**、2026 年 **`+23.85%`**（测试集 IC 高达 **`+0.0710`** / ICIR `+0.67`）；但过强的压力加权也会削弱牛市年份进攻性，12 年净年化为 `7.44%`、Sharpe `0.63`（适合追求极致回撤控制，或改用更温和倍率如 `1.4f/0.4l` / 与原版 `M=22` 模型等权融合）。
>
> 2026-12-17 RTX 5090 小时线（`1h`）实测（2007–2026 全量 34,970 根 1h K 线，2015–2026 完整 12 折样本外 20,925 根，扣 10bps 成本，耗时约 22.2 小时）：验证集集成平均 IC **`+0.0368`**、测试集平均 IC **`+0.0268`**；纯多头 `Top25 + LSGate` 样本外总收益 **`+471.70%`**、净年化 **`15.83%`**、Sharpe **`0.72`**（跑赢同期 SPY 年化 `11.15%` / 同池等权 `13.63%` / 同规则动量 `7.29%`，其中 2020 年 `+40.29%`、2022 熊市仅 `-1.38%`、2025 年 `+22.17%`、2026 年 `+42.34%`）；叠回 3 成做空（`L/S 70%/30% + LSGate`）后最大回撤由 `-53.09%` 收窄至 **`-39.23%`**（年化波动率降至 `15.13%`）。

### 2.12 跨资产期货宏观状态特征（`--with-futures-macro`）

为了在不破坏标普 500 个股横截面排序契约的前提下引入利率、商品通胀与股债相关性等跨资产信号，新增独立低耦合模块 `src/stock_former/futures_macro_features.py`，自动读取 `data/futures_daily/futures_daily_combined.csv`（2000–2026 全历史），为日线（`1d`）与小时线（`1h`）面板提供 **16 条严格因果的期货市场状态上下文通道（`FUTURES_MACRO_MARKET_FEATURES`）**，并同步接入 `FiLM / Cross-Attention` 条件调制分支：

- **美债利率与收益率曲线（4 条）**：`futures_zn_return_21d`（10 年美债 21 日趋势）、`futures_zn_return_63d`（63 日季度趋势）、`futures_yield_curve_slope_21d`（30 年 `ZB` 减 2 年 `ZT` 曲线斜率代理）、`futures_zn_volatility_21d`（10 年美债 21 日波动率）。
- **大宗商品与通胀/工业周期（6 条）**：`futures_cl_return_21d` / `futures_cl_return_63d`（WTI 原油趋势）、`futures_hg_return_21d`（铜）、`futures_gc_return_21d`（黄金）、`futures_copper_gold_ratio_21d`（铜金比 `HG - GC` 风险偏好）、`futures_agri_basket_return_21d`（玉米 `ZC` + 大豆 `ZS` 等权农产品通胀篮子）。
- **股指期货风格分化与风险结构（4 条）**：`futures_nq_es_spread_21d`（纳指 100 相对标普 500）、`futures_nq_ym_spread_21d`（纳指 100 相对道指成长/价值分化）、`futures_es_ma63_ratio`（标普 500 相对 63 日均线偏离）、`futures_es_volatility_21d`（标普 500 21 日波动率）。
- **跨资产相关性状态（2 条）**：`futures_stock_bond_corr_63d`（股债 63 日滚动相关性，识别通胀加息共振 vs 避险跷跷板）、`futures_stock_gold_corr_63d`（股金 63 日滚动相关性）。
- **健壮性与防未来函数**：自动清洗非正价格异常（如 2020-04-20 原油负油价），对单日对数收益做 `[-0.25, +0.25]` 温和截断以削弱未复权换月跳空；小时线（`1h`）强制向后滞后 1 个交易日（盘中仅可见前一日期货收盘），全部 16 条通道经严格因果扩展窗口标准化并截断至 `[-5, 5]`，缓存于 `data/stock_former/futures_macro_features.npz` 与 `data/stock_former_1h/futures_macro_features_1h.npz`。

```bash
# 日线（1d）叠加跨资产期货宏观特征训练（建议放入独立 runs 目录做消融对比）
$PY scripts/run_stockformer.py all --hw 5090 \
    --with-futures-macro --conditioning film \
    --short-ratio 0.30 --long-short-gate \
    --compile --out-dir src/strategies/output/runs/20261218_futures_macro

# 日线（1d）叠加完整宏观（US Macro + 跨资产期货，M 通道自动扩容 +16）
$PY scripts/run_stockformer.py all --hw 5090 \
    --sentiment dsa --with-dsa-screening --with-sec-events --with-earnings-surprise \
    --with-us-macro --with-futures-macro \
    --event-weighted-loss --conditioning hybrid --short-ratio 0.30 --long-short-gate \
    --batch-dates 48 --compile --out-dir src/strategies/output/runs/20261218_full_futures_macro

# 小时线（1h）叠加跨资产期货宏观特征（严格前日收盘滞后，无日内前视）
$PY scripts/run_stockformer_1h.py all --hw 5090 --compile --checkpointing \
    --batch-dates 24 --grad-accum 2 \
    --with-us-macro --with-futures-macro --conditioning hybrid \
    --out-dir src/strategies/output/runs/20261218_1h_futures_macro
```

> 2026-12-21 RTX 5090 日线（`1d`）全量联合实测（`runs/20261221_full_all_macro`，`F=58, M=38`，`cond=hybrid(C=16)`，30% 做空上限 + `LSGate`，2015–2026 样本外扣 10bps，耗时 68.5 分钟）：最大回撤进一步收敛至 **`-21.30%`**、年化波动率降至 **`12.65%`**（创日线全量实测最低回撤与波动，2018 熊市 `+10.80%`、2022 熊市 `+4.03%`，近三年 2024–2026 测试集 IC 稳定在 `+0.044 ~ +0.058`）；但 2016/2023 两折因宏观特征维度较高出现负 IC，拉低 12 年整体净年化至 `8.93%`、Sharpe `0.74`（对比无期货 `M=22` 版本的 `11.75%` / `0.88` / `-23.74%`，说明跨资产期货更适合在更大训练集或更强正则/特征筛选下使用）。

### 2.13 基于 StockFormer 的强化学习（PPO）动态多空仓位分配

在不修改 StockFormer 主训练流程的前提下，新增低耦合强化学习仓位分配模块 `src/stock_former/rl_allocator.py` 与独立入口脚本 `scripts/run_stockformer_rl_allocator.py`，直接消费已保存的 `oos_scores.npy` 与面板宏观上下文，用 **PPO（近端策略优化）** 动态决策每一期调仓的 `(long_exposure, short_exposure)`：

- **硬风控约束**：空头比例严格封顶 `max_short_ratio <= 0.30`（3 成上限），且 `long_exposure + short_exposure <= 1.0`（无杠杆，剩余资金留作现金防御）；底层个股选股与 SEC 事件排雷直接复用 `select_long_short_target_weights`。
- **严格因果与无未来函数**：状态空间拼接严格因果标准化后的市场/宏观通道、`SPY` 趋势与波动、当日 StockFormer 截面打分分布、历史已结算多/空篮子收益以及组合当前回撤/波动率；按年扩张窗口滚动训练（`Walk-Forward OOS 2018–2026`，3 种子集成），并在样本外执行**真实个股级权重漂移 + 双边 10bps 交易成本**精确回测。

```bash
# 日线（1d）StockFormer + PPO 强化学习动态多空仓位分配（空头硬上限 30%）
$PY scripts/run_stockformer_rl_allocator.py \
    --stockformer-dir src/strategies/output/stock_former_full_macro_20261216 \
    --device cuda

# 1 小时线（1h）StockFormer + PPO 强化学习动态多空仓位分配（全 GPU 向量化并行采样）
$PY scripts/run_stockformer_rl_allocator.py \
    --stockformer-dir src/strategies/output/stock_former_1h_full_macro_20261216 \
    --ppo-updates 60 --drawdown-penalty 1.0 --downside-penalty 2.0 --device cuda
```

> 2026-12-21 RTX 5090 实测（`2018–2026` 严格 9 年滚动样本外，扣 10bps 成本，空头上限 30%）：
> - **日线（`1d`）**：`StockFormer + PPO RL` 累计总收益 **`+267.87%`**、净年化 **`15.75%`**、Sharpe **`0.86`**、MaxDD **`-31.38%`**、Calmar **`0.50`**，全面跑赢同期 `SPY`（年化 `13.38%` / Sharpe `0.75` / MaxDD `-33.72%`）与 `SPY>MA200` 趋势闸门（年化 `12.75%` / Sharpe `0.79` / MaxDD `-34.25%`），其中 2020 疫情年收益达 **`+41.4%`**、2022 熊市仅 `-1.3%`；
> - **小时线（`1h`）**：`StockFormer + PPO RL` 累计总收益 **`+192.95%`**、净年化 **`12.88%`**、Sharpe **`0.69`**，跑赢同期 `Fixed L/S (70%/30%)`（年化 `8.63%` / Sharpe `0.58`）、`TrendGate`（年化 `7.09%` / Sharpe `0.46`）与 `SPY`（年化 `11.39%` / Sharpe `0.67`），其中 2022 大熊市自动降至 34.3% 多头 + 63.3% 现金防御并逆势取得 **`+10.8%`** 正收益。

### 2.14 期货日内短线量价模型（严格不隔夜，`src/futures_intraday/`）

在 `futures` 分支新增独立低耦合的日内短线期货建模模块 `src/futures_intraday/`（`config.py` / `features.py` / `model.py` / `backtest.py` / `trainer.py`）与统一入口脚本 `scripts/run_futures_intraday.py`，基于比例向后复权后的 RTH 5 分钟/15 分钟期货数据训练 **多尺度因果卷积 + Patch 时序与跨品种注意力网络（`IntradayFuturesTransformer`）**：

- **纯日内量价微观特征（24 通道，零隔夜跳空污染）**：包含 1/3/6/12/24 根短线动量与加速、当日累计 VWAP 偏离与斜率、K 线实体/上下影线/收盘位置订单流代理、成交量异动与带方向量能净流入、量价相关性、日内通道位置及日内时间节律；全部特征严格按交易日（`America/New_York`）清零隔夜跳空并做因果扩展窗口标准化。
- **双重硬锁「零隔夜」与 3 成做空上限**：
  1. 训练标签仅在同交易日内有效（跨收盘标签全部屏蔽），模型训练期间不接触任何隔夜收益；
  2. 回测与实盘信号在每日收盘前 `flatten_bars_before_close` 根 K 线强制全平归零，并断言 `overnight_position_violations == 0`；空头敞口硬封顶 `max_short_ratio <= 0.30`。

```bash
# 推荐：15m 20 品种长历史 + 尾盘平仓目标 + 持仓缓冲（6 折滚动样本外 × 3 种子集成，默认 30% 空头上限 + 分级 IBKR 费率）
$PY scripts/run_futures_intraday.py all \
    --timeframe 15m --target-mode to_close --lookback 32 \
    --rebalance-bars 4 --flatten-bars 1 --signal-threshold 0.45 --exit-threshold 0.05 \
    --short-ratio 0.30 --folds 6 --ensemble 3 \
    --out-dir src/strategies/output/runs/20261229_futures_intraday_15m_20sym

# 复用已保存的 oos_scores.npy 快速调参复测（调仓间隔 / 阈值 / 固定费率）
$PY scripts/run_futures_intraday.py rebacktest \
    --timeframe 15m --target-mode to_close \
    --out-dir src/strategies/output/runs/20261229_futures_intraday_15m_20sym \
    --rebalance-bars 4 --signal-threshold 0.45 --exit-threshold 0.05

# 基于 final_model.pt 生成最新日内目标权重（收盘前自动强制空仓）
$PY scripts/run_futures_intraday.py signal \
    --timeframe 15m --target-mode to_close \
    --out-dir src/strategies/output/runs/20261229_futures_intraday_15m_20sym
```

> 2026-12-28 RTX 5090 首轮 5 分钟线基线实测（`runs/20261228_futures_intraday_5m`，14 品种 `510` 交易日，`horizon=6` / 30m 固定窗口）：严格零隔夜（`0` 违规），5 折全局样本外 IC **`+0.01158`**，毛总收益 **`+4.75%`**（毛 Sharpe `+0.383`）；但 15 分钟高频换仓致日均换手高达 `7.85x`，扣 1.5 bps 后净收益被摩擦吞噬至 `-28.98%`，且 `MBT (-6.65%)` 拖累显著。
>
> 2026-12-29 RTX 5090 **v2 升级实测（`runs/20261229_futures_intraday_15m_20sym`）**：切换为 **`15m` 20 个跨大类高流动性主力品种**（剔除 `MBT` 与零量金属，新增农产品/长债/布伦特，全池并集时间轴覆盖 `2022-07-06 ~ 2026-12-11` 共 **`936` 交易日 / `25,969` 根 15m K 线**）+ **尾盘平仓目标（`--target-mode to_close`）** + **持仓缓冲（`--exit-threshold 0.05`）** + **分级 IBKR 费率（均 `0.78 bps/边`）**，6 折滚动样本外（`2024-09-24 ~ 2026-12-11`，`559` 交易日，耗时 `211s`，严格零隔夜、`max_short=0.30`）：
> - **`reb=4, thr=0.45`（高确信开仓，日均换手降至 `1.79x`，平均总仓位仅 `0.36x`）**：扣费后净总收益 **`+6.35%`**、**净 Sharpe `+0.595`**、**净 Sortino `+0.728`**、**最大回撤仅 `-4.62%`**、日胜率 **`51.91%`**（扣费前毛总收益 **`+14.61%`** / 毛 Sharpe **`+1.288`**）；
> - **宽参数稳健性**：改用更严苛的统一 `1.0 bps/边` 费率净收益仍为 **`+3.69%`**（净 Sharpe `+0.360` / MaxDD `-5.03%`）；在 `reb=4, thr=0.55`（净 Sharpe `+0.568` / MaxDD `-4.09%`）与 `reb=8, thr=0.45`（净收益 `+5.11%` / 净 Sharpe `+0.448`）下均稳定保持正净收益。

### 2.15 期货隔夜波段模型：26 年日线 CTA（`src/futures_cta/`）与 24h `15m_eth` 扩展

放开隔夜持仓后，直接解锁本地 **26 年跨周期日线库（`data/futures_daily/futures_daily_combined.csv`，`2000–2026`）** 与 **203 万行全天候延长时段分钟库（`data/futures_15m_eth/`）**，均严格保持 **30% 空头硬上限（`max_short_ratio <= 0.30`）** 与分品种真实 IBKR 费率：

```bash
# 路线 A：26 年 24 品种日线 CTA 短波段模型（2000-2026，15 年滚动样本外 2012-2026，自动免疫 2020 负油价与跳空脏点）
$PY scripts/run_futures_cta.py all \
    --horizon 5 --rebalance-days 3 --signal-threshold 0.35 --exit-threshold 0.05 \
    --short-ratio 0.30 --ensemble 3 --epochs 28 \
    --out-dir src/strategies/output/runs/20261229_futures_cta_daily_26y

# 路线 A 增强：四路数据联合训练（增强市场隐含宏观 + 日线 + 15m/ETH + 5m 日级聚合，不截断 26 年历史）
$PY scripts/run_futures_cta.py all --with-all-multi-scale \
    --out-dir src/strategies/output/runs/20261229_futures_cta_v2_28sym_multiscale

# 路线 B：24 小时全天候 15m_eth（203 万行，20 品种）允许隔夜 4h 波段模型
$PY scripts/run_futures_intraday.py all \
    --timeframe 15m_eth --allow-overnight \
    --lookback 48 --horizon 16 --rebalance-bars 16 --purge-gap 96 \
    --signal-threshold 0.45 --exit-threshold 0.05 --short-ratio 0.30 \
    --folds 6 --ensemble 2 --epochs 20 --batch-size 256 \
    --out-dir src/strategies/output/runs/20261229_futures_15m_eth_overnight
```

> 2026-12-29 RTX 5090 双路线实测结果（均严格 30% 空头上限 + 分级真实 IBKR 费率）：
> - **🏆 最强期货模型 · 路线 A（26 年 24 品种日线 CTA 纯神经网络 5 日短波段，`runs/20261229_futures_cta_daily_26y`，`2012–2026` 整 15 年 `3,755` 交易日样本外）**：
>   - **期货标准保证金目标波动率 `16%`（`max_gross=2.0x`，实测均仓仅 `1.23x`，`tsmom_blend=0.0`，`reb=3d, thr=0.35`）**：15 年扣费后净总收益 **`+251.52%`**、**净年化 `+8.80%`**（跑赢反波动率等权基准 `+1.95%` 达 `+6.85%/年`）、**净 Sharpe `+0.638`** / **净 Sortino `+0.929`** / MaxDD `-30.99%` / 日均换手仅 `0.236x`；15 年中 **12 年盈利（80% 年胜率）**，2018 熊市 `+18.95%`、2019 `+24.89%`、2022 股债双杀熊市 `+8.83%`、2024 `+20.36%`、2025 **`+28.23%`**、2026 **`+16.28%`**；
>   - **无杠杆 `1.0x` 口径（均仓 `0.83x`）**：15 年扣费后净总收益 **`+102.75%`**（净年化 **`+4.86%`**，净 Sharpe `+0.466` / Sortino `+0.592` / MaxDD `-26.16%`）；
>   - *消融教训（`runs/20261229_futures_cta_v2_28sym`）*：因 `futures_daily` 为 Yahoo 未做换月复权的连续合约，拉长至 `horizon=10` 日并叠入未复权 `252d` TSMOM 先验及低量 `PL/ZO/LBR` 会受换月跳空污染导致收益转负，证实 **24 主力品种 + 5 日短波段纯神经网络 + 因果目标波动率** 为当前最优架构。
>   - **四路多周期联合训练实测（`src/futures_cta/intraday_rollup_features.py`，`--with-all-multi-scale`，`F=34 -> 47`，`runs/20261229_futures_cta_v2_28sym_multiscale`）**：在 `v2_28sym` 默认参数严格同口径下，接入 3 维零滞后市场隐含宏观（美债长短端利差 `ZB-ZT`、铜金比 `HG-GC`、油金比 `CL-GC`）+ `15m`（含 `ETH` 夜盘）日级结构聚合（4 维 + 掩码）+ `5m` 微观波动/尾盘聚合（4 维 + 掩码），不截断 26 年历史。2011–2026 样本外 **Global IC 从 `-0.01111` 翻正至 `+0.01093`**、净总收益从 `-64.97%` 翻正至 **`+1.49%`**（年化 `+6.48pp`）、净 Sharpe 从 `-0.371` 翻正至 **`+0.085`**、MaxDD 从 `-74.30%` 大幅收敛至 **`-47.79%`**（回撤缩减 `26.51pp`）、盈利品种由 `9/28` 增至 **`17/28`**（支持 `--enhanced-macro` / `--with-15m` / `--with-5m` / `--with-all-multi-scale` 独立开关）。
> - **路线 B（`15m_eth` 203 万行允许隔夜波段，`runs/20261229_futures_15m_eth_overnight`，6 折滚动样本外）**：
>   - `reb=16 (4h), thr=0.45`：扣费后净总收益 **`+10.29%`**（净年化 **`+3.88%`**，平均总仓位仅 `0.41x`），**净 Sharpe `+0.498`** / **净 Sortino `+0.705`** / MaxDD **`-10.75%`**，扣费前毛总收益 **`+23.72%`** / 毛 Sharpe **`+1.032`**。

### 2.16 零重训提效：严格因果 MWU 在线多模型/多种子动态加权（`src/strategies/mwu_ensemble.py`）

新增低耦合、模型无关的 **Fixed-Share MWU（乘性权重更新）** 在线专家加权核心模块 `src/strategies/mwu_ensemble.py` 与评测脚本 `scripts/run_mwu_ensemble.py`，直接复用已保存的 `oos_scores.npy` 几秒完成动态融合，无需重训：

- **严格防未来函数（已通过扰动单元测试）**：第 `t` 日融合权重严格仅依赖 `<= t - signal_lag_days` 已结算的历史反馈（`StockFormer` 强制 `lag=2`，`FuturesCTA` 强制 `lag=1`）；采用 Fixed-Share 温和向均匀分布收缩（`share_alpha=0.02`）与硬权重下限（`min_weight=0.05`），确保牛熊切换时专家权重能快速自适应。

```bash
# StockFormer 日线 5 专家 MWU 在线动态加权（2015-2026 样本外，30% 空头上限 + SEC LSGate，扣 10bps）
$PY scripts/run_mwu_ensemble.py stockformer \
    --experts src/strategies/output/stock_former \
              src/strategies/output/stock_former_full_pead_20261214 \
              src/strategies/output/stock_former_full_macro_20261216 \
              src/strategies/output/runs/20261221_full_all_macro \
              src/strategies/output/runs/20261221_vix_buffett_boosted \
    --short-ratio 0.30 --long-short-gate --cost-bps 10 --eta 2.0 --share-alpha 0.02 \
    --out-dir src/strategies/output/runs/20261229_stockformer_mwu_5experts

# FuturesCTA 多模型 MWU 评测（自动按共同品种与日期对齐）
$PY scripts/run_mwu_ensemble.py futures_cta \
    --experts src/strategies/output/runs/20261229_futures_cta_daily_26y \
              src/strategies/output/runs/20261229_futures_cta_v2_28sym \
    --max-gross 2.0 --target-vol 0.16 --rebalance-days 3 --signal-threshold 0.35
```

> 2026-12-29 零重训实测结果（`2015–2026` 整 12 年 `2,999` 交易日样本外，扣 10bps 成本，零未来函数）：
> - **🏆 StockFormer 70/30 多空 + SEC LSGate（5 专家 MWU）**：12 年总收益 **`+320.63%`**、净年化 **`+12.83%`**、**净 Sharpe `+0.977`**、**MaxDD `-21.94%`**、**Calmar `+0.585`**（全面超越全部 5 个单模型及静态等权集成的 `+272.61% / Sharpe 0.884 / Calmar 0.470`，创全仓库日线多空 Calmar 新高）；
> - **🏆 StockFormer 纯多头 Top-25（5 专家 MWU）**：12 年总收益 **`+1,227.70%`**、净年化 **`+24.27%`**、**净 Sharpe `+1.070`**、MaxDD `-44.45%`、Calmar **`+0.546`**（全面超越最强单模型 `+1,096.72% / Sharpe 1.007` 与静态等权 `+1,034.39%`）；
> - **FuturesCTA 多周期对照与 MWU 结论（2026-12-29 实测）**：同架构（24 品种 × 34 通道含宏观 × 60 日回看）3 周期对比中 **`5 日`（`+115.11%` / Sharpe `0.399`）** 显著优于 `7 日`（`+50.89%` / `0.253`）与 `3 日`（`-23.96%`）；在 3 个正收益专家上慢速 Rank-IC MWU（`eta=0.35, alpha=0.005`）做到 `+94.42%`（Sharpe `0.363`），显著跑赢静态等权（`+64.07%` / `0.289`），但仍低于精简 24 通道纯量价 `5 日` 单模型冠军 `20261229_futures_cta_daily_26y`（**`+251.52%` / 年化 `+8.80%` / Sharpe `+0.638`**）。结论：**美股 499 股大截面必开 MWU，期货 24 品种小截面直接以精简 24 通道 5 日纯量价模型为主力**。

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

**新闻覆盖范围有限（20 年面板里只有最近一段有值）**：新闻采集走免费 RSS（Yahoo / Google News / Reddit / MarketWatch），历史深度只有最近几十天到几个月，**无法回溯 20 年**。`merge_news_into_panel` 把新闻张量按日期对齐到 20 年面板时，没有新闻的日期（2007–2023 约 17 年）**全部填 0**。因此 `news` / `all` 档在 12 折长历史训练里，只有最后 2–3 年（有新闻覆盖）真正有信号，其余折的新闻因子是 0 占位，与 `off`/`dsa` 的对比**不是严格同口径**。

**历史事件已可用 SEC EDGAR 8-K / 6-K 补齐（`scripts/fetch_edgar_8k.py`，见第三章第 7 条）**：8-K + 6-K 覆盖 **2004 年至今**，写入同一张 `articles` 表（`source='sec_edgar_8k'`），因此 `news` 档的**事件维度**已经能回溯 20 年，不再是最近 2–3 年才有值。实测把 26.7 万条公告灌进去后，面板里 `news_coverage20>0` 的股票日占比从接近 0 提升到 **每年 31%–38%（2007–2026 全区间）**，`news_vol_z`（新闻热度）与 `news_tail_neg5`（尾部负面冲击）两条通道在长历史折里首次有真实信号，面板 499 只股票 100% 有事件记录。**但要注意口径差异**：
- 8-K 的 `sentiment_score` 来自 **item 规则**（破产/重述/减值等硬事件给强负面，`2.02` 业绩与 `8.01` 其他事件给 0），**不含涨跌方向**；真正带方向的个股情绪仍要靠 FNSPID（1999–2020-06）与 qwen3.8 打分的近端新闻。
- 若要让 8-K 事件也带方向，用 `--fetch-text --no-rule-score` 抓 EX-99 新闻稿正文后交给 qwen3.8（建议只做近 2–3 年，全 20 年正文抓取需数小时）。
- 灌完数据后要重算特征张量并合并进面板：`$PY scripts/build_news_sentiment_features.py --skip-fetch --skip-score --merge-panel`。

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

## 六、硬件档位（`--hw`）：各档模型规模与并行方式

系统内置跨主机硬件档位开关 `--hw`（也可在 `.env` 中设置 `SF_HW_PROFILE=auto`），方便在 **`RTX 5090 32G`、`PRO 5000 72G`、`4 卡 H100 80G（320G 总显存）`** 三台电脑间无缝切换模型规模。

**按机器选档**：本机 5090 → `--hw 5090`；`RTX PRO 5000` 72G 单卡 → `--hw pro5000`；H100 服务器 → `--hw h100x4`（202.8M）或 `h100x4_1b` / `h100x4_10b`（需 `torchrun` + `FSDP`）。具体命令见 `readme_zh copy5090.md`、`readme_zh_pro5000.md`、`readme_zh_h100.md`。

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
PY=<你的 Python 解释器>   # 5090: /home/css/miniconda3/bin/python3；H100: /home/dmin/miniconda3/envs/finrl/bin/python

# 自动并发读取 data/top500_20y_1h/tickers/*_1h.csv，生成 data/stock_former_1h/panel_1h.npz
$PY scripts/run_stockformer_1h.py prepare
```

### 2. 启动小时线模型训练（按机器选命令）

训练动辄几十分钟到数十小时，**建议 `nohup ... > 日志 2>&1 &` 挂后台**：`nohup`（no hang up，忽略挂断信号）让进程不理会 SSH 断连 / 终端关闭发来的 `SIGHUP`（挂断信号），否则网络抖一下训练就白跑。日志可以直接喂给 `scripts/plot_train_curves.py` 画 loss / val IC 曲线。

关键参数（两台机器语义一致）：

| 参数 | 含义 | 5090 32G 单卡 | H100 80G × 3–4 |
| :--- | :--- | :--- | :--- |
| `--hw` | 模型规模档位 | `5090`（`d=384`、4+3 层、12.65M） | `h100x4`（202.8M）/ `h100x4_1b`（1.21B）/ `h100x4_10b`（10.09B） |
| `--batch-dates` | 每个优化步的交易日数 | `24`（配 `--grad-accum 2`） | `128`（`DataParallel` 总批，按可见卡数自动缩放；FSDP 下是每卡 micro-batch） |
| `--checkpointing` | 激活检查点（省显存，慢一些） | 建议开 | `h100x4` 必开 |
| `--date-tag` | 输出目录追加日期后缀，避免覆盖 | 建议加 | 建议加 |

完整命令按机器取：

- **本机 5090**：`readme_zh copy5090.md` 第七节 .2（三条：`all --sentiment dsa` 主力、`off` 纯量价对照、`train` 只训最终集成）。
- **H100 多卡**：`readme_zh_h100.md` 第三节（`DataParallel` 与 `torchrun` + `FSDP` 两套写法、后台监控、异常判断、`--date-tag` 说明）。

**异常判断（通用）**：`tail -f` 长时间无新行、进程消失，或日志出现 `OOM` / `CUDA error` / `Traceback` 即为中断；先看 `run_manifest.json` 与 `history/` 里的快照，再决定重跑还是续训（续训见 `readme_zh_h100.md` Q4.5）。

> **输出目录按日期命名**：`--date-tag` 不带值时追加当天日期 `_YYYYMMDD`（如 `sf_1h_1b_20261211`），也可传自定义标签（`--date-tag exp1`）；目录已带日期后缀时不重复追加；`signal` / `rebacktest` / `execute` 会自动定位同名目录下**最新**的日期目录。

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

### 6. 1.21B FSDP 实测记录（H100 多卡，跨机参考）

3 卡 H100 上 `--hw h100x4_1b` 的完整实测：参数量 **1.21B**（`d=2048`、20+4 层、`lookback=224`、`patch=7`）、吞吐 `0.18M tok/s`、单卡峰值显存 `50.7 GiB`、`6/14` 轮触发早停、`final_model.pt` 4.85 GB；并记录了「最优轮次落在第 1 轮」的过拟合诊断，以及 2026-12-12 用 40 轮续训（best val IC `0.0343`）对该判断的更正。

完整表格、诊断分析与推理注意事项见 `readme_zh_h100.md` 第四节。本机 5090（31.3 GiB）无法训练该规模，本节仅作跨机参考。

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

按顺序试：① `nvidia-smi` 看是否有其它进程占用显存（Streamlit 面板、IB Gateway、其它推理进程），必要时先关掉；② 减小 `--batch-dates`（5090 上 64 → 48 → 32）；③ 加 `--checkpointing`（激活重计算，用算力换显存）；④ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（减少显存碎片）。

H100 多卡的显存问题（`batch_dates` 的「总批 / 每卡 micro-batch」语义、`DataParallel` 主卡 OOM、验证阶段 OOM）见 `readme_zh_h100.md` 的 Q3-H100。

### Q4：多卡（H100）的 `epochs` 设置、断点续训、`invalid device ordinal`？

这三类问题只出现在 `torchrun` + `FSDP` 多卡流程，已迁移到 `readme_zh_h100.md` 的 Q4 / Q4.5 / Q6。

### Q5：如何后台训练、避免误触 Ctrl+C 中断？

前台跑一旦误按 `Ctrl+C`（`KeyboardInterrupt`）就前功尽弃。通用做法：先 `mkdir -p logs`（日志目录不存在会 `Exit 1`），再用 `nohup ... > logs/xxx.log 2>&1 &` 挂后台，并把 `$!` 写进 pid 文件方便停。

两台机器的具体命令（解释器路径与档位不同）：
- 本机 5090：`readme_zh copy5090.md` 第七节 .2
- H100 多卡：`readme_zh_h100.md` 第三节与 Q5

**铁律：`--nproc_per_node` 必须等于 `CUDA_VISIBLE_DEVICES` 里的卡数**（仅 `torchrun` 多卡流程适用）；`init_distributed()` 会先做这项校验，直接打印修正命令，而不是只抛底层 `AcceleratorError`。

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
