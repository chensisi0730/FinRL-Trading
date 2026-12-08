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
