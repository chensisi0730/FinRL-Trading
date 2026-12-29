# AGENTS.md — FinRL-Trading (FinRL-X)

本仓库是 [AI4Finance-Foundation/FinRL-Trading](https://github.com/AI4Finance-Foundation/FinRL-Trading) 的 fork（origin: chensisi0730/FinRL-Trading），在上游基础上新增了 IBKR 集成与 Top20 市值数据脚本。本地提交信息使用中文。

## 运行命令

```bash
# 主入口：回测 / 单日信号 / 模拟盘（自动 pip 安装缺失依赖 + 下载行情数据）
./deploy.sh --strategy adaptive_rotation --mode backtest              # 默认 2023-01-01 ~ 2024-12-31
./deploy.sh --strategy adaptive_rotation --mode single --date 2024-12-31
./deploy.sh --strategy adaptive_rotation --mode paper --dry-run      # 模拟盘预览，需 .env

# 直接跑策略 runner（等价于 deploy.sh 第 3 步）
python3 src/strategies/run_adaptive_rotation_strategy.py \
    --config src/strategies/AdaptiveRotationConf_v1.2.1.yaml \
    --data-dir data/fmp_daily --backtest --start 2023-01-01 --end 2024-12-31

# Streamlit 面板（端口 8501）——注意：不能用 src/main.py，见下方踩坑点
streamlit run src/web/app.py

# IBKR 模拟盘回测 + 调仓（需先启动 IB Gateway/TWS）
python3 scripts/run_top20_backtest_and_ib_paper.py --market all --timeframe both --trade-market sp500 --budget 100000
python3 scripts/run_top20_backtest_and_ib_paper.py --execute         # 实际下单（默认只预览）
python3 scripts/run_top20_backtest_and_ib_paper.py --status-only     # 查看挂单
python3 scripts/run_top20_backtest_and_ib_paper.py --cancel-all      # 撤销全部挂单
```

- 新策略必须在 `deploy.sh` 顶部 `STRATEGIES` 注册表中登记一行 `name|config.yaml|runner.py`，否则 `--strategy` 找不到。
- `deploy.sh` 数据下载失败任一标的即整体退出（非零）；用 `--skip-download` 跳过。

## 验证方式（无测试套件）

仓库**没有任何测试**（requirements 里有 pytest 但无 tests/），也没有 CI 和 pre-commit。改动后的验证手段：

- 导入冒烟：`python3 -c "from src.xxx import yyy"`（必须从仓库根目录运行）
- 跑一次短区间回测：`./deploy.sh --strategy adaptive_rotation --mode backtest --start 2024-01-01 --end 2024-03-01`

## 高频踩坑点

- **`ib_insync` 不在 requirements.txt**，但 `src/trading/ib_manager.py` 和 `scripts/backfill_1h_from_ib.py` 依赖它。改 IB 相关代码前先 `pip install ib_insync`。
- **两套 import 风格并存**：`deploy.sh` 内嵌脚本和 `scripts/` 用 `from src.xxx import ...`（需仓库根在 path 上）；`python3 src/main.py` 则把 `src/` 插入 sys.path，用 `from config.settings import ...`。Docker 通过 `PYTHONPATH=/app/src:/app` 同时支持两者。
- **数据目录需先下载才存在**：`data/fmp_daily/{SYMBOL}_daily.csv`（名字带 fmp 但实际由 deploy.sh 从 Yahoo 下载），列为 `date,open,high,low,close,volume`；`data/top20_10y/` 由 `scripts/download_top20_marketcap_10y.py` 生成。
- **历史事件数据（SEC EDGAR 8-K/6-K）**：`scripts/fetch_edgar_8k.py` 走官方免费接口拉 2004 年至今的重大事件公告（实测 266,642 条 / 864 家，面板 499/499 覆盖），写入 `data/stock_former/news_sentiment_cache.sqlite`（`source='sec_edgar_8k'`，item 编号规则打分，不调大模型）。必须带 `User-Agent`（`SEC_USER_AGENT`）且 ≤10 请求/秒；`data.sec.gov` 只给最近约 1000 条，**必须顺 `filings.files[]` 拉 `-submissions-00N.json` 历史归档才能覆盖 20 年**；`acceptanceDateTime` 名义是 `Z` 实为美东时间。三个坑：① 成分股表是快照表（止于 2026-04-17），**不能拿它当申报日期窗口**（会把 BUD 这类窄窗口代码的事件全筛掉），默认已关闭；② 官方 ticker→CIK 会把 XOM 指到新设控股壳，走 `ticker_cik_override.csv`；③ 外国 ADR（ASML/BP/BUD…）只报 6-K，要加 `--include-6k`。
- **模拟盘安全护栏**：deploy.sh paper 模式无 `.env` 直接报错退出，且拒绝非 paper 账户；IB 端口 4002（IB Gateway 模拟）/ 7497（TWS 模拟）视为 paper。下单前先用 `--dry-run`（deploy.sh）或默认预览模式（scripts）。
- **IB 期货不能用 `Stock(SMART)`**：必须 `Future(symbol, exchange=<CME/CBOT/NYMEX/COMEX>, lastTradeDateOrContractMonth=YYYYMM)`，空交易所查询合约链最可靠但返回的合约可能挂 QBALGO，需回写真实清算所。期货试单/体检用独立脚本 `scripts/ib_futures_trade.py`（check/quote/order/positions/close，默认 dry-run + `--max-qty 5`），不要去改只做股票的 `src/trading/ib_manager.py`。
- **本机（Linux）IB Gateway 的 API 端口是 4000 不是 4002**：`~/Jts/jts.ini` 里 `LocalServerPort=4000`、`ApiOnly=true`、`[Logon] tradingMode=p`（模拟盘）。`scripts/ensure_ib_gateway.sh` 是 macOS 专用（`/Users/css` 硬编码 + `open -a` + IBC），在本机用不上；直接 `cd ~/ibgateway && nohup ./ibgateway &`（Gateway 10.53）后需人工登录，端口监听 ≠ 已登录。
- `src/main.py` 的所有子命令都会 ImportError：模块级 `from utils.logging_utils import setup_logging`（该文件不存在），且 `trade`/`backtest`/`data` 子命令导入的 `main()` 在对应模块中并不存在。面板只能用 `streamlit run src/web/app.py`；实盘/回测改用 `scripts/` 或直接运行对应模块。
- `python3 src/main.py trade` 的替代入口：`src/trading/trade_executor.py` 的 `if __name__ == "__main__"` 块（读 `data/ml_weights.csv`），且 `create_trade_executor_from_env()` 默认 `TRADING_BROKER=ib`。
- `docs/trading_calendar_guide.md` 是 **GBK 编码**，UTF-8 直接读会乱码（`iconv -f GBK -t UTF-8` 查看）。
- `setup.py` 的 `install_requires` 故意排除 torch，但 `requirements.txt` 包含 `torch>=2.0.0`；`finrl`/`finrl-dashboard` 等 console script 需先 `pip install -e .` 才存在。
- Python 版本要求 >=3.11（Dockerfile 用 python:3.11-slim）。

## 架构要点

- **权重为中心的契约**：策略实现 `BaseStrategy.generate_weights(data) -> StrategyResult`，输出目标持仓权重；回测（`src/backtest/backtest_engine.py`，基于 `bt` 库）与实盘执行（`src/trading/trade_executor.py`）消费同一权重向量，改策略时不要破坏该契约。
- `src/strategies/adaptive_rotation/` 是独立子包（engine / preprocessor / config_loader / risk_manager 等），配置 YAML 按版本号命名（如 `AdaptiveRotationConf_v1.2.1.yaml`）；deploy.sh paper 模式手工串联 preprocessor → engine → weights → AlpacaManager。
- 数据源优先级 **FMP > WRDS > Yahoo**（`src/data/data_fetcher.py` 的 `get_data_manager()`）；FMP 需 `.env` 里的 `FMP_API_KEY`，Yahoo 免费为默认。
- 配置统一走 pydantic-settings（`src/config/settings.py`）+ `.env`（从 `.env.example` 复制）。多账户 Alpaca：`APCA_ACCOUNTS=paper1,paper2` + 每账户 `APCA_<NAME>_API_KEY/_API_SECRET/_BASE_URL`。
- `IBManager`（`src/trading/ib_manager.py`）接口刻意对齐 `AlpacaManager`，可直接与 `TradeExecutor` 互换。
- ML 选股规范见 `ML_STOCK_SELECTION.md`（含 `y_return` 计算等 "CRITICAL SPEC" 章节），改 `src/strategies/ml_bucket_selection.py` 前先读。

## GPU 组合分配流水线（`src/rl_portfolio/`）

独立于旧 `finrl` 包（那些策略依赖未安装的 `finrl`），基于纯 PyTorch + bf16，适配本机 RTX 5090。

```bash
python3 scripts/run_rl_portfolio.py download --proxy http://127.0.0.1:7890
python3 scripts/run_rl_portfolio.py train --epochs 60 --batch-size 1024 --smooth 0.3 --top-k 2
python3 scripts/run_rl_portfolio.py signal --smooth 0.3
python3 scripts/run_rl_portfolio.py execute --dry-run --budget 100000 --ib-port 4002
```

- 策略 = **趋势闸门（SPY 且 QQQ > MA200）× 12 个月动量 Top-2 × 权重 EMA**；网络残差默认关闭（实测端到端在日频 ETF 上跑输该结构）。
- 样本外 2018–2025：CAGR 12.4%、Sharpe 0.79、MaxDD -15.8%（10bps 成本）；详见 `src/rl_portfolio/README.md`。
- Yahoo 直连 429 时下载器自动经 `r.jina.ai` 回退；数据缓存在 `data/rl_portfolio/prices.parquet`。
- `execute` 默认 dry-run，非 paper 端口需 `--allow-live`；IB 端口 4002/7497=模拟，4001/7496=实盘。

## RTX 5090 横截面 Transformer 选股流水线（`src/stock_former/`）

针对本机 RTX 5090（32 GB / Blackwell sm_120）设计的大吞吐个股截面排序模型（PatchTST 时序编码 + 跨股票横截面 Transformer + IC/ListNet 损失 + 3 种子集成），直接消费本地 `data/top500_20y_daily/` 与 `data/sp500_historical_constituents.csv`（注意：系统 `/usr/bin/python3` 无 torch，需用 `/home/css/miniconda3/bin/python3`）。

```bash
PY=/home/css/miniconda3/bin/python3
$PY scripts/run_stockformer.py prepare                                    # 构建 data/stock_former/panel.npz
$PY scripts/run_stockformer.py all --compile                              # 2015-2026 滚动样本外 + 最终集成模型 + 最新信号
$PY scripts/run_stockformer.py signal --top-k 25                          # 仅推理最新目标权重
$PY scripts/run_stockformer.py rebacktest --top-k 15 --cost-bps 10        # 复用已保存 OOS 分数改组合参数
$PY scripts/run_stockformer.py execute --dry-run --budget 100000 --ib-port 4002
```

- **硬件吃满实测**：面板常驻显存 + `batch_dates=64`（单步 ~54 万 Token）+ bf16 + Flash SDPA + `torch.compile`，稳态吞吐 **3.55M tok/s**，GPU 利用率 **100%**，功耗均值 **533 W**（峰值 **564 W**），总显存峰值 **30.8 GiB / 32 GiB**。
- **样本外 2015–2026（扣 10bps 成本，当日标普 500 历史成分过滤）**：Top-25 年化 **21.46%**（Sharpe **0.94**），Top-15 年化 **25.45%**（Sharpe **1.05**），显著跑赢同规则 12-1 动量（15.62%）、同池等权（16.06%）与 SPY（13.17%）；详见 `src/stock_former/README.md`。
- **训练不可逐位复现**：bf16 + TF32 + Flash Attention 反向原子累加导致同一命令重跑年化波动约 ±1pp（2026-12 实测 20.49%/0.91 vs 21.46%/0.94）；严格复现加 `--deterministic --no-compile`，且务必用 `--out-dir .../runs/<日期>` 避免覆盖生产目录（`src/strategies/output/` 未被 git 跟踪，覆盖不可回滚）。
- **文档按机器分开管理**：`readme_zh.md`（通用流程 / 复现性 / 术语）、`readme_zh copy5090.md`（RTX 5090 32G 单卡）、`readme_zh_pro5000.md`（RTX PRO 5000 72G 单卡，日线 5 种子集成）、`readme_zh_h100.md`（4×H100 80G，`DataParallel` / `FSDP`）。跑训练前先看对应机器那份，**不要混用 `PY` 解释器路径与 `--hw` 档位**。

本地有IB帐号 . 没有Alpaca账户 .

本地大模型走 OpenAI 兼容协议（OpenAI Compatible），配置写在仓库根目录 `.env`（该文件已被 `.gitignore` 忽略，**不要提交、不要上传**）：

```
OPENAI_API_KEY=<在 .env 里填，禁止写进任何被 git 跟踪的文件>
<!-- OPENAI_BASE_URL=https://cline2.ssdsadasfdasf.xyz/v1
OPENAI_MODEL=qwen3.8 -->

OPENAI_BASE_URL=http://192.168.8.105:8082/v1
OPENAI_MODEL=glm-5.3-flash

OPENAI_REQUEST_TIMEOUT=45
```

以上模型配置用来跑本地模型（新闻情绪打分、盘前新闻排雷）,
https://github.com/chensisi0730/daily_stock_analysis.git
https://github.com/chensisi0730/Financial-API
https://github.com/ZhuLinsen/daily_stock_analysis
以上是带新闻情绪打分的仓库和同花顺官方 A股金融数据服务的仓库, 尽量使用这个仓库的代码来训练策略模型和扩充数据

1. 美股长历史文本情绪（补齐 2010–2026）
不要靠实时 RSS 慢慢爬，分三段拼接最省时间：
1999–2023 底（免费开源，最快）：直接下载学术界常用的 FNSPID（Financial News and Stock Price Integration Dataset，金融新闻与股价整合数据集，HuggingFace 开源，约 297 万条美股新闻，已按股票代码和时间戳对齐）。先按标普 500 历史成分股过滤，再灌入 news_sentiment_cache.sqlite。

20 年+ 高信噪比事件（官方免费）：SEC EDGAR 8-K（美国证监会重大事件公告），通过官方免费接口拉取每家公司历年 8-K 摘要（财报超预期、并购、高管变动、诉讼），无版权问题、覆盖全历史且事件驱动信号远强于普通财经水文。
2024–至今（衔接实盘）：
免费方案：GDELT（全球事件与新闻数据库，2015 至今全量）+ 现有 build_news_sentiment_features.py 的 Google/Yahoo 分窗拉取；
付费/低成本 API：FMP（你仓库已有 FMPFetcher）、Polygon 或 Finnhub 历史新闻接口；=
社交情绪（Reddit 散户情绪）：用 Arctic Shift（Reddit 历史归档）拉取 r/wallstreetbets 与 r/stocks 近 5 年帖子按股票代码聚合，只建议用于近 2–3 年微调（Fine-tuning）或风控。


FNSPID 和SEC 财报打分
期货 CTA.

变量命名要用英文全名，容易理解。
rl_portfolio 和 StockFormer 是仓库里两条完全独立、并行的策略路线.
本地有5090 32G , PRO5000 72G, 4卡H100 80G的三个电脑,
目前可以训练和微调的策略模型是StockFormer（本项目横截面选股变换器神经网络）,探索使用强化学习的模型来训练.每次回答后需要检查是否需要写入readme_zh.md ,
代码要规范,功能模块之间耦合要低,
可以做多和做空,做空比例控制在3成, 回复要符合中国人的风俗习惯, 对英文的词汇需要备注中文释义, 最后回复"antigravity!!!"
