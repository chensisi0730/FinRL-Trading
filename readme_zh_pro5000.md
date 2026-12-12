# FinRL-Trading · RTX PRO 5000 训练手册（72 GB 单卡）

> **适用机器**：单张 `NVIDIA RTX PRO 5000`（72 GB 显存），单卡训练，不使用 `torchrun` / `FSDP` / `DataParallel`。
> 本文件只写**这台机器**的操作；数据下载、情绪开关、组合回测、结果复现性等通用流程见 `readme_zh.md`。

| 文档 | 内容 | 机器 |
| :--- | :--- | :--- |
| `readme_zh.md` | 通用流程（数据 / 策略 / 回测 / 复现性 / 术语） | 任意 |
| `readme_zh copy5090.md` | 单卡 32G 命令与实测基线 | `RTX 5090` 32G |
| **`readme_zh_pro5000.md`（本文件）** | 单卡 72G 命令、更大窗口与更多种子集成 | `RTX PRO 5000` 72G |
| `readme_zh_h100.md` | 多卡 `DataParallel` / `FSDP`、1.21B 实测 | `4×H100 80G` |

---

## 一、环境准备

要求与项目一致：**Python >= 3.11** + **PyTorch >= 2.0**（与本机驱动匹配），依赖按 `requirements.txt` 安装。

```bash
# 1) 确认这台机器的解释器（把 <PY> 换成实际路径，下文同）
PY=<该机器的 Python 解释器>
$PY -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
$PY -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory/2**30,1),'GiB', torch.cuda.is_bf16_supported())"
# 期望：能看到 72 GiB 左右的总显存，is_bf16_supported() = True

# 2) 安装依赖（首次）
pip install -r requirements.txt
# 若 finnhub 已下架 / xgboost 拉错 nccl：
grep -vE "^(finnhub|xgboost|torch)" requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt
```

> 说明 1：本文件**不假定**这台机器的 conda 路径（不同机器用户名不同）。请用 `which python` / `conda info --base` 确认后填进 `PY`。
> 说明 2：系统自带的 `/usr/bin/python3` 通常没有 torch 或版本过低，不要用。
> 说明 3：这台机器是**单卡**，不要照搬 `readme_zh_h100.md` 里的 `CUDA_VISIBLE_DEVICES=...` / `torchrun --nproc_per_node=...`。

---

## 二、硬件档位：`--hw pro5000`

`src/stock_former/config.py` 中 `HARDWARE_PROFILES["pro5000"]` / `HARDWARE_PROFILES_1H["pro5000"]` 的实测档位：

| 项目 | 日线 `1d` | 小时线 `1h` |
| :--- | :--- | :--- |
| 参数量 | `12.62M` | `85.81M` |
| `d_model` | `384` | `768` |
| 层数（时序 + 横截面） | `4 + 3` | `8 + 4` |
| `heads` | `8` | `12` |
| `lookback` | `80`（4 个月） | `224`（32 个交易日 × 7 根 1h） |
| `patch` | `4` | `7` |
| `batch_dates` | `80` | `64`（`grad_accum=1`） |
| `epochs` / `lr` | `20` / `1.8e-4` | `15` / `1.5e-4` |
| 种子集成 `ensemble` | **5** | 3 |
| `torch.compile` | 开 | 开 |
| 并行方式 | 单卡 | 单卡 |

**与 5090（32G）的差别（同一份代码、同一份面板）**：

| 项 | `5090` 32G | `pro5000` 72G |
| :--- | ---: | ---: |
| 日线参数量 | 4.05M | **12.62M**（≈3.1×） |
| 小时线参数量 | 12.65M | **85.81M**（≈6.8×） |
| 日线 `lookback` | 64 | **80** |
| 小时线 `lookback` | 140 | **224** |
| 日线种子数 | 3 | **5** |
| 显存峰值（参考） | 约 19–31 GiB | 需按 `batch_dates=80/64` 实测（72 GiB 余量充足） |

> 容量大一档 ≠ 收益一定更高：样本量固定（约 5000 个交易日 × 499 只），容量上去后更容易过拟合，务必看**验证/测试 IC 与样本外组合指标**，不要只看训练 loss。

---

## 三、训练命令

> **复制方式**：下面每条都是**一整行**，请整行复制。先把 `/path/to/python3` 换成这台机器实际的解释器路径（用 `which python` 或 `conda info --base` 查），再整行执行；不要只复制中间几行，否则会出现 `unrecognized arguments: --` 或 `$PY` 未定义。

```bash
mkdir -p logs

# ① 日线：5 种子集成（pro5000 默认 ensemble=5），滚动样本外 + 最终模型 + 最新信号
nohup /path/to/python3 scripts/run_stockformer.py all --hw pro5000 --sentiment off --compile --out-dir src/strategies/output/stock_former_pro5000 > logs/sf_1d_pro5000_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1d_pro5000.pid

# ② 小时线：3 种子集成，DSA 情绪档（F=24 / M=11）
nohup /path/to/python3 scripts/run_stockformer_1h.py all --hw pro5000 --sentiment dsa --out-dir src/strategies/output/sf_1h_pro5000 > logs/sf_1h_pro5000_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_pro5000.pid

# ③ 只训最终集成（跳过滚动回测，最快拿到可推理的 final_model.pt）
nohup /path/to/python3 scripts/run_stockformer_1h.py train --hw pro5000 --sentiment dsa --out-dir src/strategies/output/sf_1h_pro5000 > logs/sf_1h_pro5000_train_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_pro5000_train.pid
```

说明：

- `--sentiment` 四档（`off` / `dsa` / `news` / `all`）的维度差异见 `readme_zh.md` 第五节；小时线 `dsa` 是 `24+11`、日线 `dsa` 是 `24+9`，**不要混用模型与特征档**。
- 想给输出目录加日期后缀，可改用 `--date-tag`（不带值 = 当天 `_YYYYMMDD`），避免覆盖上一次实验；`signal` / `rebacktest` / `execute` 会自动定位同名目录下最新的日期目录。
- 72G 显存下 `torch.compile` 有明显收益（融合内核 + 减少访存），默认开启；只有做"严格复现"实验时才需要 `--deterministic --no-compile`。

**后台监控**：

```bash
# 实时进度：loss / val IC / tok/s / 显存峰值
tail -f logs/sf_1h_pro5000_$(date +%Y%m%d).log

# 显存与利用率（72G 卡通常利用率 95%+，显存留 10–20 GiB 给验证与保存阶段）
nvidia-smi
watch -n 5 nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv

# 进程与停止
ps aux | grep run_stockformer | grep -v grep
kill $(cat logs/sf_1h_pro5000.pid)
```

**异常判断**：日志长时间无新行、进程消失、出现 `OOM` / `CUDA error` / `Traceback` 即中断。中断后先看 `run_manifest.json` 与 `history/` 快照，再决定重跑还是续训。

---

## 四、与另外两台机器的结果可比性

不同 `--hw` 档位 = **不同模型容量**，指标不能直接横向对比（"pro5000 年化更高" 可能只是模型更大、也可能只是这 12 年的运气）。要做公平对比，必须固定：

1. **同一面板**：`data/stock_former/panel.npz`（日线）或 `data/stock_former_1h/panel_1h.npz`（小时线）；
2. **同一情绪档**：`--sentiment` 完全一致；
3. **同一折年份**：`--years` 一致（日线默认 2015–2026 共 12 折，小时线只有 2022–2026 共 5 折）；
4. **同一组合规则**：`top_k` / `hold_buffer` / `rebalance_days` / `cost_bps` 一致；
5. **确认可复现条件**：`run_manifest.json` 里的 `git` 与 `deterministic` 一致（详见 `readme_zh.md` 第十节）。

> 训练默认非逐位可复现（`bf16` + `TF32` + 注意力反向原子累加），同一命令重跑年化会有约 `±1` 个百分点波动；`1pp` 以内的差异不足以说明档位优劣。

---

## 五、常见问题

### Q1：`CUDA out of memory`

按顺序：① `nvidia-smi` 看是否有其它进程占卡；② `--batch-dates` 减半（日线 80 → 48/40，小时线 64 → 32/24）；③ 加 `--checkpointing`（激活重计算）；④ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。**不要改 `--hw`**，那会改变模型结构，实验不再可比。

### Q2：日志显示 `hw=auto` 或档位不对？

`--hw auto` 的判定在 `SFConfig.detect_hw_profile()`：单卡显存 ≥ 55 GiB 且不满足"≥2 卡且 ≥73 GiB"时判为 `pro5000`。本机请**显式写 `--hw pro5000`**，避免插卡/换机后档位漂移。确认方式：日志首行 `hw=pro5000`，或看 `run_manifest.json` 的 `config.hw_profile`。

### Q3：能不能用多卡？

这台是单卡，`--hw pro5000` 的 `multi_gpu=False`。多卡（`DataParallel` / `FSDP`）请到 `4×H100` 那台机器，见 `readme_zh_h100.md`。

### Q4：5 种子集成太慢，能减到 3 个吗？

可以：`--ensemble 3`。代价是集成分数方差变大（单折 IC 抖动更明显）。若只是想快速验证流程，用 `--quick`（2 折 × 2 轮 × 1 种子）。

### Q5：想严格复现某次结果？

```bash
$PY scripts/run_stockformer.py all --hw pro5000 --sentiment off --deterministic --no-compile --out-dir src/strategies/output/stock_former_pro5000_repro
```

`--deterministic` 会关 `TF32`、启用确定性内核（注意力反向也走确定路径），两次运行的 `oos_metrics.csv` / `oos_returns.csv` md5 一致；代价是吞吐下降 `5%–20%`。

---

## 六、跨机数据与产物

```bash
# 同步代码到其它机器（默认排除 data/、.env、日志）
./scripts/sync_to_server.sh --only scripts/ src/stock_former/
```

- 面板缓存与模型产物体积较大（`panel.npz` 约 130 MB、`final_model.pt` 几十 MB 至数 GB），跨机传之前先确认目标机器磁盘空间。
- 三台机器的输出目录建议按机器命名：`stock_former`（5090）/ `stock_former_pro5000`（本机）/ `sf_1h_h100`（H100），避免同名覆盖。

---

> 返回：通用流程见 `readme_zh.md`；`RTX 5090` 单卡见 `readme_zh copy5090.md`；`4×H100` 多卡见 `readme_zh_h100.md`。
