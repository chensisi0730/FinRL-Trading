# FinRL-Trading · H100 服务器训练手册（`4×H100 80G`）

> **适用机器**：`dmin@172.16.200.184`（8 张 H100 80G，实际训练常用 3–4 张）。
> 本文件承接 `readme_zh.md` 中所有 **H100 专属**内容：环境搭建、多卡训练（`DataParallel` / `FSDP`）、1.21B 实测记录、多卡故障排查。
>
> - 本机 **RTX 5090（31.3 GiB 单卡）**请看 `readme_zh copy5090.md`
> - **RTX PRO 5000（72 GiB 单卡）**请看 `readme_zh_pro5000.md`
> - 通用流程（数据下载、情绪开关、组合回测、结果复现性）看 `readme_zh.md`

---

## 一、环境搭建（conda + PyTorch 2.13.0+cu130）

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
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --force-reinstall --no-deps /tmp/pip-unpack-*/torch-2.13.0+cu130-cp311-*.whl                    # 替换为 cu130 主包（若本地缓存已被清理，用官方源重下）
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
> 说明 2：环境创建后已实测 `$PY scripts/run_stockformer_1h.py prepare` 成功。
> 说明 3：本机 `dmin` 的 conda 环境与 5090 那台的 base 环境互相独立，**不要把两边的 `PY` 混用**。

---

## 二、硬件档位与显存约束（`--hw`）

| 档位参数 (`--hw`) | 适用机器 | 日线 (`1d`) 参数量 | 小时线 (`1h`) 参数量 | 并行与显存优化机制 |
| :--- | :--- | :---: | :---: | :--- |
| `h100x4` | 4 卡 `H100` 80G（320G） | `31.86M` (`d=512, 6+4层`) | `202.81M` (`d=1024, 12+4层`) | 单命令 `DataParallel`（数据并行） |
| `h100x4_1b` | 4 卡 `H100` 80G（320G） | `1.21B`（12.1 亿参数） | `1.21B` (`d=2048, 20+4层`) | `torchrun` + `FSDP FULL_SHARD`（完全分片数据并行）+ 梯度检查点 |
| `h100x4_10b` | 4 卡 `H100` 80G（320G） | `10.09B`（100.9 亿参数） | `10.09B` (`d=4096, 44+6层`) | `torchrun` + `FSDP FULL_SHARD` + 梯度累积 `2×8` |

**`batch_dates` 的语义差别（最容易踩的坑）**：

- **单进程 `DataParallel`（`WORLD_SIZE=1`）**：`batch_dates` 是「总批」，`nn.DataParallel` 会把它均分到各卡。`SFConfig._scale_batch_for_gpu_count()` 会按可见卡数等比缩放，保证每卡样本数与 4 卡设计一致（4 卡→128、3 卡→96、2 卡→64，即每卡 32）。
- **`torchrun` 多进程 FSDP（`WORLD_SIZE>1`）**：`batch_dates` 是「每卡 micro-batch」，每个 rank 都吃满整份。若沿用 128 会直接 OOM，因此自动缩到 `batch_dates // 4`（128→32）。
- 显式 `--batch-dates` 与 `auto_fit_free_vram()` 仍可在这之后覆盖。

**共享集群注意**：本机 8 张 H100 常被 `vLLM`（大语言模型推理引擎）等进程占用（`nvidia-smi` 可查）。`--hw h100x4` 会用 `nn.DataParallel` 把模型复制到**所有可见 GPU**，撞上被占满的卡就 `CUDA out of memory`。训练前先确认空闲卡，用 `CUDA_VISIBLE_DEVICES=0,1,2` 只暴露空闲卡。

---

## 三、多卡训练命令

> **复制方式**：下面每条命令都是**一整行**（解释器已写成 `dmin` 的绝对路径），请整行复制；多行 `\` 续行容易被粘贴截断，导致 `unrecognized arguments: --`。

大模型训练动辄数小时到数十小时，**必须用 `nohup ... > 日志 2>&1 &` 挂到后台**：`nohup`（no hang up，忽略挂断信号）让进程不理会 SSH 断连 / 笔记本合盖时终端发来的 `SIGHUP`（挂断信号），否则网络抖一下训练就白跑。同时把标准输出与标准错误一起重定向到 `logs/` 下的日志文件，事后可直接喂给 `plot_train_curves.py` 画曲线。

```bash
mkdir -p logs

# ① 在 5090 / PRO 5000 上自动识别显卡（单卡机走这条路）
nohup /home/dmin/miniconda3/envs/finrl/bin/python scripts/run_stockformer_1h.py all --hw auto --sentiment dsa --batch-dates 24 --grad-accum 2 --checkpointing > logs/sf_1h_auto_$(date +%Y%m%d).log 2>&1 &
echo $! > logs/sf_1h_auto.pid

# ② 在 H100 上训练 202.8M 模型（--hw h100x4 是「单进程 DataParallel」档，直接 $PY 跑，别配 torchrun）
#    batch_dates=128 是「总批」语义，脚本会自动按可见卡数缩到 96（3 卡时每卡 32 个样本）
#    必须加 --checkpointing（梯度检查点）：202M 的截面注意力激活很大，不开会 OOM（实测主卡 79G 溢出）
CUDA_VISIBLE_DEVICES=0,1,2 nohup /home/dmin/miniconda3/envs/finrl/bin/python scripts/run_stockformer_1h.py train --hw h100x4 --sentiment off --checkpointing --out-dir src/strategies/output/sf_1h_h100 --date-tag > logs/sf_1h_h100_$(date +%Y%m%d).log 2>&1 &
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

**异常判断**：`tail -f` 长时间（超过单轮耗时）无新行、进程数骤减（≠ `1 + N`）、或日志出现 `OOM` / `CUDA error` / `Traceback` 即为异常中断。中断后用 `--resume` 接着训（见 Q4.5），已训轮数存于 checkpoint 的 `epochs_done` 字段。

> 若训练机还会被更强制的断开策略杀会话（如运维定时清理空闲终端），把 `nohup` 换成 `setsid nohup ...` 让进程脱离当前会话（session）即可；代价是 PID 文件里的号可能不是最终进程号，清理时改用 `pkill -f`。

> **输出目录按日期命名**：`--date-tag` 不带值时追加当天日期 `_YYYYMMDD`（如 `sf_1h_1b_20261211`），也可传自定义标签（`--date-tag exp1` → `sf_1h_1b_exp1`），目录已带日期后缀时不重复追加；`signal` / `rebacktest` / `execute` 不用写日期，会自动定位同名目录下**最新**的日期目录。

---

## 四、1.21B FSDP 实测记录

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

1. **最优轮次落在第 1 轮**：`ep01 IC=0.0224` 之后 ep02~ep06 全部更低（0.0054 / 0.0162 / 0.0164 / 0.0120 / 0.0183），而训练 loss 从 `+0.3515` 一路降到 `-0.1922`。训练集充分拟合、验证集零增益，属于「过拟合 + 模型容量相对样本量过大」的组合信号——495 只股票 × 6284 个训练时间步，摊到 1.21B 参数明显偏少，`d=2048` 的容量冗余。要改善优先降学习率（`--lr 2e-5`，默认 `8e-5`）并提高 `weight_decay`，其次才是加长历史；单纯加大 `--epochs` 没有意义，早停会先停。（**2026-12-12 更正**：此判断被 40 轮续训推翻，见 Q4.5——充分训练后 best IC 达 0.0343。）
2. **落盘阶段出现过一次 OOM 告警**：`[rank2] ... trying to allocate 8564768768 bytes (free: 6141050880)`，发生在 rank-0 汇总全量 `state_dict` 的 all-gather 阶段；靠 `FullStateDictConfig(offload_to_cpu=True, rank0_only=True)` + `limit_all_gathers=True` 重试后仍成功保存。可暂不处理，但保存期间不要并行跑其它吃显存的任务。

> **推理必须带 `--hw h100x4_1b`**：`load_final()` 用 checkpoint 里存的 `config` 还原网络结构（不受命令行影响），但 `lookback=224` 的滑窗切片取自命令行 `cfg`，档位填错会形状不匹配。`--hw` 里的 `x4` 只是档位代号，3 卡同样适用。

---

## 五、多卡故障排查（QA）

### Q3-H100：训练报 `CUDA out of memory`？

1. **显存被其它进程占满**：本机 8 张 H100 常被 vLLM 等进程占用，`--hw h100x4` 的 `nn.DataParallel` 会复制模型到所有可见 GPU，撞上被占满的卡就 OOM。先 `nvidia-smi` 确认空闲卡，用 `CUDA_VISIBLE_DEVICES=0,1,2,3` 只暴露空闲卡。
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
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 scripts/run_stockformer_1h.py train --hw h100x4_1b --sentiment dsa --out-dir src/strategies/output/sf_1h_1b_20261211 --resume --epochs 40 --patience 40
```

> 续训时 `--out-dir` 直接给带日期的目录（如 `sf_1h_1b_20261211`），不要再叠加 `--date-tag`（那会生成新日期目录、找不到旧 checkpoint）。

### Q5：如何后台训练、避免误触 Ctrl+C 中断？

前台跑一旦误按 `Ctrl+C`（`KeyboardInterrupt`）就前功尽弃。用 `nohup` 挂到日志（注意先 `mkdir -p logs`，否则日志重定向会因目录不存在而 `Exit 1`）：

```bash
cd /home/dmin/gen-ego-world/ib/FinRL-Trading
mkdir -p logs
source /home/dmin/miniconda3/etc/profile.d/conda.sh
conda activate finrl
nohup env CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_stockformer_1h.py train --hw h100x4 --sentiment dsa --out-dir src/strategies/output/sf_1h_h100 --date-tag --batch-dates 64 --checkpointing > logs/sf_1h_train.log 2>&1 &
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

## 六、跨机同步

```bash
# 把本仓库同步到 H100 服务器（默认排除 data/、.env、日志；--only <路径> 只传指定项）
./scripts/sync_to_server.sh
./scripts/sync_to_server.sh --only scripts/run_stockformer_1h.py
```

同步目标：`dmin@172.16.200.184:/home/dmin/gen-ego-world/ib/FinRL-Trading`。

---

> 返回：通用流程见 `readme_zh.md`；`RTX 5090` 单卡见 `readme_zh copy5090.md`；`RTX PRO 5000` 72G 单卡见 `readme_zh_pro5000.md`。
