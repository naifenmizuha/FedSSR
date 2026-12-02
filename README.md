# FedSSR - Federated Learning Experiment Framework

FedSSR is a Python framework for federated learning experiments, supporting research on various attack and defense methods.

## Aion 数值模拟：带掩码检测与聚合

`src/mozi/aggregation.py` 中的 `aggregate(..., "aion")` 实现
[Aion（USENIX Security 2025）](https://www.usenix.org/system/files/usenixsecurity25-liu-yizhong.pdf)
Algorithm 6 的数值流程，并模拟 Algorithm 7/8 的小数编码、近似同态误差和舍入。
使用普通伪随机数替代 HPRF 计算，保留掩码对检测、聚合和阈值演化的影响；
不执行实际加密/解密、秘密共享、承诺验证、BFT 或异步协议。

每轮执行：

1. 按 `alpha_r = beta * ||x_(r-1)||_inf / hmax_effective` 缩放模拟掩码，
   得到 `y_i = x_i + alpha_r * h_i`。
2. 对 **带掩码的 `y_i`** 判断 `||y_i||_2 <= b_r`。
3. 仅聚合保留客户端的 `y_i` 和对应掩码；模拟重构掩码并消除，再舍入得到更新。
4. 保存 `s_r = ||x_r||_2 + alpha_r * ||H_r||_inf`，下一轮使用
   `b_(r+1) = b_r * s_r / s_(r-1)`。`H_r` 是重构掩码，不是各客户端范数之和。

```python
import torch
from src.mozi.aggregation import aggregate

state = {}  # 在整个训练循环中保留；每个独立聚合流使用自己的 state
generator = torch.Generator().manual_seed(42)  # CUDA 输入需使用同设备的 Generator
initial_gradient = torch.tensor([1., 1.])  # 示例 x_0；实际使用训练初始化的参考向量
for updates in [torch.tensor([[3., 4.], [30., 40.]]),
                torch.tensor([[1., 2.], [20., 30.]])]:
    update = aggregate(updates, "aion", state=state,
                       initial_bound=6.0, reduction="mean",
                       initial_gradient=initial_gradient if not state else None,
                       beta=0.2, generator=generator)
    print(update, state["bound"], state["keep"])
```

- `initial_bound` 必须显式给出，示例的 6.0 不是通用推荐值；应按任务的更新尺度设置。
  首两轮历史不足时保持初始阈值，从第三轮开始调整。不限制调整比例必须小于 1。
- 首轮必须给出与一条更新形状相同的 `initial_gradient`，用于初始化掩码尺度；
  后续自动使用上轮去掩码聚合输出。若显式给全零向量，首轮掩码尺度会按公式变成零。
- 默认 `reduction="sum"` 对应 Algorithm 6 的求和；`"mean"` 为现有训练框架的均值适配。
  均值模式先对恢复的总和舍入，再除以保留人数；历史中的梯度和掩码同时取均值。
  不允许中途更换聚合方式、精度或掩码参数。
- `state["keep"]` 是本轮输入行的保留标记，`norms` 为带掩码范数，`bound` 为本轮阈值。
  `alpha`、`mask_linf`、`gradient_norm`、`score_history` 记录阈值公式的各项。
  过滤是逐轮进行的，不永久封禁客户端；不读取真实攻击者标签。
- NaN/Inf 更新被剔除；全部剔除则报错且不推进状态。历史范数分母为零时保持阈值。
  失败调用可能消耗随机数。退化处理以及首两轮初始化是工程约定。
- 输入为客户端梯度/模型增量，形状为 `[n_clients, *update_shape]`。
  `aggregation='aion'` 通过专用 `AionHandler` 在客户端更新上检测和聚合，
  支持 `method='baseline'`、单个诚实服务器和 `selection_fraction=1.0`。

数值模拟约定：

- 默认 `beta=0.2` 来自论文；`hmax=2**31-1`、`decimal_places=6` 是可配置的模拟选择，
  不声称与作者密码学实现的逐比特输出一致。模拟 HPRF 为 `[0,hmax]` 上均匀整数，
  采用非负有限域代表元；每轮重新采样。
- 将输入更新舍入到 `decimal_places` 位，用
  `scale=10**(decimal_places+ceil(log10(2*q)))` 编码掩码，同时令
  `hmax_effective=hmax/scale`，避免小数编码意外改变 `beta` 指定的掩码幅度。
- 对保留的 `k` 个客户端，模拟 `sum(h_raw_i)-H_raw=e`，每个误差元素从
  `[-(k-1), k-1]` 均匀采样；这是符合论文误差界的实验约定，并非真实 LWE 误差分布。
  去掩码后残差为 `alpha*e/scale`，再按 Algorithm 8 舍入。某些参数（例如过小的
  `hmax`）会使残差在舍入后仍然存在，模拟会保留该影响，不强制返回原始明文均值。
- `raw_masks` 可传入与客户端更新同形状的整数张量；`reconstruction_error` 可指定
  与单条更新同形状的整数误差。二者用于确定性对照，省略时随机生成。
- `decimal_places=None` 为理想误差已消除的对照模式：仍然加掩码、检测、去掩码，
  仅关闭小数量化和近似同态误差。旧版无掩码 `state` 不兼容，需重新初始化。

验证：`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m unittest discover -s tests -v`。
本实现用于无密码学的算法实验，不提供安全聚合隐私保证，也不代表论文数值结果复现。

### Aion 配置与运行

`conf/aion.toml` 沿用 FedGT 的 CIFAR-10/CNN、IID、15 客户端、3 个攻击者、
20 轮、每轮 1 epoch、学习率 0.05、ascent 攻击和种子 42。保留 100 个训练样本
以保持数据划分设置一致，但 Aion 不使用这个验证集。默认 CPU，数据路径 `/data`。

```bash
# 单独运行 Aion
uv run python aion_run.py
# GPU
uv run python aion_run.py --device cuda:0
# 同种子、同划分、同初始模型的 FedAvg/Aion 对照
uv run python aion_run.py --compare --device cuda:0
# 也可通过统一入口运行配置
uv run python -m src.main -c conf/aion.toml --device cuda:0
```

`aion_run.py` 支持 `--config`、`--datapath`、`--seed`、`--n-round`、`--n-epoch`、
`--num-workers`、`--threads`，以及 `--initial-bound`、`--initial-linf`、`--beta`、
`--decimal-places`。缺少种子时使用 42，掩码使用独立随机数生成器。

初始阈值 `aion_initial_bound=10.0` 和参考尺度 `aion_initial_linf=0.01` 是显式的
实验起点，未进行效果调参；首轮参考向量的所有元素设为该尺度，仅使用其无穷范数。
从第二轮开始使用上轮聚合输出。每轮都检测全部客户端，不采用 FedGT 的第五轮一次检测
和永久剔除。全部客户端被过滤时终止并报错，不自动放宽阈值。
`ascent` 是保持范数的符号翻转攻击，范数过滤不保证检出这类攻击。

单跑、对照和批跑统一写入 `output/aion_<批次>/`，可以用 `--output` 指定批次路径。
每项作业保存在 `runs/<run_id>/`，包含生效的 `config.toml`、`status.json`、
`console.log`、`experiment.log` 和 `rounds.parquet`。Aion 作业另有逐轮
`detection.jsonl`，记录阈值、掩码尺度、带掩码范数、保留人数和剔除 ID。
批次根目录的 `summary.csv` / `summary.parquet` 汇总各项状态、耗时、实际及预期轮数、
性能和 Aion 的最终过滤结果。`rounds.csv` / `rounds.parquet` 包含逐轮 loss/acc 和
运行元数据。准确率范围为 0–1，`rnd` 和剔除 ID 从 0 开始，`round` 从 1 开始。
失败实验保留已写出的轮次。若评估指标非有限，脚本将该指标写为空值并标记作业失败。
通过 `src.main` 启动时，继续使用统一入口的 `log/` 产物。

### 批量运行 template 的全部攻击（Aion）

`conf/aion_templates/` 对应 `conf/template/` 的六个攻击配置。沿用 CIFAR-100、
ResNet、IID 划分、20 个客户端、5 个攻击者和各模板的 GPU 分配。每项训练 250 轮，
每轮 5 个 epoch。Aion 使用单个诚实服务器，且每轮由全部客户端参与。

```bash
# 生成六项作业的配置快照和计划
uv run python aion_batch.py --dry-run --device cuda:0 --output output/aion_suite
# 按相同配置执行计划或续跑
uv run python aion_batch.py --resume --device cuda:0 --output output/aion_suite
# 使用多个种子重复运行
uv run python aion_batch.py --device cuda:0 --seeds 42 43 44 --output output/aion_repeats
# 从已保存的产物重新汇总
uv run python aion_batch.py --collect-only --output output/aion_suite
# 单独运行一个模板
uv run python aion_run.py --config conf/aion_templates/aion_ascent.toml
```

`./aion_batch.sh` 也可启动同一批跑入口。单跑和批跑支持相同的训练参数覆盖项，
另可用 `--hmax` 覆盖模拟整数范围。续跑会跳过已成功且配置一致的作业，归档失败
或中断的产物，然后从第 1 轮重跑；续跑时沿用原来的配置参数。脚本完成后只要有作业
失败，就返回非零退出码。不同批次可使用独立的输出目录。

在一个 CIFAR-100 客户端上试跑 5 个 epoch 后，ResNet 更新的无穷范数约为 874。
模板据此设置参考尺度 1000 和初始阈值 600000，为高维掩码的 L2 范数留出余量。
这两个起始值可用 `--initial-linf` 和 `--initial-bound` 覆盖。当前实验设置用于
FedMozi 中的数值模拟，聚合进程可见明文客户端更新。

## Project Structure

### Core Files

#### `src/main.py`
- **Purpose**: Main entry point of the project
- **Features**: 
  - Provides command-line interface using Typer
  - Loads TOML configuration files
  - Supports command-line parameter overrides for config file parameters
  - Sets up logging system
  - Launches federated learning experiments

#### `batch_runner.py`
- **Purpose**: Batch experiment runner
- **Features**:
  - Supports running single configuration file or batch running all configs
  - Manages multiple parallel experiments using tmux sessions
  - Automatically cleans old log files
  - Supports all command-line parameters of main.py

#### `batch.sh`
- **Purpose**: Shell script version of batch runner
- **Features**:
  - Traverses all TOML configuration files in `conf/` directory
  - Creates independent tmux sessions for each configuration
  - Supports `--method` parameter override
  - Automatically cleans old logs and sessions

#### `process_logs.py`
- **Purpose**: Experiment result processing and analysis tool
- **Features**:
  - Reads experiment logs in Parquet format
  - Computes mean and standard deviation of Top-5 accuracy
  - Supports multiple output formats (LaTeX, Markdown, CSV, Excel)
  - Generates experiment result comparison tables

#### `logger.py`
- **Purpose**: Logging system configuration tool
- **Features**: Displays loguru logging level information

### Configuration Files

#### `conf/` Directory
- **Purpose**: Stores experiment configuration files

#### Configuration Parameters
- **Task Parameters**: Model architecture, dataset, data splitting strategy
- **System Parameters**: Number of clients, number of servers, training rounds
- **Training Parameters**: Learning rate, batch size, device configuration
- **Security Parameters**: Attack type, aggregation method, selection ratio

### Log Files

#### `log/` Directory
- **Purpose**: Stores experiment logs and results
- **Structure**:
  - `*.log`: Experiment logs in text format
  - `*.parquet`: Structured experiment data
  - Various subdirectories store results for different experiment types

### Project Configuration

#### `pyproject.toml`
- **Purpose**: Python project configuration file
- **Features**:
  - Defines project dependencies (PyTorch, NumPy, Pandas, etc.)
  - Configures UV package manager
  - Sets PyTorch index source (CPU/CUDA)

#### `.python-version`
- **Purpose**: Specifies Python version (3.13)

#### `uv.lock`
- **Purpose**: Lock file for UV package manager, ensuring consistent dependency versions

## Usage

### Running Single Experiment
```bash
uv run -m src.main -c conf/0.toml
```

### Running Batch Experiments
```bash
# Using Python batch runner
uv run batch_runner.py --batch

# Using Shell script
./batch.sh --method ours
```

### Processing Results
```bash
uv run process_logs.py --path "log/resnet/**/*.parquet" --format markdown
```

## Key Features

- Supports multiple federated learning attack methods (Ascent, Lie, MinMax, etc.)
- Flexible configuration system with command-line parameter override support
- Parallel experiment execution using tmux session management
- Comprehensive logging and result analysis tools
- Support for multiple deep learning models and datasets
- Extensible experimental framework design

## Dependencies

- Python 3.13+
- PyTorch 2.7.0+
- UV package manager
- tmux (for parallel experiment management)
## FedGT（TIFS 2025）

已实现 **FedGT-n̂m** 的客户端检测与聚合，论文为
[FedGT: Identification of Malicious Clients in Federated Learning With Secure Aggregation](https://doi.org/10.1109/TIFS.2025.3539964)，
另见[作者实现](https://github.com/johanos1/FedGT)。核心代码位于
`src/mozi/aggregation.py`，训练接入位于 `src/mozi/experiment/fedgt.py`。

一条命令运行同种子、同数据划分的 FedAvg/FedGT 对照：

```bash
OMP_NUM_THREADS=4 uv run python fedgt_compare.py --config conf/fedgt.toml
# 有 CUDA 时：
OMP_NUM_THREADS=4 uv run python fedgt_compare.py --device cuda:0
```

单独运行 FedGT：

```bash
OMP_NUM_THREADS=4 uv run python -m src.main -c conf/fedgt.toml
```

默认配置：CIFAR-10、CNN、15 个客户端、3 个攻击者、1 个诚实服务器、
20 轮、每轮 1 个本地 epoch、100 个独立干净验证样本；第 5 轮执行检测。
数据路径为本机已有的 `/data`，可通过 `--datapath ./data` 改到可写目录
（数据不存在时 torchvision 会下载）。默认 CPU，GPU 可通过 `--device cuda:0` 指定。
这会执行完整训练，并非几秒钟的冒烟测试。

结果在 `log/fedgt_fedavg.parquet`、`log/fedgt_fedgt.parquet` 和
`log/fedgt_comparison.csv`；表格给出最终/最佳准确率与最终损失，准确率范围为 0–1。
对应 `.log` 记录分组检测结果、估计攻击者数量和剔除客户端 ID（从 0 开始）。
单独运行的结果为 `log/fedgt.parquet` 和 `log/fedgt.log`。
同名实验重复运行会覆盖 Parquet/CSV，日志追加。

实现与适用范围：

- 正式版的 FedGT-n̂m 在一次群组检测后持续排除检出的客户端。15 和 30 客户端分别采用作者的 BCH(15,7) 及 (30,18) 循环码矩阵和人数查表。31 客户端采用早期预印本的 BCH(31,21) 矩阵。[正式论文](https://research.chalmers.se/publication/545240/file/545240_Fulltext.pdf) · [作者代码](https://github.com/johanos1/FedGT/blob/main/defence/group_test.py) · [早期预印本](https://openreview.net/pdf?id=rDgw3yX2aO)
- 组模型与全局模型按训练样本数加权。组效用使用验证集上的宏平均召回率（对验证集中出现的类别），和分类层权重的第一主成分一起用于 k-means、Silhouette 和 Dunn 检测。
- 用论文 Section V 的 OR trellis 前向后向算法求 APP。其余规模按 Eq. (4) 与 Eq. (15) 计算人数估计表。按 Eq. (17) 剔除恰好 n̂m 人，LLR 并列按矩阵列顺序处理。作者代码另有并列扩展处理。真实攻击者 ID 只用于事后统计。
- `fedgt_test_round` 从 1 开始，只检测一次。当前实现用于单服务器模拟，支持 5–127 个客户端，未实现 FedGT-Δ。
- 此配置采用项目现有的梯度反转攻击 `ascent` 和 CNN，是模型投毒适配实验；
  论文原实验采用数据投毒及不同模型/训练参数，不能将此配置的结果作为论文数值复现。
  本项目集中持有更新，仅模拟分组聚合，不提供密码学安全聚合或相应隐私保证。

验证实现：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m unittest discover -s tests -v
```

## 批量运行 template 的全部攻击（FedGT）

`conf/fedgt_templates/` 包含 `conf/template/` 的六个对应实验：ascent、lie、
min-max-std、min-sum-std、ss-max、ss-sum。保留原模板的 CIFAR-100/ResNet、
250 轮、每轮 5 个 epoch、学习率、划分及 5 个攻击者；FedGT 适配为
15 客户端、1 个诚实服务器、100 个干净验证样本，第 5 轮检测一次。
因此攻击比例从原模板的 5/20 变成 5/15，结果不能直接视为同系统规模的比较。
默认不额外固定随机种子，可用 `--seeds` 指定重复实验。

```bash
# 串行运行全部六项；统一放到一个新目录。覆盖模板中的 cuda:0/cuda:1，使用同一张卡。
uv run python fedgt_batch.py --device cuda:0 --output output/fedgt_suite

# 三个随机种子，共 18 项实验
uv run python fedgt_batch.py --device cuda:0 --seeds 42 43 44 --output output/fedgt_repeats

# 只生成最终配置快照和计划，不训练
uv run python fedgt_batch.py --device cuda:0 --output output/fedgt_plan --dry-run
# 随后执行上述计划；需要保持参数一致
uv run python fedgt_batch.py --device cuda:0 --output output/fedgt_plan --resume

# 中断/失败后续跑：跳过成功项，未完成项从第 1 轮重新开始
uv run python fedgt_batch.py --device cuda:0 --output output/fedgt_suite --resume

# 无需训练即可重新汇总已有结果
uv run python fedgt_batch.py --output output/fedgt_suite --collect-only
```

可覆盖 `--datapath`、`--n-round`、`--n-epoch`、`--num-workers`、`--test-round`；
轮数小于 5 时需同时指定有效的 `--test-round`。CPU 可用 `--device cpu`，但全量训练较慢。
`--threads` 默认 4。未指定 `--output` 时自动创建新的批次目录；已有目录必须显式
`--resume`，且已保存实验的配置不能变动。脚本退出码非零表示有失败或被中断的实验。
控制台显示当前实验及日志路径，可通过 `tail -f` 查看训练进度。

统一数据：

- `summary.csv` / `summary.parquet`：每项实验的状态、耗时、实际/预期轮数、最终/最佳
  准确率、最终损失、估计攻击者数量、剔除 ID、实际检出攻击者数与误报数。
  真实攻击者 ID 只用于事后统计，不参与 FedGT 检测。
- `rounds.csv` / `rounds.parquet`：所有实验的逐轮 loss/acc，带 run_id、攻击、模型、
  数据集、种子、客户端数；`rnd` 从 0 开始，`round` 从 1 开始，准确率范围为 0–1。
  部分失败实验的已完成轮次也保留，解读时结合 summary 中的状态。
- `runs/<实验名>/`：最终 `config.toml` 快照、`status.json`、`console.log`、
  `experiment.log`、逐轮 Parquet 及 `detection.json`（测试结果、组效用、LLR 和剔除 ID）。
  重试时旧的部分结果移入 `attempt_*` 子目录，不混入本次曲线。

汇总在每项实验结束时更新。批次退出后可执行 `--collect-only` 重建汇总。
续跑以整个实验为单位，不保存模型 checkpoint，不支持从中途轮次继续训练。

### 生成 FedSSR 论文 Table 3、5、6 的 FedGT 列

```bash
./fedgt_paper.sh --output output/fedgt_paper --dry-run
./fedgt_paper.sh --output output/fedgt_paper --resume
```

- Table 3 包含 ResNet-18 / CIFAR-100、ShuffleNetV2 ×0.5 / CIFAR-10 各自的 IID 和 Dirichlet（α=1）划分，覆盖六种攻击。共有 24 行，每项使用 20 个客户端，其中 4 个恶意客户端。
- Table 5 在 20 个客户端上扫描 10%、20%、30%、40% 的恶意比例。Table 6 在 20% 恶意比例下扫描 5、10、20、50、100 个客户端。两表采用 Table 4 的 ShuffleNetV2 ×0.5 / CIFAR-10 和 IID 划分。论文未明确给出两张表的攻击，脚本默认使用 Min-max，可用 `--sweep-attack` 指定模板中的攻击名。
- 论文模式默认训练 250 轮，每个表格单元格使用种子 42、43、44，可通过 `--seeds` 覆盖。使用最终轮的测试集准确率计算跨种子均值和样本标准差。各表格的 CSV 同时输出 Top-5 和 Top-1，分别在 `FedGT Top-5` 和 `FedGT Top-1` 列生成可粘贴的表格单元格。只有全部计划种子拥有有效完整结果时才填写单元格。
- 三张表的输出文件为 `table3_fedgt.csv`、`table5_fedgt.csv` 和 `table6_fedgt.csv`，运行清单为 `paper_plan.json`。逐轮表中的 `acc` 和 `top5_acc` 保留 0–1 量纲，论文表中的均值为百分比，标准差以百分点计。

Table 3、5、6 要求的 N 超出作者正式版的实验规模。这里为每个 N 构造一张覆盖全部客户端的矩阵：N=5、10 缩短 BCH(15,7)，N=20 缩短作者的 (30,18) 循环码，N=50、100 分别缩短 BCH(63,51)、BCH(127,113)。矩阵保留实客户端对应的列及非空行。矩阵列到客户端的映射按种子置换。作者脚本会重新抽取攻击者直到存在干净池，本套件保留按指定恶意比例得到的分配，以便衡量池都受污染的情况。每次运行的 `detection.json` 记录分组大小、实际干净池数量和检测结果，CSV 的 `fedgt_variant` 标明矩阵设计。论文中应将这些规模标注为 **FedGT-n̂m（扩展矩阵）**。

FedMozi 的六种攻击作用于浮点模型状态（含 BatchNorm 缓冲区）。FedGT 在评估池模型和广播全局模型前把负的运行方差截为零，避免非法方差产生 NaN。此处理针对当前攻击接口。

论文表头标为 Top-5，但正文引用的随机猜测水平和原表数值更接近 Top-1 的口径。合并列并重新标注最佳和次佳前，应核对原表的评价代码、两张扫描表的攻击设置、最终轮选择及其括号统计量。
