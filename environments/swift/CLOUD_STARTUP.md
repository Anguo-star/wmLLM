# 本机和云端训练入口

`scripts/train/run_sft.sh` 是 wmLLM 的训练入口。云任务通过平台的 `algorithm/ag_algo/startup.sh`
调用它，本机可直接运行。入口定位已安装环境、设置 CUDA 库和分布式拓扑，再执行选中的 trainer。

`--TRAINER=sft`（兼容 `--TRAINER=trainer_sft`）选择 [FineART 训练任务](../../wmllm/trainer/sft.py)，也是默认值。新增任务时，将 Python
入口放到 `trainer/<名称>.py`，再传 `--TRAINER=<名称>`。训练参数原样交给任务入口。

## 先检查环境

```bash
bash scripts/train/run_sft.sh --startup-help
bash scripts/train/run_sft.sh --startup-check
```

`--startup-check` 验证源码导入路径、运行库和单卡反向传播。FP8 环境还会把 GDN 前向和梯度与
PyTorch 参考实现比较。检查不读取模型和数据，不进入训练，输出由平台采集到任务日志。

## 云端启动

FAST 数据处理和训练都使用平台的 `algorithm/ag_algo/startup.sh`。训练任务通过
`run_shell_script` 选择 `scripts/train/run_sft.sh`。在平台填好 `work_dir` 和入口后，27B 全参 FP8 的
训练参数可以直接从这份配方读取。默认向 SwanLab 上传指标，首次登录时另给凭证。

```text
--TRAIN_CONFIG=configs/training/sft/fast_action/variants/qwen3_8_27b_fp8_fineart.yaml
```

该配方默认 TP=1、PP=8，训练和验证数据源均在 YAML 的 `datasets` 块中统一声明（`name` 标识数据源，`type` 指定注册的读取器，`path` 指定路径）。
模型和输出路径已在 YAML 中设置，不用重复传 `MODEL_DIR` 和 `SAVE_DIR`。27B 配方的
输出目录由 YAML 的 `output_dir` 指定，版本号前缀不改变历史输出路径。需要写到其他目录时，
保留 `TRAIN_CONFIG` 并传 `SAVE_DIR` 覆盖。

```text
--TRAIN_CONFIG=configs/training/sft/fast_action/variants/qwen3_8_27b_fp8_fineart.yaml
--LEARNING_RATE=0.00002
--SAVE_DIR=/opt/huawei/dataset/ag_data/wm_runtime/outputs/fineart-27b-fp8-lr2e5
```

小模型连通性测试可以直接沿用默认配方并限制样本数和步数。

```bash
export work_dir=/opt/huawei/dataset/ag_data/code/wmLLM
export run_shell_script=scripts/train/run_sft.sh
export NPROC_PER_NODE=1

bash /opt/huawei/algorithm/ag_algo/startup.sh \
  --MODEL_DIR=/opt/huawei/dataset/ag_data/models/Qwen3-VL-2B-Instruct \
  --SAVE_DIR=/opt/huawei/dataset/ag_data/wm_runtime/outputs/fast-2b-smoke \
  --DATASET_SAMPLES.train=8 --DATASET_SAMPLES.val=2 \
  --MAX_STEPS=1 --GRADIENT_ACCUMULATION_STEPS=1 --EVAL_INTERVAL=1 --SAVE_INTERVAL=1
```

加 `--dry-run` 打印 Swift 命令。`MODEL_DIR` 可换成 `models/Qwen/Qwen3.8-27B` 的绝对路径，
Swift 根据权重识别模型类型和模板。代码层不硬编码任何数据盘挂载路径，所有数据集路径均由 YAML 的 `datasets` 定义（默认模板提供示例路径）；
单独更换某个数据源的挂载位置或样本上限时，可用 `--DATASET_PATH.<name>=/new/path`、`--DATASET_SAMPLES.<name|train|val>=N` 在命令行覆盖。
同类文件可以共用读取器。例如已处理的 FineART 使用 `name: fineart` 和 `type: chat_files`，HY-UMI 可另用 `name: hy_umi` 和相同的 `type`。省略 `type` 时沿用 `name` 查找读取器，兼容旧配方。

Swift 按名称区分来源。FineART 同时用于训练和验证时，标识分别为 `fineart_train` 和 `fineart_val`。只替换训练路径用 `--DATASET_PATH.train.fineart=/new/train`，只限制验证条数用 `--DATASET_SAMPLES.validation.fineart=1920`。命令行按 `name` 选择数据源。

### V9 云侧训练

Qwen3.8-27B 沿用 V9 的云侧入口，自动使用平台分配的节点和卡。复用旧任务时，清除旧的模型、输出目录、全局批量和累积步数覆盖项，让 YAML 生效。

```text
--TRAIN_CONFIG=configs/training/sft/fast_action/v9_qwen3_8_27b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml
```

BF16 全参 FSDP2，每卡 1 条，训练 3,000 步。配方的 `max_global_batch_size: 192` 取不超过 192 的最大整批。每次微批量等于数据并行进程数乘以单卡批量，累积步数等于 192 除以微批量向下取整。微批量超过上限时启动会报错。实际批量见启动日志和 `wm_launch.json`，批量变小时同样步数会看到更少样本。显式传入 `--GLOBAL_BATCH_SIZE` 或 `--GRADIENT_ACCUMULATION_STEPS` 可替换该上限策略。使用 `global_batch_size` 的其他配方仍要求严格整除。

FineART、HY-UMI、Honey 按样本数 60% / 20% / 20% 混合，动作 Num Loss 权重 0.3。首次更新前会启动 SGLang 做 VQA 评测，每节点卡数需能被评测 TP 4 整除，并挂载 `${DATA_DIR}/vqa_benchmarks`。

### 混合训练数据

27B 全参 FP8 混合训练可直接选用 FineART + Honey VQA 配方。

```text
--TRAIN_CONFIG=configs/training/sft/fast_action/variants/qwen3_8_27b_fp8_fineart_honey_vqa.yaml
```

所有数据源在 `datasets.train` / `datasets.val` 中使用统一的 `{name, type, path, samples, weight, options}` 结构。`weight` 会自动归一化并生成 Swift 原生 `interleave_prob`。

```yaml
datasets:
  train:
    - name: fineart_fast
      path: ${WM_AG_DATA}/../wm_share/data/processed/llm_wm/fineart_file_groups_7
      weight: 0.8
      options:
        position_unit: cm
        allow_null_progress: true
    - name: honey_vqa
      path: ${WM_AG_DATA}/../wm_share/data/HoneyDataV2/Honey-Data-V2
      weight: 0.2
  val:
    - name: fineart_fast
      path: ${WM_AG_DATA}/../wm_share/data/processed/llm_wm/fineart_file_groups_7
      samples: 960
      options:
        position_unit: cm
        allow_null_progress: true

stopping_strategy: first_exhausted
```

可以改 YAML，也可以单次传 `--INTERLEAVE_PROB=0.9,0.1` 或 `--DATASET_PATH.honey_vqa=/other/mount/Honey-Data-V2`。
验证集独立加载，`fineart_fast` 在 `val` 分片下默认读取最后一组（也可在 `options` 中指定 `val_group`）；`honey_vqa` 读取其 `train*.parquet` 分片。
顶层 `stopping_strategy: first_exhausted` 在任一来源用尽时结束当前 epoch 混合，避免小数据源被反复循环抽样；`all_exhausted` 则抽到最大数据源耗尽为止。
新增自定义数据集只需在 `wmllm/dataset/` 注册一个新的 `BaseDatasetSource` 子类，无需修改 `wmllm/trainer/sft.py` 或 `backends/swift/`。

### SwanLab 实验记录

27B 配方默认只启用 SwanLab。SwanLab 在线实验页根据上传的指标绘制曲线。

```yaml
ENV:
  LOG_BACKEND: [swanlab]
  SWANLAB_MODE: online
swanlab_project: wmLLM
swanlab_exp_name: fineart_27b_fp8
```

实时上传时，可以通过云平台的密钥环境变量设置 `SWANLAB_API_KEY`，也可以给
`scripts/train/run_sft.sh` 传 `--SWANLAB_API_KEY=YOUR_API_KEY`。入口会将它转为环境变量，
Swift 的启动命令和训练快照里不会带上密钥。云平台自身可能保留原始提交参数。
Megatron-SWIFT 离线记录可传 `--SWANLAB_MODE=offline`，或在 YAML 的 `ENV` 中设置
`SWANLAB_MODE: offline`。使用命令行自定义项目名和实验名时可传以下参数。

```text
--SWANLAB_PROJECT=wmLLM
--SWANLAB_EXP_NAME=fineart_27b_fp8
```

入口使用 Swift 原生 SwanLab 回调。两个离线训练环境都包含 SDK，实时上传需要训练节点能访问 SwanLab。
同时记录 TensorBoard 和 SwanLab 时，传 `--LOG_BACKEND=tensorboard,swanlab`。

### YAML 配方与参数优先级

配方按任务放在 `configs/training/sft/`。[FAST 动作预测](../../configs/training/sft/fast_action/) 的主线配方以版本号开头，其他对照配方在 `variants/`。省略 `TRAIN_CONFIG` 时，入口按后端选用
[Swift SFT](../../configs/training/sft/defaults/swift_sft.yaml) 或
[Megatron-SWIFT](../../configs/training/sft/defaults/megatron_sft.yaml) 的默认配方。
YAML 顶层用 Swift 原生字段（如 `model`、`output_dir`、`stopping_strategy`），`datasets` 统一配置 `train` / `val` 数据源列表（`name`、`type`、`path`、`samples`、`weight`、`options`），`ENV` 放运行期后端参数（如 `TRAIN_BACKEND`、`TRAIN_PRECISION`）。
路径可以使用 `${WM_AG_DATA}`、`${WM_RUNTIME}` 等环境变量，以适配不同挂载位置。

同一项设置按 **命令行 > 启动环境变量 > YAML > Swift 默认值** 生效。入口接受
`--LEARNING_RATE=0.00002` 这样的任务参数，也接受 `--fsdp=fsdp2` 这样的 Swift 原生参数。
两套后端各自使用对应的配方，因为优化器和模型并行字段有差别。
用 `MAX_STEPS` 指定步数或用 `NUM_TRAIN_EPOCHS` 指定轮数。Megatron 的命令行步数覆盖配方的默认轮数。

| 任务设置 | Swift SFT 默认 | Megatron-SWIFT 默认 |
| --- | --- | --- |
| `SAVE_INTERVAL`（每隔多少次参数更新保存） | 100 | 100 |
| `EVAL_INTERVAL`（每隔多少次参数更新验证） | 100 | 100 |
| `SAVE_TOTAL_LIMIT` | 2 | 2 |
| `LEARNING_RATE` | `1e-4` | `1e-4` |
| `OPTIMIZER` | `adamw_torch_fused` | `adam` |
| `LR_SCHEDULER_TYPE` / `WARMUP_RATIO` | `cosine` / `0.03` | `cosine` / `0.03` |
| `WEIGHT_DECAY` | `0.1` | `0.1` |
| `MAX_LENGTH` / `NUM_TRAIN_EPOCHS` | 4096 / 1 | 4096 / 1 |
| `TRAIN_PRECISION` | `bf16` | `bf16` |
| `NUM_LOSS_WEIGHT` | 0 | 0 |

可传 `--SAVE_INTERVAL=500 --EVAL_INTERVAL=100`，每完成 500 次参数更新保存一次，每完成 100 次验证一次。
可用 `bash scripts/train/run_sft.sh --TRAINER=trainer_sft --help` 查看任务变量，Swift 原生参数继续透传。

### 模型并行放置

`MODEL_PARALLEL_ORDER` 只用于 Megatron-SWIFT。两份 Qwen3.8-27B 配方在 `ENV` 中默认设为
`tp_cp_ep_pp_dp`，并使用 `TP=1、PP=8`。每个 8 卡节点运行一份完整模型，每张卡负责一个流水线阶段。
需要复现 Megatron 原先的排序时，可传 `--MODEL_PARALLEL_ORDER=tp_cp_ep_dp_pp`。
命令行值可覆盖 YAML，不传此项的其他配方仍沿用 Megatron 自身的默认顺序。

`--dry-run` 会显示生效顺序。正式启动时，节点 00 的日志会打印每份模型的节点编号和 rank，
可在加载模型权重前核对。该设置不改变 TP、PP 或 DP 的数量。

### 精度与环境

`TRAIN_PRECISION=fp8` 选择 Megatron-SWIFT 的 FP8 混合精度，默认 `FP8_FORMAT=hybrid`、
`FP8_RECIPE=delayed`。入口会选择共享盘的 `wm_runtime/envs/swift-fp8-py312`。指定
`--TRAIN_BACKEND=megatron --TRAIN_PRECISION=bf16` 也会使用同一套环境。可用 `WM_VENV`
指定其他兼容环境。设置 `WM_SWIFT_PROFILE=fp8` 并传 `--startup-check` 可先运行单卡 FP8
前向和反向检查。默认注意力后端为 FlashAttention，离线包包含匹配 PyTorch 2.8 和 CUDA 12
的官方 wheel。环境重建命令见 [离线安装](README.md#首次安装--显式重建)。
普通 Swift SFT 可用 `NUM_LOSS_WEIGHT=0.3` 加载 [FineART 数字损失插件](../../wmllm/loss/num_loss_sft.py)，
对未打包序列中的动作数字和符号增加监督。

Megatron 的两份 [nanoAstra 数字损失](https://arxiv.org/html/2611.29338v1#S2.SS2) 对照配方为：

- [FineART + num_loss](../../configs/training/sft/fast_action/variants/qwen3_8_27b_fp8_fineart_num_loss.yaml)
- [FineART + Honey VQA + num_loss](../../configs/training/sft/fast_action/variants/qwen3_8_27b_fp8_fineart_honey_vqa_num_loss.yaml)

用 `TRAIN_CONFIG` 选其中一份。默认 `NUM_LOSS_WEIGHT=0.3`，主交叉熵和数字损失按原始样本等权平均。
数字项只看动作里的数字和显式符号，普通 VQA 数字不计算这一项。Megatron 日志单列未乘权重的
`num_loss`，与 `mtp_1_loss` 无关。两份配方使用独立输出目录；已有任务和原配方不受影响。
当前实现使用 CP=1，并用 `calculate_per_token_loss: true` 将原始样本数交给 Megatron 作全局归一。

当前离线环境中，Qwen3.5 系列（含本地 Qwen3.8-27B）的 GDN 在 Megatron FP8 下默认关闭
Dynamo 编译，以避开 GDN RMSNorm 进入 Transformer Engine 版本判断时的跟踪错误。
FP8、并行度和激活重计算继续由原配置控制。升级相关依赖后可传 `--TORCHDYNAMO_DISABLE=0`
验证编译路径。

H800 上，当前 Triton 3.4.0 的 GDN 反向算子由 Flash Linear Attention 自动切换到 TileLang。
在新共享盘上须先离线安装补丁。共享盘已安装时，不需要重装或追加训练参数。

```bash
bash scripts/env/setup_swift_env.sh --offline --fp8-gdn
WM_SWIFT_PROFILE=fp8 bash scripts/train/run_sft.sh --startup-check
```

补丁位于 `wm_runtime/overlays/swift-fp8-gdn-*.tar.gz`。默认入口自动解包到节点本地缓存，
不更改原来的 PyTorch 和 Triton。TileLang 首次编译需要节点镜像里的 CUDA `nvcc`。
使用自定义 `WM_VENV` 时，可通过 `WM_SWIFT_OVERLAY` 指定已解包的依赖目录。

在 Megatron FP8 配方上切到 LoRA 时，省略 `LORA_RANK` 会使用 16 作为默认 rank。
当前 Transformer Engine 的 FP8 线性层要求输入末维能被 16 整除。恢复已有 LoRA 时保留与检查点一致的显式 rank。

### 参数追溯

每次运行的输出目录里，`args.json` 由 Swift 保存，记录解析后的训练参数和框架默认值。
`wm_launch.json` 记录配方路径及 SHA-256、后端、模型和输出路径、数据源和加载器设置、节点拓扑。
日志统一从 `SAVE_DIR/logs/` 查看。

- `console/node-NN-时间-后缀.log` 保存每个节点的 Swift 初始化、训练 stdout 和 stderr，并同步输出到云平台控制台。
- `tensorboard/` 保存 TensorBoard 事件文件，`swanlab/` 保存 SwanLab 运行日志，各次训练使用独立子目录。

控制台日志在 Swift 创建版本目录和写入第一条训练指标之前就开始保存。Swift 的参数快照和检查点仍保存在运行目录。
SwanLab API key 一律通过密钥环境变量注入。

Qwen4-35B-A3B 的 `qwen4_moe` 配置使用同级 `ms-swift-qwen4`。BF16 任务同时加载
`wm_runtime/overlays/swift-qwen4`，其中包含 Transformers `5.26.0` 和 Qwen4 tokenizer
所需的 XGrammar。FP8 的同一套依赖已纳入独立环境的 lock 文件。
可用 `SWIFT_DIR` 和 `WM_SWIFT_OVERLAY` 指定其他兼容版本。

平台参数 `run_shell_script` 只用于识别平台传进来的入口。`run_sft.sh` 据此重新设置通信参数和 Python 动态库路径，
并用 `--TRAINER` 选择任务。需要直接指定 Shell 任务时，可以设置 `WM_RUN_SHELL_SCRIPT`，支持绝对路径或相对 `work_dir` 的路径。
检查平台到训练环境的链路时，可将平台入口后的参数改为 `--startup-check`。

## 本机启动

```bash
bash scripts/train/run_sft.sh --TRAIN_CONFIG=configs/training/sft/defaults/swift_sft.yaml
```

`NPROC_PER_NODE` 优先使用显式设置，其次是 CCE 的 `MA_NUM_GPUS`，本地默认 1。脚本保留 `CUDA_VISIBLE_DEVICES`。
本机默认以当前目录解析相对路径，也可以用 `work_dir` 指定工作目录。启动器保留任务退出码。

## 通信与多机

- 默认 `WM_NETWORK_PROFILE=auto`：发现 `bond0` 时使用 cloud 配置；否则使用 default 配置。
- 自动网卡选择依次为 `bond0`、`eth0`，其他环境交给通信库自动选择。
  可用 `WM_SOCKET_IFNAME` 指定一个实际存在的网卡。
- 显式设置的 `NCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME` 始终优先。
  自动填入 NCCL 时使用 `=bond0` / `=eth0` 精确匹配，GLOO 使用普通网卡名。
  平台入口会注入通信参数。经平台启动 WM 时，用 `WM_SOCKET_IFNAME` / `WM_NETWORK_PROFILE`
  选网络，其他细分通信配置可放在任务脚本中。
- cloud 配置沿用原平台的 RDMA 默认值：`NCCL_IB_GID_INDEX=3`、`NCCL_IB_TC=128`、
  `NCCL_IB_HCA=^=mlx5_bond_0`、`NCCL_IB_DISABLE=0`、`NCCL_IBEXT_DISABLE=1`。
  每项都可以被任务环境变量覆盖。设置 `WM_NETWORK_PROFILE=default` 可关闭这组默认值的注入。
- 默认 `NCCL_DEBUG=WARN`；P2P / GDR 由 NCCL 根据拓扑选择，不再硬写 `NVL` 或 `AUTO`，
  用户显式传入的设置仍会保留。参见 [NCCL 2.27 环境变量说明](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2277/user-guide/docs/env.html)。

每个节点启动一次入口。Swift 使用 `torchrun` 建立进程组，默认从 CCE 环境读取拓扑。
显式设置下面的变量会优先于平台值。

| 变量 | 设置 |
| --- | --- |
| `NNODES` | `MA_NUM_HOSTS`，本地默认 1 |
| `NODE_RANK` | `VC_TASK_INDEX`，从 0 开始 |
| `MASTER_ADDR` | 使用 `VC_WORKER_HOSTS` 的第一项，单机默认 `127.0.0.1` |
| `MASTER_PORT` | `VC_MASTER_PORT`，默认 29500 |
| `NPROC_PER_NODE` | `MA_NUM_GPUS`，本地默认 1 |
| `SAVE_DIR` | FineART 任务各节点使用同一个共享盘绝对路径 |

多机时需要有效的 rank 和主节点地址。通过 `VC_WORKER_HOSTS` 提供主节点时，主机列表长度须与节点数一致。

## 环境隔离与维护

新版移除了原入口注入的系统 Python 3.10 cuDNN 路径，启动时还会过滤继承自其他 Python 环境的
`site-packages` / `dist-packages` 动态库目录。当前虚拟环境中的 PyTorch 和 NVIDIA wheel 库目录优先；
宿主驱动、CUDA compatibility 目录以及其他非 Python 自定义库目录保留。

可通过 `WM_AG_DATA`、`WM_ROOT`、`WM_RUNTIME`、`WM_VENV`、`SWIFT_DIR` 覆盖路径。
挂载路径变化导致 venv 的 Python 链接失效时，`run_sft.sh` 使用持久化的解释器和依赖，在节点临时重建链接。

修改入口后可运行：

```bash
python -m pytest -q tests/test_sft_startup.py
bash scripts/train/run_sft.sh --startup-check
```

云训练节点的 `bond0` / RDMA 跨机通信在对应节点上验证。
