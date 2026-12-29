# `wmllm/trainer/` · 可切换训练入口与外部框架后端

一句话定位：**`wmLLM` 的统一训练调度层**——把 SFT 和 RL 收拢在统一的 YAML 配方与协议之下，底层可按场景一键切换 **`ms-swift / Megatron-SWIFT`**（SFT + 零 Ray 依赖的轻量单轮 GRPO RL）或 **`AReaL-v2`**（大规模异步多轮仿真/真机闭环 RL），并把闭环中的纠错轨迹回流反哺训练。

---

## 1. 一张图看懂双后端训练与纠错数据飞轮

```text
  YAML 训练配方 (configs/training/{sft,rl}/*.yaml)
         │
         ├──► scripts/train/run_sft.sh ──► trainer/sft.py ──► backends/swift/ (PyTorch BF16 & Megatron FP8 + num_loss)
         │
         └──► scripts/train/run_rl.sh  ──► trainer/rl.py
                   │
                   ├── [backend: swift] 轻量单轮仿真 GRPO (零 Ray 依赖，单机/多卡 torchrun 快速迭代)
                   │     └─► orm_plugin.py 直调 wmllm.reward + bimanual_code 物理引擎 (纯物理任务达成奖励 | <sim> 因果轨迹内化双奖励 | 格式奖励)
                   │
                   └── [backend: areal] 异步在线 RL (SGLang 异步推理 + FSDP/Megatron + Ray)
                         └─► workflow_vlm.py ──► AsyncEpisodeDriver + EnvGuard + RoboTwin / BimanualCode / OfflineFineART
                                                       │
                                                       ▼  TrajectorySink 落盘闭环轨迹
                                         tools/data/curate_rollout_trajectories.py
                                         (筛选多轮反馈闭环与人工示教轨迹，导出 sft_chat.jsonl 直通 SFT chat_files)
```

---

## 2. 模块清单（每个文件只干一件事）

| 文件 / 目录 | 一句话职责 |
| --- | --- |
| `sft.py` | **SFT 总入口**：解析数据集配比、超参覆盖与 `num_loss` 插件，分发给 `ms-swift` 或 `Megatron-SWIFT`。 |
| `eval_benchmarks.py` | 解析评测计划，协调训练期间的评测和 Swift 退出后的独立评测。 |
| `rl.py` | **RL 总入口**：解析 RL 配方、脱敏记录启动审计 `wm_launch.json`，按 `rl_backend` 分发到对应训练引擎。 |
| `backends/base.py` | **RL 后端统一底座**：定义 `RLJobSpec / LaunchPlan / RLBackend` 注册表与日志脱敏工具。 |
| `backends/swift/rl.py` & `orm_plugin.py` | **`ms-swift` GRPO 适配**：自动将 `TaskSpec` 清单编译为字节级一致的图文数据，并把 `wmllm.reward` 注册为 Swift ORM 插件。 |
| `backends/areal/` | **`AReaL-v2` 异步闭环 RL 适配**：把 `AsyncEpisodeDriver` 与 `EnvGuard` 包装成 `RolloutWorkflow`，同时支撑轨道 A 离线与轨道 B `RoboTwin` 多轮闭环。 |
| `backends/verl/` | **扩展预留槽位**：预留 `verl / RLinf` 替换对比接口。 |

---

## 3. 典型场景怎么跑

### 场景 A：跑 SFT 训练（`ms-swift` / `Megatron-SWIFT`）

```bash
bash scripts/train/run_sft.sh \
  --TRAIN_CONFIG=configs/training/sft/defaults/swift_sft.yaml \
  --MODEL_DIR=/path/to/Qwen3.5-9B --LEARNING_RATE=2e-5
```

### 场景 B：切换不同后端跑物理仿真 RL 训练（同一入口 `run_rl.sh`）

```bash
# 1) 路线一：自由自然 <think> + 弹性 1..24 步长动作链直接 RL（无头同构双臂物理引擎纯任务结果奖励 wmllm_bimanual_exec）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml \
  --MODEL_DIR=/path/to/Qwen3.5-9B \
  --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl

# 2) 路线三：零渲染“执行轨迹内化”因果 RLVR（支持 ms-swift GRPO 或 AReaL 双后端，同步校验 <sim> 探针与 ee_delta 物理达成）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo_smoke.yaml \
  --MODEL_DIR=/path/to/Qwen3.5-9B \
  --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl

# 3) 多轮 3D 视觉物理仿真闭环 RL（用 AReaL-v2 + SGLang 后端，在隔离 RoboTwin 2.0 环境中多轮交互，0/1 任务完成奖励）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/robotwin_smoke.yaml \
  --MODEL_DIR=/path/to/Qwen3.5-9B

# 注：以上任一命令加 --dry-run 均可免 GPU 检查完整展开后的底层命令与配置
```

### 场景 C：从闭环交互轨迹中筛选多轮反馈适应数据回流 SFT

```bash
python3 tools/data/curate_rollout_trajectories.py \
  --inputs /path/to/save_dir/trajectories/rollouts.jsonl \
  --out-dir /tmp/curated_rollouts
```
产出 `sft_chat.jsonl`（可直接作为 `name: chat_files` 配进 SFT YAML 混训）、`episodes.jsonl` 与分类统计 `summary.json`。

### 训练并行配置

`parallel` 只写训练要用的并行参数，省略的维度保留后端默认值。`fsdp` 与它同级，沿用 Swift 原生的分片、重算和加载选项。训后评测的推理并行度由 `evaluation` 单独设置。

| 配方 | 并行设置 | 执行方式 |
| --- | --- | --- |
| [V11 · Swift](../../configs/training/sft/fast_action/v11_qwen4_35b_a3b_fsdp2_ep_bf16_action_history_honey_vqa_num_loss.yaml) | `parallel: {ep: 16, sp_size: 1, tp: 1, pp: 1, vpp: 1, cp: 1, etp: 1}` | FSDP2 分片，组内按专家分工，组间同步相同专家的梯度。每卡独立读取样本。 |
| [V8 · Megatron](../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_megatron_bf16_action_events_honey_vqa_num_loss.yaml) | `parallel: {tp: 2, pp: 1, vpp: 1, cp: 1, ep: 8, etp: 1, tp_sp: true, order: tp_cp_ep_pp_dp}` | TP 组内启用序列并行。每个专家由单卡计算。 |

- `ep` 控制一个专家组的卡数。当前 Swift 插件支持 Qwen4 MoE 全参 BF16 FSDP2，启用 EP 后 `sp_size` 必须为 1。总卡数和每层路由专家数都须能被 EP 整除。
- `sp_size` 是 Swift 每条序列使用的卡数。Megatron 的 `tp_sp` 是 TP 组内序列并行的布尔开关。Megatron 另支持张量并行 `tp`、流水线并行 `pp`、每个流水线阶段的虚拟分段数 `vpp`、上下文并行 `cp`、专家内部张量并行 `etp` 和进程排列顺序 `order`。
- 当前 Swift 配方中的 `tp`、`pp`、`vpp`、`cp`、`etp` 只能设为 1。Megatron 启用虚拟流水线要求 `pp > 1`。DP 由启动器或后端自动计算。
- 单机八卡给 V11 加 `--parallel.ep=8`，关闭 EP 用 `--parallel.ep=1`。旧参数 `--EXPERT_MODEL_PARALLEL_SIZE` 仍有效。同一命令重复指定同一维度会报错，别名和相同值也算重复。单份 YAML 中的 `parallel`、原生顶层字段和 `ENV` 也只能选一处声明该维度。
- 不同来源按命令行、外部环境变量、配方的优先级生效。加 `--dry-run` 可检查原生命令，启动后的 `wm_launch.json` 在 `parallel` 中记录实际采用的设置。

### V8 · Qwen4-35B-A3B

将下表中的配方路径传给 `TRAIN_CONFIG`。两套配方共用 V8 数据、BF16、全局 batch 192 和生成式评测。冻结稀疏注意力索引器与 CPU 上的 PLE 查找表，更新其余主干参数。

| 配方 | 六节点，每节点八卡 | 关键设置 |
| --- | --- | --- |
| [FSDP2](../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | DP48，每次更新累积 4 个微批 | 逐微批分片梯度。Torch 2.8 的分组矩阵反向在空专家上可能卡住或产生错误梯度，插件为每个专家补一个零输入并裁掉补位输出。 |
| [Megatron](../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_megatron_bf16_action_events_honey_vqa_num_loss.yaml) | TP2、PP1、EP8、ETP1、DP24，累积 8 个微批 | 专家通信在节点内完成。每个微批固定 1 条样本，按微批平均可避免路由辅助损失额外乘以 token 数。 |

单机 8 × H800 80 GiB 验证了 6 次更新、验证 loss、保存、SGLang 评测和训练状态恢复。每步 32 条，逐条核对 192 条输入。第 3～6 步 FSDP2 平均 14.35 秒，Megatron 平均 23.86 秒。本地因显存限制，FSDP2 在更新间临时移出约 10 GiB 的 Adam 状态，Megatron 卸载 70% 优化器到 CPU。六节点配方不含这两项测试调整，跨节点吞吐待实测。

含优化器和 HF 导出的单份断点约 567 GiB（FSDP2）或 577 GiB（Megatron）。默认保留三份，另为写入中的新断点预留空间。

### SFT 断点续训

`resume` 适用于 Swift DDP、FSDP2 和 Megatron，可用云侧环境变量 `RESUME` 或命令行 `--resume` 覆盖。默认 `false` 从头训练，同一个 `SAVE_DIR` 下自动新建版本。`True` 和 `auto` 均按版本号、步数从新到旧寻找同一后端和基座的完整训练断点，首次运行从第 0 步开始。也可直接指定 `checkpoint-N` 目录。恢复使用框架原生的模型、优化器和训练进度。实际使用的路径记在新作业的 `wm_launch.json` 中。

Swift 流式训练将已消费批次的混采状态保存在 `trainer_state.json` 的 `StreamCursor` 中。V7 的单文件 JSONL 按字节定位，Honey 按全局打乱后的索引定位。日志出现 `[wm-data] Restored stream` 表示已命中。旧断点或配置不匹配时沿用 Swift 的批次回放。保存频率仍由 `save_interval` 控制。

启用在线 SwanLab 后，续训自动沿用所选断点所属版本的实验 ID。每次启动仍有独立的本地日志。版本目录的 `swanlab_run_id` 保存实际 ID，旧版本从对应日志查找。找不到 ID 时会提示并新建实验。只想恢复训练并另开实验可设 `SWANLAB_RESUME=never`，指定已有实验可设 `SWANLAB_RUN_ID`。

### SFT 周期评测与训后评测

训练配置的 `evaluation.tasks` 与[独立评测的 `tasks`](../../configs/eval/README.md#用-tasks-选择评测集) 使用相同写法。用 `task` 选择评测集，`subtask` 选择其中的一个任务，`collection` 选择一组评测。默认协议、题量和局数见[评测配置表](../../configs/eval/README.md#用-tasks-选择评测集)。

SPAR 训练与独立评测使用同一套[权重与评测协议](../../configs/eval/README.md#spar-权重与评测协议)。机器人任务用 `protocol` 指定环境和任务集，用 `model_protocol` 指定训练时的输入输出接口。启动时会检查两者是否与训练数据匹配。

基准评测与验证集 loss 分开配置。下表列出已配置评测任务时的默认值。云端变量和命令行参数按 YAML 路径用下划线拼接。命令行高于环境变量，环境变量高于 YAML，省略或空的云端变量沿用 YAML，YAML 没写时使用默认值。

| YAML 路径 | 云端变量或命令行参数名 | 默认值 | 作用 |
|---|---|---|---|
| `evaluation.enabled` | `evaluation_enabled` | `true` | 设为 `false` 强制关闭全部基准评测 |
| `evaluation.before_train` | `evaluation_before_train` | `false` | 第一次更新前评测当前权重 |
| `evaluation.interval` | `evaluation_interval` | `0` | 每 N 步评测，包含恰好命中的最终步。0 关闭周期评测 |
| `evaluation.after_train` | `evaluation_after_train` | `true` | Swift 成功退出后用最终权重评测 |

每个任务分别取 `before_train`、`interval` 和 `after_train` 的目标步并集，同一步只执行一次。命中最终步的任务统一在 Swift 成功退出、释放显存后执行。即使 `after_train: false`，周期命中的最终步仍会评测。

SPAR V4～V6 默认三项全关。单独传入 `--evaluation_before_train=true`、`--evaluation_interval=400` 或 `--evaluation_after_train=true` 即可启用对应评测。以 2,000 步训练为例，只设周期 400 会评测第 400、800、1,200、1,600、2,000 步。再开启训后评测，第 2,000 步仍只测一次。

下例训练 3,000 步时，ERQA 每 500 步测一次，CV-Bench 每 1,000 步测一次。第 3,000 步两项与 RoboTwin 一起在训后执行。如果关闭 `after_train`，最后一轮只测 ERQA 和 CV-Bench。

```yaml
evaluation:
  before_train: false
  interval: 500
  after_train: true
  tasks:
    - task: erqa
    - task: cv-bench
      interval: 1000
    - task: robotwin
      when: after_train
  after_train_options:
    serving: {backend: sglang, tp: 4, mem_fraction: 0.60}
```

- `interval` 可引用 `${save_interval}` 或 `${eval_interval}`。单项的正整数 `interval` 可覆盖全局周期。单项 `when: after_train` 限定为仅在训后执行，与单项 `interval` 互斥。整个收录组继承同一设置。
- `evaluation.after_train_options.config` 可引用独立评测 YAML 替换训后任务列表，此时不能同时指定 `when: after_train`。启动器绑定本次最终权重、版本目录和评测标识。旧配置的 `interval: after_train` 等价于关闭中间周期，旧版 `after_train` 对象仍能读取。
- 顶层 `eval_interval` 和 `datasets.validation` 控制 Swift 验证集 loss。仅设置 `evaluation_interval` 不会启动验证集 loss，也不会改变 `save_interval`。

例如 SPAR V2 默认只测训后。只加一个参数即可查看训前、训后两轮计划。移除 `--dry-run` 后启动训练。

```bash
bash scripts/train/run_sft.sh --dry-run \
  --TRAIN_CONFIG=configs/training/sft/spar/v2_qwen3_8_27b_fsdp2_bf16_spar_honey_vqa.yaml \
  --evaluation_before_train=true
```

**资源和失败处理**

- ERQA、CV-Bench、MMMU 只需题库和问答环境。仿真还要准备对应的独立 Python 环境、资产与渲染依赖。所有节点共享训练版本目录和评测数据。RoboTwin 的 `nanoastra` 使用本机 OpenAI 兼容服务，`official` 另需 XPolicyLab 服务。
- 同一步到期的任务只保存、导出和暂停一次。每节点启动一个本机推理服务和一个评测主管。默认 `reuse_service: true`，空闲时服务休眠。只做训后评测时，训练期间无需启动推理服务。
- 周期仿真建议将 `backend_args.sglang.mem_fraction_static` 或 `backend_args.vllm.gpu_memory_utilization` 设为 0.60 或更低。用 `distributed.workers_per_node` 限制每节点进程数，也可设置 `stagger_seconds`、`min_free_gpu_mb`、`node_timeout` 和 `poll_interval`。
- `round_timeout` 默认 7,200 秒。SPAR 和 Fast Action V11 的八项评测配方将每轮超时设为 43,200 秒，启服超时 `WM_SGLANG_START_TIMEOUT` 和节点超时 `distributed.node_timeout` 均为 1,800 秒。服务或评测进程失败时，训练器清理进程、恢复训练，只上报已完成的有效分数。通信或训练状态恢复失败会终止训练。`on_unavailable` 默认 `fail`，设为 `skip` 可跳过预检确认不可用的评测集。
- 内联训后任务继承 `purpose`、`download_dir`、`on_unavailable`、`enable_thinking`、`recording` 和 `distributed` 等共用设置。可以在 `after_train_options` 中覆盖，并用 `serving` 配置新的本地服务，`ENV` 设置额外环境变量。外部配置在启动训练前校验。训后评测需要加载最终权重，不能指向其他模型的现成服务。

**查看结果**

```text
<训练版本目录>/
├── checkpoint-N/                 完整 HF 权重或训练断点
│   └── hf/                       FSDP2 导出或训后 LoRA 合并权重
└── benchmarks/
    ├── step-N/
    │   ├── periodic -> ../recipes/<本轮目录>
    │   └── after_train -> ../recipes/<训后目录>
    └── recipes/<本轮目录>/
        ├── summary.md
        ├── summary.json
        └── logs/
```

开启 `recording.save_logs` 时，训前和周期评测的 SGLang 原生日志写入 `benchmarks/step-N/node-<节点号>/logs/sglang-00_*.log`。训后和独立评测在评测目录的 `logs/node-*-sglang-*.log` 中按节点、实例分别记录。每个节点只在启动期间将 0 号实例的原生输出同步到控制台，服务就绪后可继续查看日志文件。

基线和周期评测使用 `eval_bench_*` 指标，例如 `eval_bench_erqa_official_accuracy`、`eval_bench_cv_bench_2d`、`eval_bench_cv_bench_3d`、`eval_bench_cv_bench_weighted`。同名子集通过协议、清单或子任务等字段区分，仍有重名会在训练前报错。跳过和失败项不填零。

训练期模型副本由 `python -m wmllm.serving` 管理。Swift 成功退出后，父进程调用 `scripts/eval/run_eval.sh` 执行训后评测。失败时会返回评测退出码，控制台保留最终权重路径和带 `--EVAL_CONFIG` 的续跑命令。多节点续跑时，各节点使用各自生成的 YAML，共用同一评测标识。相同标识已有完整报告时自动跳过。

### 原有 SFT 同卡 VQA 评测

未使用扩展字段和训后调度时，原有的 `tasks: [mmmu, erqa, cv_bench]` 保持原来的执行路径和指标。旧式 `datasets.validation.benchmarks` 只适用于此模式。切换到对象列表时请统一使用 `- task: ...`，并将 `cv_bench` 写成 `cv-bench`。

在 Qwen3.5-9B FineART + Honey 配方末尾，将 `evaluation.enabled` 改为 `true` 即可启用。
也可以单次传入 `--evaluation_enabled=true`。旧命令仍可使用原参数，同一设置只能指定一次。
验证 loss 的样本来自 `datasets.validation`，间隔由 `eval_interval` 控制。Megatron 用 `eval_iters` 设置每轮验证的全局批次数，FSDP2 遍历配方指定的验证样本。Swift 严格流式训练中，指定 `samples` 的 `chat_files` 验证集只在内存保留文本和图片路径。Accelerate 先分配索引，各卡沿用原生 DataLoader 预取并编码自己的样本。训练预取和生成式评测独立运行。

旧式字符串任务同样使用三个时机设置，训后评分由原有回调在最后一步完成。每到评测步，训练器同步保存检查点。分片模式的 FSDP2 同时在 `checkpoint-N/hf/` 导出当前权重和处理器，可直接供推理服务使用；断点续训使用其上层 `checkpoint-N/`。训练组等待评分，
所有 rank 将训练状态移至 CPU。每个节点启动一个推理服务，rank 0 分发题目。默认 `evaluation.reuse_service: true`，各节点在评分结束后休眠并释放显存，再恢复训练。下轮等待所有副本加载本步 checkpoint 后才发题。`false` 使服务在每轮结束时退出。多节点需要共享 checkpoint 和题集目录，节点间推理端口须可互通。
`evaluation.backend` 默认 `sglang`，也支持 `vllm` 或命令行 `--eval_backend=vllm`。
`backend_args.<后端名>` 接受原生参数映射或 CLI token 列表，原生开关可写成 `true`。
配方用 `${max_length}` 引用 Swift 最终采用的训练长度；可直接改为整数单独设置推理长度。训练期间省略该项也继承训练长度；独立运行评测使用后端默认长度。
训练内评测默认按实际卡数计算 DP。每个模型副本在一个节点内运行。普通数据并行下，节点内副本数为每节点卡数除以 TP × PP（vLLM 启用 prefill context parallel 时再乘以其并行度），各节点副本共同处理一份题集。6 个八卡节点在 TP1、PP1 下共 48 个副本，TP2、PP1 下共 24 个。任一配方都可以显式覆盖后端原生 DP 参数。
`evaluation.concurrency` 省略或设为 `auto` 时，总请求并发为全局 DP 的两倍，至少 8 个；填整数即可固定。CV-Bench 分别报告 2D、3D 准确率。

Qwen4 MoE 根据模型目录里的 `config.json` 自动选择[独立离线包](../../environments/README.md#qwen4-moe-离线评测)。V8 默认推理 TP4，六个八卡节点共 12 个副本。训练并行度单独设置。单机八卡 SGLang 同图测试中，两个副本、并发 8、每请求 263 个输入 token 和 24 个输出 token，预热后 TP4 与 PP4 分别为 76.62 和 42.02 个输出 token/秒。

9B 配方的 vLLM 使用共享的 `$WM_RUNTIME/envs/vllm-py312`。两份 9B 配方显式选择 Triton GDN，适配节点的 CUDA 12.3 工具链。
需要重建该推理环境时运行 `bash scripts/env/setup_vqa_eval_env.sh vllm`。正常启动直接使用已准备好的解释器。

评分端默认使用 `$WM_RUNTIME/envs/vqa-eval-py312/bin/python`，可用 `WM_BENCHMARK_PYTHON` 覆盖。
需要重建时运行 `bash scripts/env/setup_vqa_eval_env.sh`，它从共享 wheel 仓库离线还原
[固定提交的 lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/abf4805859a7382588be1b3e22f7546d1bfd71c0)。
题集位于 `$DATA_DIR/vqa_benchmarks/{mmmu,erqa,cv_bench}/`，可通过 `evaluation.data_dir` 设置根目录，环境变量 `WM_VQA_DATA_DIR` 优先。
同目录的 `sources.json` 记录原始版本及各 Parquet 文件的 SHA-256，RL 可直接读取这些文件。
单独评测一个 checkpoint 的命令如下。

```bash
bash scripts/eval/run_eval.sh --SUITE=vqa-benchmarks --MODEL_DIR=/path/to/checkpoint --OUT_DIR=/path/to/results
```

训练期间的逐题结果和汇总写入当前 run 的 `benchmarks/step-N/`。准确率由训练器按同一步数记录，
达到生成上限时，评分器照常从已生成文本提取答案。若服务端明确因上下文超限拒绝请求，该题计零并保留在分母中；逐题记录包含错误原因，汇总文件的 `context_overflows` 给出各任务的超限题数。

SwanLab 指标为 `eval/vqa_mmmu`、`eval/vqa_erqa`、`eval/vqa_cv_bench_2d`、`eval/vqa_cv_bench_3d`。


### SwanLab 训练指标

FSDP2 和 Megatron 共用 FineART 主预测头的损失计算。每条有监督的回答先对自身 token 的交叉熵取平均，再按回答数平均。动作数字和符号使用同一批回答作为分母，纯 VQA 回答的数值项为零。

| 阶段 | 两后端的曲线 |
| --- | --- |
| 训练 | `train/loss`、`train/grad_norm`、`train/learning_rate`、`train/global_step`、`train/memory(GiB)`、`train/train_speed(s_it)` |
| 验证 | `eval/loss` |
| 启用数值损失 | `train/num_loss`、`eval/num_loss`，均为乘配置权重之前的数值 |
| 启用四项生成评测 | `eval/vqa_mmmu`、`eval/vqa_erqa`、`eval/vqa_cv_bench_2d`、`eval/vqa_cv_bench_3d` |

步速是本次启动以来的平均秒数，包含评测等待。显存使用框架记录的峰值预留 GiB。启用 MTP 的 Megatron 作业还会报告 `train/mtp_1_loss` 和 `eval/mtp_1_loss`。当前 Transformers 的 Qwen3.5-9B 主模型只训练主预测头。

### Swift 分步计时

Swift SFT 在每次记录训练 loss 时报告当前更新步，包含该步全部梯度累积。控制台和 `logging.jsonl` 使用下表字段，SwanLab 加上 `train/` 前缀。设环境变量 `WM_STEP_TIMING=0` 可关闭。单机实测可设 `WM_STEP_TIMING=detail`，按多机格式记录每卡输入量和显存。Megatron 沿用自身计时。

| 指标 | 口径 |
| --- | --- |
| `step_time_s` | 从开始取数到训练日志回调，含本步指标同步，不含随后验证、保存和生成评测 |
| `data_wait_s`、`data_wait_rank` | 训练器取齐本步批次的最长等待和对应全局 rank，含数据搬运与样本计数 |
| `forward_backward_s` | 前后向、梯度同步和裁剪，到优化器更新前 |
| `optimizer_s` | 优化器 step 调用，排除学习率更新和清梯度 |
| `sample_wait_s`、`dispatch_s` | 多节点分发器在 rank 0 等待原始样本及准备分组、分发的耗时，分发包含序列化和等待接收端 |
| `encode_s`、`encode_rank` | 多节点本地读图、编码和拼批的最长累计耗时及对应全局 rank |

各阶段分别取跨卡最大值。后台三项按实际消费的批次归属，包含过滤补位，可能与上一步训练重叠，不能直接相加。排查慢步先看 `data_wait_s`。若等待升高，再对照后台三项。若前后向耗时升高，需进一步区分计算与通信。

### 多节点排查

多节点 SFT 在 `logs/console/` 按节点和启动时间写日志，续训也会记录。按主节点地址和启动时间区分作业，按 UTC 对齐各节点。

| 记录 | 怎么看 |
|---|---|
| `node-*.log` 中的 `NCCL INFO` | 多节点默认记录 INIT 和 NET。检查各进程选择的网络、网卡及通道。仅凭设置了 IB 环境变量无法确认实际通路。 |
| `[wm-node] rank=` | Swift 训练进程的全局 rank、CUDA 设备和 GPU UUID。跨作业按 UUID 比对实际使用的卡，主机名和编号都可能变化。 |
| `[wm-step]` | Swift 每次记录训练 loss 时复用已有统计通信。去掉前缀后整段可用 `json.loads` 解析。`ranks` 按全局进程编号列出本节点各进程，每行一个对象。阶段耗时（秒）保留至多 5 位小数，输入元素数（含填充）、最长序列、图像块数、显存（MiB）、累计分配重试和 OOM 次数均为整数。取完数据到记录日志之间的进程主缺页和文件系统输入块增量为 `major_faults`、`input_blocks`，可用于排查映射权重读盘。`stats_gather_ms` 只计本次统计汇总和读回，不代表模型通信总耗时。 |
| 同名 `.jsonl` | 首行是主机、地址、通信配置和 GPU 列名。启动进程每 15 秒独立采集可见卡的功耗、利用率、显存、温度、频率、降频标志、PCIe 和 ECC，以及容器可读的 CPU、内存和网络计数。 |

先按同一步比较慢卡的输入规模和取数等待，再看同一时间段各节点功耗和网络累计值的差分。`rdma_counters=false` 表示未发现 RDMA 计数文件，`read_errors` 和 `gpu_error` 标识读取失败。缺测项不能按零统计，普通网卡流量也不能代替 RDMA 流量。
