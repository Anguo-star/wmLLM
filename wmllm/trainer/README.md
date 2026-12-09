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
                   ├── [backend: swift] 轻量单轮 GRPO (零 Ray 依赖，单机/多卡 torchrun 快速迭代)
                   │     └─► orm_plugin.py 直调 wmllm.reward (FineART 五档动作奖励 | 双臂无头因果轨迹内化奖励 | 格式奖励)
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

### 场景 B：切换不同后端跑 RL 训练（同一入口 `run_rl.sh`）

```bash
# 1) 轻量单轮 GRPO（用 ms-swift 后端，零 Ray 依赖，直接复用五档离线动作奖励）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/fineart_swift_grpo_smoke.yaml \
  --MODEL_DIR=/path/to/Qwen3.5-9B \
  --WM_TASK_MANIFEST=/path/to/fineart_train.jsonl

# 2) 路线一：自由自然 <think> + 弹性 1..24 步长动作链直接 RL（无头纯物理结果奖励 wmllm_bimanual_exec）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml \
  --MODEL_DIR=/path/to/Qwen3.5-9B \
  --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl

# 3) 路线三：零渲染“执行轨迹内化”因果 RLVR（支持 ms-swift GRPO 或 AReaL 双后端，同步校验 <sim> 探针与 ee_delta 物理达成）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo_smoke.yaml \
  --MODEL_DIR=/path/to/Qwen3.5-9B \
  --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl

# 4) 多轮物理仿真闭环 RL（用 AReaL-v2 + SGLang 后端，在隔离 RoboTwin 2.0 环境中在线交互）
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
