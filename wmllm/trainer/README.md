# `wmllm/trainer/` · 训练入口与外部框架后端

所有第三方训练框架（`ms-swift`、`AReaL-v2`、`verl`）均外置 checkout 并按版本锁定，本目录收拢阶段薄入口（`sft.py`、`rl.py`）以及可替换的框架适配层 `backends/`。

## 调用关系（严格单向依赖 DAG）

```text
configs/training/{cpt,sft,rl}/*.yaml + CLI
                 │
                 ▼
scripts/train/run_{sft,rl}.sh  ──►  wmllm/trainer/{sft,rl}.py
                                              │
                                              ▼
                                 wmllm/trainer/backends/{swift,areal,verl}/
                                              │
                     ┌────────────────────────┴────────────────────────┐
                     ▼                                                 ▼
        wmllm/{dataset,loss}/                           wmllm/{api,env,reward,workflow}/
       (共享渲染与自定义损失)                            (协议 / 隔离仿真 / 校验 / 奖励 / 异步驱动)
```

## 目录速查

| 路径 | 框架 | 职责 |
| --- | --- | --- |
| [sft.py](sft.py) | SFT 入口 | 解析配方、CLI 覆盖、数据集混采比例与插件拼装，分发至 `ms-swift` / `Megatron-SWIFT` |
| [rl.py](rl.py) | RL 入口 | 统一 RL CLI 与审计记录，向下分发至注册的 RL 后端 |
| [backends/base.py](backends/base.py) | 共享 | `RLJobSpec` / `LaunchPlan` / `RLBackend` 注册表、`ConsoleLog`、秘钥脱敏与 `wm_launch.json` 审计 |
| [backends/swift/](backends/swift/) | `ms-swift` & `Megatron-SWIFT` | 通用数据集桥接器（`dataset_bridge.py` + `dataset_format.py`）、Megatron 日志与并行插件（`megatron_*.py`），以及预留 `rl.py` |
| [backends/areal/](backends/areal/) | `AReaL-v2`（SGLang 默认） | `rl.py`（配方翻译与启动）、`entry.py`（`PPOTrainer` 入口）、`workflow_vlm.py`（多轮 `RolloutWorkflow` 薄壳）、`task_dataset.py` |
| [backends/verl/](backends/verl/) | `verl`（预留） | `rl.py` 扩展桩（对标 Fast-RUA `verl + LMCache`） |

## 常用 RL 启动命令

```bash
# 干跑检查（无需 GPU / 仿真）
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/fineart_rlvr_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B

# 单机 local / 多机 CCE Ray 集群正式启动
bash scripts/train/run_rl.sh --RL_BACKEND=areal \
  --RL_CONFIG=configs/training/rl/robotwin_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B

# 覆盖配方参数，"--" 后透传给后端
bash scripts/train/run_rl.sh --dry-run \
  --MODEL_DIR=/path/to/model --WM_MAX_TURNS=4 --LEARNING_RATE=2e-6 -- gconfig.n_samples=8
```

## 扩展新后端（3 步）

1. 在 `wmllm/trainer/backends/<name>/` 实现 `RLBackend`（`validate` + `build_launch`）并调用 `register_rl_backend(...)`；
2. 在后端的 rollout 回调中调用 `wmllm.workflow.AsyncEpisodeDriver.run_episode(task, generate_fn)`（若对接单轮同步奖励回调如 `ms-swift` ORM 或 `verl` `compute_score`，直接调用 [`wmllm/reward/README.md`](../reward/README.md) 中的 `wmllm.reward.score_fineart_response` / `score_fineart_group`，绝不反向依赖 `wmllm.eval`）；
3. 在 `configs/training/rl/defaults/` 增加默认 YAML。**无需修改 `wmllm/workflow/` 或 `wmllm/trainer/rl.py`。**
