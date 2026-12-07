# `backends/` · 外部训练框架适配层

所有第三方训练框架（`ms-swift`、`AReaL-v2`、`verl`）均外置 checkout 并按版本锁定，本目录只放**可替换的薄适配层**。同一框架下 SFT / CPT / RL 适配统一收拢在各自目录中。

## 调用关系（严格单向依赖 DAG）

```text
configs/training/{cpt,sft,rl}/*.yaml + CLI
                 │
                 ▼
scripts/train/run_{sft,rl}.sh  ──►  trainer/trainer_{sft,rl}.py
                                              │
                                              ▼
                                 backends/{swift,areal,verl}/
                                              │
                     ┌────────────────────────┴────────────────────────┐
                     ▼                                                 ▼
         dataset/ & loss/                                        env_runtime/
   (共享渲染与自定义损失)                            (协议 / 上下文 / 隔离仿真 / Verifier / 奖励 / 异步驱动)
```

## 目录速查

| 路径 | 框架 | 职责 |
| --- | --- | --- |
| [base.py](base.py) | 共享 | `RLJobSpec` / `LaunchPlan` / `RLBackend` 注册表，及 `ConsoleLog`、秘钥脱敏、YAML 加载与 `wm_launch.json` 审计 |
| [swift/](swift/) | `ms-swift` & `Megatron-SWIFT` | SFT/CPT 多模态数据集插件（`dataset_*.py`）、Megatron 日志与并行插件（`megatron_*.py`），以及预留 `rl.py`（单机 GRPO） |
| [areal/](areal/) | `AReaL-v2`（SGLang 默认） | `rl.py`（配方翻译与外接启动）、`entry.py`（`PPOTrainer` 入口）、`workflow_vlm.py`（SGLang Qwen-VL 多轮 `RolloutWorkflow` 薄壳）、`task_dataset.py` |
| [verl/](verl/) | `verl`（预留） | `rl.py` 扩展桩（对标 Fast-RUA `verl + LMCache`） |

## 常用 RL 启动命令

```bash
# 干跑检查（无需 GPU / 仿真）
bash scripts/train/run_rl.sh --dry-run \
  --TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B

# 单机 local / 多机 CCE Ray 集群正式启动
bash scripts/train/run_rl.sh --RL_BACKEND=areal \
  --TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B

# 覆盖配方参数，"--" 后透传给后端
bash scripts/train/run_rl.sh --dry-run \
  --MODEL_DIR=/path/to/model --WM_MAX_TURNS=4 --LEARNING_RATE=2e-6 -- gconfig.n_samples=8
```

## 扩展新后端（3 步）

1. 在 `backends/<name>/` 实现 `RLBackend`（`validate` + `build_launch`）并调用 `register_rl_backend(...)`；
2. 在后端的 rollout 回调中调用 `env_runtime.AsyncEpisodeDriver.run_episode(task, generate_fn)`；
3. 在 `configs/training/rl/defaults/` 增加默认 YAML。**无需修改 `env_runtime/` 或 `trainer/trainer_rl.py`。**
