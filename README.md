# wmLLM

以同一个视觉语言模型在统一的语言输出空间中生成动作、预测动作执行后的世界状态，并基于真实反馈完成闭环操控。

## 方案与研究报告

- [Qwen3.5-9B 实验迭代与 RoboTwin 对照](reports/experiments/qwen3_5_9b_versions.md)

- **[双窗口并行实操手册：方案 A（直接 RL）× 方案 B（无头仿真与反事实）](reports/parallel_ab_execution_guide.md)**：供两个独立终端窗口并行开展实验的完整行动清单、量纲/Thinking 开关必查暗礁、防冲突文件边界与统一四维PK命令。
- **[主方案 Roadmap HTML](reports/nanoastra_fineart_semantic_world_model_roadmap.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/nanoastra_fineart_semantic_world_model_roadmap.html)**：一条统一顶层契约（弹性 `1..24` 步长链 + `free_cot / <sim>` 双模式思考）、三条正交技术路线（Prompt 直接 RL / 真机状态原语打标 CoT SFT / 无头刚体反事实与因果内化）、四维客观评测与 FineART 真实样本展示。
- **[训评执一体化执行计划 Markdown](reports/eval_and_sim_execution_plan.md)**：系统职责边界、三维度可插拔后端清单与全阶段验收总表。
- **[三轨可验证 RL 方案 HTML](reports/hybrid_verifiable_rl_design.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/hybrid_verifiable_rl_design.html)**：轨道 A（真机离线五档硬门控 RLVR）+ 轨道 B（物理仿真闭环）+ 轨道 C（无头双臂刚体 `outcome_only / world_and_outcome` 双模 RLVR），双可切换训练后端（`ms-swift` GRPO & `AReaL-v2`）。
- **[真机状态打标与无头反事实数据规范 HTML](reports/semantic_state_and_counterfactual_data_design.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/semantic_state_and_counterfactual_data_design.html)**：路线二（真机状态原语打标）与路线三（无头刚体反事实合成）共用的 `world_state_v1` 4 维刚体几何锚点、`free_cot / sim_cot` 双风格编译与五条防泄漏红线。
- **[阶段性技术研判 HTML](reports/fineart_state_action_gap_and_data_flywheel.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/fineart_state_action_gap_and_data_flywheel.html)**：FineART 上能力边界实测、决策点漂移、业界方法对照与数据飞轮分工。
- **[历史归档：通用 WorldModel / Predictor 调研](reports/world_model_predictor_survey.html)** · [容量核验与重建说明](reports/world_model_predictor_survey.md)。

## 仓库目录总览（单根包 `wmllm/` + 7 个外围目录）

- **唯一核心 Python 包 `wmllm/`**（对标 `AReaL-v2/areal`，与 `ms-swift` / `AReaL-v2` / 隔离仿真 `PYTHONPATH` 零撞名）
- **对外配置与启动入口保持稳定（`configs/`、`scripts/`、`environments/`）**

| 目录 | 定位与职责 | 文档 |
| --- | --- | --- |
| `wmllm/` | 核心 Python 包：`api/`（契约与协议）、`dataset/`（统一 `datasets` 数据源注册表与 FineART 渲染）、`loss/`（数值损失）、`agent/`（具身主脑、显式未来预演与标准策略服务）、`env/`（安全护栏与仿真/真机环境）、`reward/`（校验与奖励）、`workflow/`（多轮闭环流）、`trainer/`（`sft.py` / `rl.py` + `backends/{swift,areal,verl}`）、`eval/`（解耦式客观评测） | [wmllm/README.md](wmllm/README.md) · [wmllm/agent/README.md](wmllm/agent/README.md) · [wmllm/env/README.md](wmllm/env/README.md) · [wmllm/trainer/README.md](wmllm/trainer/README.md) · [wmllm/reward/README.md](wmllm/reward/README.md) · [wmllm/eval/README.md](wmllm/eval/README.md) |
| `tools/` | 离线 CLI 工具集（只单向依赖 `wmllm`）：`data/`（FineART 事件采样、真机状态/原语打标、无头双臂反事实合成、慢思考多任务编译与闭环轨迹筛选导出） | [tools/data/README.md](tools/data/README.md) |
| `configs/` | 动作与世界状态协议（`protocols/{action,state}/`）、数据准备（`data_preparation/`）与按阶段划分的训练配方（`training/{cpt,sft,rl}/`） | [configs/README.md](configs/README.md) |
| `scripts/` | 运维与启动脚本：`train/`（`run_sft.sh`, `run_rl.sh`）、`eval/`（`run_eval.sh`）、`run/`（`run_task.sh`, `serve_agent.sh`）、`env/`（`wm_env.sh`, `setup_*`, `check_*`）、`data/`、`reports/` | [scripts/README.md](scripts/README.md) |
| `environments/` | 按技术栈隔离的持久化环境锁与核验记录（`swift/`, `areal/`, `geometry/`, `sim/`；零业务代码） | [environments/README.md](environments/README.md) |
| `reports/` & `examples/` | 方案/研判/调研 HTML、执行计划、真机边缘端接入模板（`examples/real_robot/`）与单条真实数据样例 | [examples/real_robot/README.md](examples/real_robot/README.md) |
| `tests/` | 按域命名的单元测试（`test_agent`, `test_bimanual_causal`, `test_eval_and_real_edge`, `test_sim_closed_loop`, `test_eval_*`, `test_sft_*`, `test_rl_*`, `test_env_runtime`, `test_fineart_*`） | — |

## 常用入口

**[Real2Sim 使用说明](examples/real2sim/README.md)** · [场景 YAML](configs/real2sim/scenes/) · [切换真机数据与机械臂](examples/real2sim/README.md#切换真机数据与机械臂) · [数据源与机器人配置](configs/real2sim/profiles.json) · [真机与仿真回放](reports/real2sim_ep08691.html)

```bash
# 1. FineART FAST 离线数据批处理（见 tools/data/README.md）
bash scripts/data/build_fineart_fast_batch.sh --group 0

# 2. SFT 训练（torchrun / ms-swift & Megatron-SWIFT，云启动见 environments/swift/CLOUD_STARTUP.md）
bash scripts/env/setup_swift_env.sh
bash scripts/train/run_sft.sh --startup-check
bash scripts/train/run_sft.sh \
  --TRAIN_CONFIG=configs/training/sft/defaults/swift_sft.yaml --LEARNING_RATE=0.00002

# 3. RL 训练（同一入口支持 ms-swift 轻量单轮 GRPO 与 AReaL-v2 异步 RL；涵盖真机离线、自由 CoT 直接 RL、无头因果内化与 RoboTwin 闭环）
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/fineart_swift_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B --WM_TASK_MANIFEST=/path/to/val.jsonl
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/robotwin_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B

# 4. 四维客观定量评测（真机离线动作 | 状态与反事实推演 | 仿真/真机闭环 | VQA 防遗忘 → 横向对比总表）
bash scripts/eval/run_eval.sh \
  --MODEL_DIR=/path/to/Qwen3.5-9B \
  --MANIFEST=/path/to/val.jsonl --OUT_DIR=/tmp/eval_out
python3 -m wmllm.eval state-predict --bimanual-benchmark --policy oracle --out-dir /tmp/eval_bimanual
python3 -m wmllm.eval compare --run "Base=/tmp/eval_base" --run "Candidate=/tmp/eval_out" --out-dir /tmp/eval_cmp

# 5. 仿真/远程闭环任务执行与标准 WebSocket 策略服务（支持 direct / predict_replan / lookahead，直连 RoboTwin 2.0 或真机）
bash scripts/run/run_task.sh --ENV=robotwin --TASKS=click_bell --MODEL_DIR=/path/to/Qwen3.5-9B --MODE=lookahead
bash scripts/run/serve_agent.sh --BACKEND=vlm --BASE_URL=http://127.0.0.1:30000/v1 --MODEL_NAME=Qwen3.5-9B --MODE=lookahead --PORT=10093
```

### 统一数据源与 FineART FAST Dataset

训练配方统一通过小写 `datasets` 配置项按 `name`（如 `fineart_fast`、`honey_vqa`、`chat_files`）与 `path` 声明数据源（详见 [CLOUD_STARTUP.md](environments/swift/CLOUD_STARTUP.md#混合训练数据)）；Python 侧也可直接复用单源渲染器：

```python
from wmllm.dataset import FineARTFastDataset

dataset = FineARTFastDataset.from_indexes(
    "/批次目录/fast/index.json",
    position_unit="cm",
    allow_null_progress=True,
)
training_row = dataset[0]
inference_row = dataset.inference_input(0)
```

默认 `allow_null_progress=True`（保留 `progress: null` 的起步帧样本；设为 `False` 时丢弃 `null` 样本并要求输出非空子任务文本）；`position_unit="cm"` 在读取时统一换算末端/基座坐标与 `move` 标签（夹爪保持 mm，旋转保持 deg）。`render_fast_user` 同时被 `wmllm/api/protocol.py` 复用，确保 SFT、离线闭环评测与在线 RL 渲染口径一致。
