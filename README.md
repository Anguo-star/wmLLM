# wmLLM

以同一个视觉语言模型在统一的语言输出空间中生成动作、预测动作执行后的世界状态，并基于真实反馈完成闭环操控。

## 方案与研究报告

- **[主方案 Roadmap HTML](reports/nanoastra_fineart_semantic_world_model_roadmap.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/nanoastra_fineart_semantic_world_model_roadmap.html)**：快慢思考闭环、FineART / AGP 数据构造、来源清单与 prompt 输入输出示例。
- **[阶段性技术研判 HTML](reports/fineart_state_action_gap_and_data_flywheel.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/fineart_state_action_gap_and_data_flywheel.html)**：FineART 上 GPT 能力边界实测、决策点漂移、MotorMind / Vesta / nanoAstra / Neso-RL 对照与自有数据飞轮分工。
- **[混合可验证 RL 方案 HTML](reports/hybrid_verifiable_rl_design.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/hybrid_verifiable_rl_design.html)**：轨道 A（类数学/代码离线 RLVR）+ 轨道 B（可执行物理仿真闭环）双轨设计、确定性奖励与 `AReaL-v2` 异步混训路线。
- **[语义状态打标与反事实数据规范 HTML](reports/semantic_state_and_counterfactual_data_design.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/semantic_state_and_counterfactual_data_design.html)**：真机状态描述打标与仿真复现反事实分叉的统一 `world_state_v1` Schema、防视觉域捷径对比分叉、伪决策点清洗与慢思考 SFT 编译契约。
- **[历史归档：通用 WorldModel / Predictor 调研](reports/world_model_predictor_survey.html)** · [容量核验与重建说明](reports/world_model_predictor_survey.md)。

## 仓库目录总览（单根包 `wmllm/` + 7 个外围目录）

- **唯一核心 Python 包 `wmllm/`**（对标 `AReaL-v2/areal`，与 `ms-swift` / `AReaL-v2` / 隔离仿真 `PYTHONPATH` 零撞名）
- **对外配置与启动入口保持稳定（`configs/`、`scripts/`、`environments/`）**

| 目录 | 定位与职责 | 文档 |
| --- | --- | --- |
| `wmllm/` | 核心 Python 包：`api/`（契约与协议）、`dataset/`（统一 `datasets` 数据源注册表与 FineART 渲染）、`loss/`（数值损失）、`agent/`（具身主脑、显式未来预演与标准策略服务）、`env/`（安全护栏与仿真/真机环境）、`reward/`（校验与奖励）、`workflow/`（多轮闭环流）、`trainer/`（`sft.py` / `rl.py` + `backends/{swift,areal,verl}`）、`eval/`（解耦式客观评测） | [wmllm/README.md](wmllm/README.md) · [wmllm/agent/README.md](wmllm/agent/README.md) · [wmllm/env/README.md](wmllm/env/README.md) · [wmllm/trainer/README.md](wmllm/trainer/README.md) · [wmllm/reward/README.md](wmllm/reward/README.md) · [wmllm/eval/README.md](wmllm/eval/README.md) |
| `tools/` | 离线 CLI 工具集（只单向依赖 `wmllm`）：`data/`（FineART 事件采样、FK/URDF 转换、RLVR manifest 与闭环轨迹筛选导出） | [tools/data/README.md](tools/data/README.md) |
| `configs/` | 动作协议（`protocols/`）、数据准备（`data_preparation/`）与按阶段划分的训练配方（`training/{cpt,sft,rl}/`） | [configs/README.md](configs/README.md) |
| `scripts/` | 运维与启动脚本：`train/`（`run_sft.sh`, `run_rl.sh`）、`eval/`（`run_eval.sh`）、`run/`（`run_task.sh`, `serve_agent.sh`）、`env/`（`wm_env.sh`, `setup_*`, `check_*`）、`data/`、`reports/` | [scripts/README.md](scripts/README.md) |
| `environments/` | 按技术栈隔离的持久化环境锁与核验记录（`swift/`, `areal/`, `geometry/`, `sim/`；零业务代码） | [environments/README.md](environments/README.md) |
| `reports/` & `examples/` | 方案/研判/调研 HTML、执行计划与单条真实数据样例 | — |
| `tests/` | 按域命名的单元测试（`test_agent`, `test_sim_closed_loop`, `test_eval_*`, `test_sft_*`, `test_rl_*`, `test_env_runtime`, `test_fineart_*`） | — |

## 常用入口

```bash
# 1. FineART FAST 离线数据批处理（见 tools/data/README.md）
bash scripts/data/build_fineart_fast_batch.sh --group 0

# 2. SFT 训练（torchrun / ms-swift & Megatron-SWIFT，云启动见 environments/swift/CLOUD_STARTUP.md）
bash scripts/env/setup_swift_env.sh
bash scripts/train/run_sft.sh --startup-check
bash scripts/train/run_sft.sh \
  --TRAIN_CONFIG=configs/training/sft/defaults/swift_sft.yaml --LEARNING_RATE=0.00002

# 3. RL 训练（同一入口支持 ms-swift 轻量单轮 GRPO 与 AReaL-v2 + SGLang 异步多轮闭环 RL）
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/fineart_swift_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/robotwin_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B

# 4. 离线定量动作评测（支持自动拉起本地 SGLang 测 checkpoint、连接已有服务或纯 CPU Oracle 自检）
bash scripts/eval/run_eval.sh \
  --MODEL_DIR=/path/to/Qwen3.5-9B \
  --MANIFEST=/path/to/val.jsonl --OUT_DIR=/tmp/eval_out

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
