# wmLLM

以同一个视觉语言模型在统一的语言输出空间中生成动作、预测动作执行后的世界状态，并基于真实反馈完成闭环操控。

## 方案与研究报告

- **[主方案 Roadmap HTML](reports/nanoastra_fineart_semantic_world_model_roadmap.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/nanoastra_fineart_semantic_world_model_roadmap.html)**：快慢思考闭环、FineART / AGP 数据构造、来源清单与 prompt 输入输出示例。
- **[阶段性技术研判 HTML](reports/fineart_state_action_gap_and_data_flywheel.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/fineart_state_action_gap_and_data_flywheel.html)**：FineART 上 GPT 能力边界实测、决策点漂移、MotorMind / Vesta / nanoAstra / Neso-RL 对照与自有数据飞轮分工。
- **[混合可验证 RL 方案 HTML](reports/hybrid_verifiable_rl_design.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/hybrid_verifiable_rl_design.html)**：轨道 A（类数学/代码离线 RLVR）+ 轨道 B（可执行物理仿真闭环）双轨设计、确定性奖励与 `AReaL-v2` 异步混训路线。
- **[语义状态打标与反事实数据规范 HTML](reports/semantic_state_and_counterfactual_data_design.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/semantic_state_and_counterfactual_data_design.html)**：真机状态描述打标与仿真复现反事实分叉的统一 `world_state_v1` Schema、防视觉域捷径对比分叉、伪决策点清洗与慢思考 SFT 编译契约。
- **[历史归档：通用 WorldModel / Predictor 调研](reports/world_model_predictor_survey.html)** · [容量核验与重建说明](reports/world_model_predictor_survey.md)。

## 仓库目录总览（四层正交结构）

- **用户入口按阶段（`cpt / sft / rl`）** · **外部框架按后端（`swift / areal / verl`）** · **核心能力与运行时跨阶段共享**

| 目录 | 定位与职责 | 文档 |
| --- | --- | --- |
| `configs/` | 动作协议（`protocols/`）、数据准备（`data_preparation/`）与按阶段划分的训练配方（`training/{cpt,sft,rl}/`） | [configs/README.md](configs/README.md) |
| `scripts/` | 运维与启动脚本：`train/`（`run_sft.sh`, `run_rl.sh`）、`env/`（`wm_env.sh`, `setup_*`, `check_*`）、`data/`、`reports/` | [scripts/README.md](scripts/README.md) |
| `trainer/` | 极薄阶段入口：`trainer_sft.py`、`trainer_rl.py`（预留 `trainer_cpt.py`），向下分发给 `backends/` | — |
| `backends/` | 外部框架适配层（SFT/CPT/RL 通用）：`swift/`（ms-swift & Megatron-SWIFT）、`areal/`（外接 AReaL-v2）、`verl/`（预留） | [backends/README.md](backends/README.md) |
| `dataset/` | 跨阶段共享的 `FineARTFastDataset` 与单源 prompt 渲染（`fineart_fast.py`） | — |
| `env_runtime/` | 框架无关闭环运行时（SFT 评测 / RL / 轨迹采集共用）：协议解析、上下文窗口、隔离仿真、Verifier、奖励与异步驱动 | [env_runtime/README.md](env_runtime/README.md) |
| `loss/` | 自定义损失插件（`num_loss_sft.py`） | — |
| `environments/` | 按技术栈隔离的持久化环境锁与核验记录（`swift/`, `areal/`, `geometry/`, `sim/`；不放业务代码） | [environments/README.md](environments/README.md) |
| `tools/data/` | FineART 离线事件采样、FK/URDF 转换、几何与数值校验管线 | [tools/data/README.md](tools/data/README.md) |
| `reports/` & `examples/` | 方案/研判/调研 HTML 与单条真实数据样例 | — |
| `tests/` | 按域命名的单元测试（`test_sft_*`, `test_rl_*`, `test_env_runtime`, `test_fineart_*`） | — |

## 常用入口

```bash
# 1. FineART FAST 离线数据批处理（见 tools/data/README.md）
bash scripts/data/build_fineart_fast_batch.sh --group 0

# 2. SFT 训练（torchrun / ms-swift & Megatron-SWIFT，云启动见 environments/swift/CLOUD_STARTUP.md）
bash scripts/env/setup_swift_env.sh
bash scripts/train/run_sft.sh --startup-check
bash scripts/train/run_sft.sh \
  --TRAIN_CONFIG=configs/training/sft/defaults/swift_sft.yaml --LEARNING_RATE=0.00002

# 3. RL 训练（单机 local / 多机 CCE Ray 集群，外接 AReaL-v2 + SGLang）
bash scripts/env/setup_areal_env.sh
bash scripts/train/run_rl.sh --startup-check
bash scripts/train/run_rl.sh --dry-run \
  --TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B
```

### FineART FAST Dataset（训练与推理共用）

```python
from dataset import FineARTFastDataset

dataset = FineARTFastDataset.from_indexes("/批次目录/fast/index.json", position_unit="cm")
training_row = dataset[0]
inference_row = dataset.inference_input(0)
```

传入 `require_progress=True` 时仅保留含非空 `progress` 文本的样本；`position_unit="cm"` 在读取时统一换算末端/基座坐标与 `move` 标签（夹爪保持 mm，旋转保持 deg）。`render_fast_user` 同时被 `env_runtime/protocol.py` 复用，确保 SFT、离线闭环评测与在线 RL 渲染口径一致。
