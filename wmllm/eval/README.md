# `wmllm/eval/` · 模型评测模块

对训练好的模型或基座模型做**客观定量评测**（输入与 SFT/RL 完全一致，不依赖 PyTorch；RL 训练奖励请用 [`wmllm/reward/`](../reward/README.md)）。

| 文件 | 作用 |
| --- | --- |
| [`client.py`](client.py) | 推理客户端兼容导出（实现位于 [`wmllm/agent/backends/openai_api.py`](../agent/backends/openai_api.py)） |
| [`fineart_offline.py`](fineart_offline.py) | FineART 真机数据离线开环动作物理误差评测与单文件 `badcases.html` 生成 |
| [`sim_closed_loop.py`](sim_closed_loop.py) | 仿真与远程环境（`RoboTwin 2.0` / `Mock` / `Remote`）多轮闭环任务执行与客观成功率评测 |
| [`__main__.py`](__main__.py) | 统一命令行入口 `python -m wmllm.eval <fineart-offline \| sim-closed-loop>` |

## 1. 怎么执行

### 第一步：导出固定验证集（只需跑一次）
从留出验证组（`group-6`，与训练集 `0..5` 不重叠）按任务均衡抽样：
```bash
python tools/data/export_fineart_rlvr_manifest.py \
  --groups-dir /opt/huawei/explorer-env/dataset/wm_share/data/processed/llm_wm/fineart_file_groups_7 \
  --out-dir /tmp/fineart_val_192 \
  --train-samples 0 --val-samples 192 --stride 250 --balance-by-task
```

### 第二步：运行评测（三种方式任选）
```bash
# 方式 A：传本地模型/checkpoint 目录（自动选空闲 GPU 拉起临时 SGLang，跑完自动关闭）
bash scripts/eval/run_eval.sh \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B \
  --MANIFEST=/tmp/fineart_val_192/val.jsonl \
  --OUT_DIR=/tmp/eval_qwen35_9b

# 方式 B：连已经启动好的推理服务
bash scripts/eval/run_eval.sh \
  --BASE_URL=http://127.0.0.1:30000/v1 --MODEL=Qwen3.5-9B \
  --MANIFEST=/tmp/fineart_val_192/val.jsonl --OUT_DIR=/tmp/eval_qwen35_9b

# 方式 C：纯 CPU 自检（oracle 用真值测满分，all_wait 测原地不动基线；不传 --OUT_DIR 只在终端打印结果）
bash scripts/eval/run_eval.sh --POLICY=oracle --MANIFEST=/tmp/fineart_val_192/val.jsonl
```

### Python 代码直接调用（可不落盘）
```python
from wmllm.eval import FineARTOfflineEvaluator, OpenAICompatiblePolicyClient, load_task_manifest

tasks = load_task_manifest("/tmp/fineart_val_192/val.jsonl")
client = OpenAICompatiblePolicyClient(base_url="http://127.0.0.1:30000/v1", model_name="Qwen3.5-9B")

evaluator = FineARTOfflineEvaluator(position_unit="cm")
summary = evaluator.evaluate(tasks, client, out_dir=None)  # 传 out_dir="/tmp/out" 则同时写文件
```

## 2. 结果说明

指定 `--OUT_DIR` 后产出 3 个文件：
- **`summary.json`**：总体指标（`overall`）、原地不动对照基线（`zero_motion_baseline`）及各任务明细（`per_task`）。
- **`predictions.jsonl`**：逐样本原始回复、解析动作、各项物理误差与推理耗时。
- **`badcases.html`**：单文件离线可视化报告（直接浏览器打开，含 Top 误差样本四视角图与真值/预测对照）。

**`summary.json` 核心指标含义**（全为业界通用客观物理量，无人工拍权重）：

| 字段 | 含义（越小/越高越好） |
| --- | --- |
| `parse_success_rate` | 输出合法动作协议的比例（越高越好，`1.0` = 100% 合法） |
| `carriage_violation_rate` | 夹爪行程超出 `[0, 44] mm` 物理限位的比例（越低越好，`0.0` = 无越界） |
| `first_pos_l2_mm` | 首步末端位置误差 mm（中位数 / 均值 / P95，越小越好） |
| `chunk_pos_ade_mm` / `chunk_pos_fde_mm` | 多步整段平均轨迹误差 **ADE** / 终点误差 **FDE** mm（越小越好） |
| `pos_ade_reduction_vs_zero_motion` | 相比“原地不动”误差下降了多少（`1.0` 完美重合，`0.0` 等同不动，`<0` 乱动不如不动） |
| `active_dir_cos_sim_mean` | 运动方向余弦相似度（越接近 `1.0` 方向越准） |
| `chunk_rot_so3_ade_deg` | 三维旋转角度误差 deg（越小越好） |
| `chunk_grip_ade_mm` / `grip_action_macro_f1` | 夹爪行程误差 mm（越小越好）与“开/合/保持”三态分类宏 F1（越高越好） |
| `active_arm_accuracy` | 左右哪只机械臂该动、哪只该 `wait` 的判断准确率（越高越好） |
| `ttft_ms` / `latency_ms` | 首 token 延迟与单轮总耗时 ms |

---

## 3. 仿真与远程闭环任务评测（`sim-closed-loop`）

同一入口可驱动自有 VLM（`direct / predict_replan / lookahead`）或外部 `LaWAM / OpenPI` 服务在 `RoboTwin 2.0`、`Mock` 或远程环境上执行闭环任务：

```bash
# 1) 在 RoboTwin 2.0 上跑闭环评测并保存轨迹与 summary.json
CUDA_VISIBLE_DEVICES=0 bash scripts/run/run_task.sh \
  --ENV=robotwin --TASKS=click_bell,beat_block_hammer --EPISODES=5 \
  --BASE_URL=http://127.0.0.1:30000/v1 --MODEL_NAME=Qwen3.5-9B --MODE=lookahead \
  --OUT_DIR=/tmp/eval_robotwin

# 2) 同口径评测外部 LaWAM / OpenPI WebSocket 策略服务
CUDA_VISIBLE_DEVICES=0 bash scripts/run/run_task.sh \
  --ENV=robotwin --TASKS=click_bell --AGENT=lawam --WS_URI=ws://127.0.0.1:10093 \
  --OUT_DIR=/tmp/eval_lawam
```

产出 `summary.json`（含客观 `success_rate`、平均轮数/步数、安全护栏/报错率 `turn_error_rate`、报错后自纠恢复率 `error_recovery_rate`、人工接管占比 `intervention_turn_rate`、单轮延迟分位数及 `per_task` 明细）与完整闭环轨迹 `trajectories.jsonl`。
