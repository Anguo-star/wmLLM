# `wmllm/eval/` · 客观定量评测模块

## 启动评测与推理服务

统一评测入口为 [scripts/eval/run_eval.sh](../../scripts/eval/run_eval.sh)。在仓库根目录预览[评测配置](../../configs/eval/README.md)，或连接已有服务运行收录组。

```bash
bash scripts/eval/run_eval.sh --EVAL_CONFIG=configs/eval/base/qwen3_8_27b.yaml --dry-run
bash scripts/eval/run_eval.sh --BASE_URL=http://127.0.0.1:30189/v1 --MODEL=demo --COLLECTION=open-lite --dry-run
```

独立启服用 `python -m wmllm.serving --MODEL_DIR=/checkpoint --MODEL=demo --TP=4`。默认持续运行。传入 `--READY_FILE=/tmp/endpoint` 可在就绪后读取两行内容，依次为 URL 和模型名。追加 `-- 命令 参数…` 时，子命令可读取 `WM_SERVER_URL` 和 `WM_SERVER_MODEL`，退出后服务自动关闭。

## RoboTwin 的 ALOHA 标定对照

nanoAstra `5a99fb7` 为腕部相机临时复制机器人配置。当前 RoboTwin 规划器按配置路径中的 `aloha-agilex` 选择基座偏航标定。下面的[入口](../../scripts/eval/run_robotwin_calibrated.py)仅给子进程指定带此名称的临时目录，调用原评测脚本并检查各局结果。仅用于此组合下的 ALOHA 诊断。

在仓库根目录运行，`NANOASTRA_ROOT` 默认指向同级 nanoAstra。将 `API_BASE` 和 `MODEL` 设为已启动的推理服务地址和模型名。

```bash
"$WM_RUNTIME/envs/robotwin/bin/sim_python.sh" scripts/eval/run_robotwin_calibrated.py \
  --task place_empty_cup --mode paused --episodes 10 --no_video \
  --api_base "$API_BASE" --model "$MODEL" --output "$RUN_DIR/calibrated"
```

每次使用新输出目录。复现原版时将脚本换成 `../nanoAstra/scripts/eval_robotwin.py`，另存到 `$RUN_DIR/native`，保持原生和标定结果分列。

## 评测模块

一句话定位：**`wmLLM` 的纯客观物理与闭环能力标尺**——输入渲染与 SFT/RL 100% 同源，但**只汇报零主观权重的业界通用物理误差与真实闭环成功率**（零 PyTorch 依赖；RL 训练打分请用 [`wmllm/reward/`](../reward/README.md)）。

```text
待测模型 / 服务 ──┬──► fineart-offline (真机留出集动作)   ──► 毫米/角度 ADE·FDE + 夹爪 F1 + 单文件 badcases.html
                  ├──► state-predict   (状态与反事实推演) ──► DESCRIBE/COMPARE + 同图异动成对区分度 + 仅看首帧 I_0 纯 ee_delta 达成率
                  ├──► sim-closed-loop (RoboTwin/远程闭环)──► 真实任务成功率 + 反馈适应恢复率 + trajectories.jsonl
                  ├──► vqa-guard       (通用多模态防遗忘) ──► 精确/多选/数值容差空间问答准确率
                  └──► compare         (多模型四维总表)   ──► 一键聚合各维度 summary.json 产出 comparison.{json,md,html}
```

| 文件 | 一句话职责 |
| --- | --- |
| [`client.py`](client.py) | **多模态推理客户端接口**：统一导出 [`wmllm/agent/backends/openai_api.py`](../agent/backends/openai_api.py) 客户端能力。 |
| [`fineart_offline.py`](fineart_offline.py) | **真机离线动作评测**：并发测量双臂三维位移、`SO(3)` 旋转、夹爪轨迹误差并生成可视化 `badcases.html`。 |
| [`state_predict.py`](state_predict.py) | **世界状态与反事实因果推演评测**：评测 `DESCRIBE / COMPARE / PREDICT`（含 `fork_group_id` 同图异动成对区分度）及 4 大双臂刚体场景仅看首帧 $I_0$ 的一次规划纯 `ee_delta` 执行成功率。 |
| [`sim_closed_loop.py`](sim_closed_loop.py) | **仿真与远程闭环评测**：驱动任意 Agent（含外部 `LaWAM/OpenPI`）在 `RoboTwin 2.0` 或真机边缘端测真实闭环成功率。 |
| [`vqa_guard.py`](vqa_guard.py) | **通用多模态防遗忘抽测**：支持精确文本、多选选项与数值容差 VQA 评测，监控具身微调后通用视觉理解是否退化。 |
| [`compare.py`](compare.py) | **四维横向对比总表生成器**：聚合多个 Checkpoint 的四维 `summary.json`，计算相对基线 $\Delta$ 并直出 Markdown / 单文件 HTML 总表。 |
| [`__main__.py`](__main__.py) | **统一命令行入口**：`python -m wmllm.eval <fineart-offline \| state-predict \| sim-closed-loop \| vqa-guard \| compare>`。 |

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

产出 `summary.json`（含客观 `success_rate`、平均轮数/步数、运行时异常/拦截率 `turn_error_rate`、反馈闭环适应完成率 `feedback_adaptation_rate`、人工接管占比 `intervention_turn_rate`、单轮延迟分位数及 `per_task` 明细）与完整闭环轨迹 `trajectories.jsonl`。

---

## 4. 世界状态/反事实推演评测、防遗忘抽测与四维对比总表

```bash
# 1) 单步世界状态 (DESCRIBE / COMPARE / 同图异动 PREDICT 成对区分度) + 4 大双臂基准仅看首帧 I_0 一次规划达成率
python3 -m wmllm.eval state-predict \
  --dataset /tmp/compiled_slow_sft/val_sft.jsonl \
  --bimanual-benchmark --episodes-per-scenario 5 \
  --base-url http://127.0.0.1:30000/v1 --model Qwen3.5-9B \
  --think-mode slow_free --out-dir /tmp/eval_state_predict

# 2) 通用多模态与空间理解防遗忘抽测（支持 exact / choice / numeric 三种客观题型）
python3 -m wmllm.eval vqa-guard \
  --dataset /path/to/vqa_guard_eval.jsonl \
  --base-url http://127.0.0.1:30000/v1 --model Qwen3.5-9B \
  --out-dir /tmp/eval_vqa_guard

# 3) 一键聚合多个 Checkpoint 的四维 summary.json 生成横向对比总表（comparison.json / .md / .html）
python3 -m wmllm.eval compare \
  --run "Base-FAST=/tmp/eval_base" \
  --run "Line1-DirectRL=/tmp/eval_line1" \
  --run "Line2+3-CausalRL=/tmp/eval_line23" \
  --baseline "Base-FAST" \
  --out-dir /tmp/eval_comparison
```
