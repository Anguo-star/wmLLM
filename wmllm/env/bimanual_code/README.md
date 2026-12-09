# `wmllm/env/bimanual_code/` · 无头双臂刚体因果引擎与反事实基准

一句话定位：**`wmLLM` 的无头双臂刚体因果动力学先知（`bimanual_code`）**——直接加载 FineART 真机同款 `trossen_dual_arm_SA.urdf` 双臂运动学与四相机外参，在训练与数据构造期采用 **“Code-First + 仅首帧/检查点/扰动帧稀疏渲染（`I_0` / `I_t`）+ 中间全无头物理推演（`~12 ms/多步分支`，纯 CPU `OSMesa` 0 GPU 显存）”**，同时支撑**零特权纯 `ee_delta` `1..24` 步长动作链物理闭环执行**与 **`<sim>` 探针树状反事实核验**，服务自由自然推演（`free_cot`）与探针内嵌推演（`sim_cot`）两条路线；到了部署推理期**彻底卸掉代码解释器与视频生成模型**。

---

## 1. 一张图看懂“训练期无头物理蒸馏 → 推理期零打码内化推演”

```text
  [训练与数据构造期：Code-First + 稀疏渲染 + 无头刚体物理真值]
  程序化采样 Trossen 双臂刚体场景 (毫米级真值 s_0)
         │
         ├──► 仅在首帧 I_0、检查点与中途滑移时刻 I_t 稀疏渲染四视角图，其余中间步 0 渲染
         │
         ├──► 无头 MuJoCo 极速分叉 (单核 ~12 ms/多步分支，一键产出同源成对的 free_cot & sim_cot)
         │      ├─ 正向长链路 & 多轮检查点 ──► slow_start_plan (4..11 步多阶段长 ee_delta 链 | 检查点前瞻分段)
         │      │                            + fast_continuation (符合预期时空 <think></think> 极速续接)
         │      │                            + slow_perturbation_replan (观测滑移偏离预期时唤醒慢思考重锚)
         │      └─ 12 条反事实失败分支     ──► counterfactual_predict (同首帧异动作对比预测，严禁坏动作混入 ACT 标签)
         │
         └──► 在线 RLVR (ms-swift GRPO / AReaL 双后端)：
                ├─ 路线一直接 RL (wmllm_bimanual_exec, outcome_only)：自由自然 <think> + 纯 ee_delta 长动作链物理达成奖励
                └─ 路线三因果 RL (wmllm_causal_trace, world_and_outcome)：<sim> 探针快照分支校验 (0.45·R_world) + 物理执行 (0.45·R_task) + 快慢对齐 (0.10·R_bridge)

  [实际部署推理期：0 代码解释器 · 0 视频生成器 · 同一个 VLM 权重]
  当前四视角图像 + 本体末端坐标 ──► 起点/不确定点/异常时 SLOW (<think>自然推演 [可选 <sim> 探针]</think> + 1..24 步 ee_delta)
                              └─► 正常推进时 FAST (空 <think></think> + ee_delta 低延迟直出)
```

---

## 2. 模块清单（每个文件只干一件事）

| 文件 | 一句话职责 |
| --- | --- |
| [`engine.py`](engine.py) | **无头 Trossen 刚体物理内核**：加载真机 URDF（含机械臂关节重力补偿 `qfrc_bias`）与四相机标定，既支持**纯 `ee_delta` `1..24` 步连续接触物理闭环**（按压防滑、闭合抓取、空中换手、抽屉阻尼、偏心倾覆），也支持 7 类接地双臂原语步进与按需 `OSMesa` 渲染。 |
| [`scenarios.py`](scenarios.py) | **4 大双臂反事实基准场景**：程序化生成随机化双臂刚体/抽屉铰链场景、多阶段正向长动作链、12 条反事实干预分支及中途滑移扰动配置。 |
| [`worker.py`](worker.py) | **隔离子进程 JSON-RPC 服务端**：运行在 `$WM_RUNTIME/envs/fineart-mujoco-py310` 中，提供标准 `reset/step/snapshot/restore` 以及统一的纯 `ee_delta` + `<sim>` 探针快照校验 `eval_response`。 |
| [`env.py`](env.py) | **主进程轻量桥接器**：纯标准库实现（主训练/评测环境零 `mujoco` 包依赖），通过 `create_env("bimanual_code")` 自动拉起隔离 Worker。 |

> 配套协议与奖励层：接地双臂原语与 `ee_delta` 编译器位于 [`wmllm/api/causal.py`](../../api/causal.py)，解耦双重因果奖励位于 [`wmllm/reward/causal_trace.py`](../../reward/causal_trace.py)。

---

## 3. 四大双臂刚体反事实基准场景

所有技能原语均通过**工作台可观测坐标 `pos_cm` + 可供性部位 `part`** 寻址（零特权 `obj_id` 泄露）：

| 基准场景 | 核心双臂物理机制 | 自动构造的反事实失败分支（物理失败码） |
| --- | --- | --- |
| **`handover_reorient`**<br>跨区换手与朝向重整 | `blue_rod` 位于左极限区（`far_left`），`target_socket` 在右极限区（`far_right`），需中央换手并留空 `insert_tip` | • 右臂强行跨中线直抓 → `IK_UNREACHABLE`<br>• 左臂不换手直接跨区插装 → `IK_UNREACHABLE`<br>• 首步误抓零件待插端（`insert_tip`）导致第 3 步插槽卡死 → `AFFORDANCE_BLOCKED` |
| **`hold_and_pull`**<br>单手按压扶稳 + 单手拉抽屉 | 轻质抽屉柜 `drawer_box` 静摩擦小于导轨阻力，必须左臂与右臂**并行**（`simultaneous`）按住柜顶并拉把手 | • 省掉左臂 `hold_stabilize` 直接拉抽屉 → 柜体整体前滑 `BASE_SLIPPED`<br>• 先按压再松手串行拉抽屉（未保持同步扶稳） → `BASE_SLIPPED`<br>• 左臂跨过中线去拉右侧死角把手 → `IK_UNREACHABLE` |
| **`obstacle_deconfliction`**<br>障碍腾挪与中线防撞排序 | 中央 `yellow_tray` 被 `red_obstacle` 占据，需先由右臂推离清障再由左臂放入 `green_cube` | • 不清障直接把 `green_cube` 放入目标托盘 → `TARGET_ZONE_OCCUPIED`<br>• 左右臂在中线同时执行推障与放块近距合拢 → `ARM_ARM_COLLISION`<br>• 推障位移过小未腾出目标托盘 → `TARGET_ZONE_OCCUPIED` |
| **`simultaneous_lift`**<br>宽横梁双臂同步平衡抬升 | 38 cm 宽重横梁 `balance_beam` 跨越双臂工作区，单手或非对称抓点均会因重力矩失衡倾覆 | • 左臂单手抓左端抬升 → `TORQUE_TOPPLED`<br>• 右臂单手抓右端抬升 → `TORQUE_TOPPLED`<br>• 双臂抓点不对称（中心 + 右端）导致力矩失衡 → `TORQUE_TOPPLED` |

---

## 4. 典型场景怎么跑

### 场景 A：一键校验/安装无头 MuJoCo 物理环境（纯 CPU，零 GPU 占用）

```bash
bash scripts/env/setup_mujoco_env.sh
```

### 场景 B：合成同源配对的 `free_cot` / `sim_cot` 慢思考 SFT 样本与 RLVR 任务清单

```bash
python3 tools/data/synthesize_bimanual_causal_traces.py \
  --out-dir /tmp/bimanual_causal_data \
  --episodes-per-scenario 25 \
  --cot-style both
```
产出：
- `sft_free_cot.jsonl` & `sft_sim_cot.jsonl`（及合并/默认 `sft_chat.jsonl`）：严格同场景、同目标动作链的自由自然 CoT 与内嵌 `<sim>` 探针 CoT 对照训练集，直通 `chat_files` SFT 混训；
- `rlvr_manifest.jsonl`：零渲染在线 RLVR 任务清单；
- `world_state_records.jsonl`：带 `fork_group_id` 的同图异动 `world_state_v1` 记录（可与真机标注合流喂给 `compile_slow_sft_jsonl.py` 或 `wmllm.eval state-predict`）。

### 场景 C：启动零渲染在线 RLVR（支持路线一自由 CoT 纯结果 RL 与路线三 `<sim>` 双重因果 RL）

```bash
# 1) 路线一：自由自然 <think> + 纯 ee_delta 长动作链物理达成直接 RL（outcome_only，零 <sim> 标签束缚）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B \
  --WM_TASK_MANIFEST=/tmp/bimanual_causal_data/rlvr_manifest.jsonl

# 2) 路线三：轻量单轮 GRPO 因果内化 RLVR（ms-swift 后端，WmCausalTraceORM 同步校验 <sim> 探针 + ee_delta 物理达成）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B \
  --WM_TASK_MANIFEST=/tmp/bimanual_causal_data/rlvr_manifest.jsonl

# 3) 路线三：大规模异步因果 RLVR（AReaL + SGLang 后端，BimanualCausalTraceVerifier 产出 1e-5 对齐奖励）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/bimanual_causal_areal_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B \
  --WM_TASK_MANIFEST=/tmp/bimanual_causal_data/rlvr_manifest.jsonl
```
