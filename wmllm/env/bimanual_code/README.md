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
| [`engine.py`](engine.py) | **无头 Trossen 6-DoF + 接触门控辅助刚体物理内核**（`controller_mode="pose_6dof"`, `physics_profile="assisted_v1"`）：加载真机 URDF（含关节重力补偿 `qfrc_bias`）与四相机标定，支持前缀/分块严格不变的 `1..24` 步 6-DoF `ee_delta` 连续执行与按需 `OSMesa` 渲染。 |
| [`scenarios.py`](scenarios.py) | **可插拔双臂反事实场景注册表**：内置 4 大标准基准场景 + 扩展第 5 场景 `dual_bin_sort`，并暴露 `register_scenario_adapter` 供新任务无侵入扩展。 |
| [`onboarding.py`](onboarding.py) | **声明式无头仿真接入与五道自动化准入门禁**：统一解析 `dataset / robot / scene / task` 四段式 YAML，自动执行资产锁校验、运动学/前缀分块不变性、四相机 3D→2D 重投影、正负反事实动力学与训练/RL 集成五道门禁。 |
| [`worker.py`](worker.py) | **隔离子进程 JSON-RPC 服务端**：运行在 `$WM_RUNTIME/envs/fineart-mujoco-py310` 中，提供标准 `reset/step/snapshot/restore` 以及单次物理执行的 `eval_response`。 |
| [`env.py`](env.py) | **主进程轻量桥接器**：纯标准库实现（主训练/评测环境零 `mujoco` 包依赖），通过 `create_env("bimanual_code")` 自动拉起隔离 Worker。 |

> 配套协议与奖励层：接地双臂原语与 `ee_delta` 编译器位于 [`wmllm/api/causal.py`](../../api/causal.py)，解耦双重因果奖励位于 [`wmllm/reward/causal_trace.py`](../../reward/causal_trace.py)。

---

## 3. 五类双臂操作任务

所有技能原语均通过**工作台可观测坐标 `pos_cm` + 可供性部位 `part`** 寻址（零特权 `obj_id` 泄露）：

| 基准场景 | 核心双臂物理机制 | 自动构造的反事实失败分支（物理失败码） |
| --- | --- | --- |
| **`handover_reorient`**<br>跨区换手与朝向重整 | `blue_rod` 位于左极限区（`far_left`），`target_socket` 在右极限区（`far_right`），需中央换手并留空 `insert_tip` | • 右臂强行跨中线直抓 → `IK_UNREACHABLE`<br>• 左臂不换手直接跨区插装 → `IK_UNREACHABLE`<br>• 首步误抓零件待插端（`insert_tip`）导致第 3 步插槽卡死 → `AFFORDANCE_BLOCKED` |
| **`hold_and_pull`**<br>单手按压扶稳 + 单手拉抽屉 | 轻质抽屉柜 `drawer_box` 静摩擦小于导轨阻力，必须左臂与右臂**并行**（`simultaneous`）按住柜顶并拉把手 | • 省掉左臂 `hold_stabilize` 直接拉抽屉 → 柜体整体前滑 `BASE_SLIPPED`<br>• 先按压再松手串行拉抽屉（未保持同步扶稳） → `BASE_SLIPPED`<br>• 左臂跨过中线去拉右侧死角把手 → `IK_UNREACHABLE` |
| **`obstacle_deconfliction`**<br>障碍腾挪与中线防撞排序 | 中央 `yellow_tray` 被 `red_obstacle` 占据，需先由右臂推离清障再由左臂放入 `green_cube` | • 不清障直接把 `green_cube` 放入目标托盘 → `TARGET_ZONE_OCCUPIED`<br>• 左右臂在中线同时执行推障与放块近距合拢 → `ARM_ARM_COLLISION`<br>• 推障位移过小未腾出目标托盘 → `TARGET_ZONE_OCCUPIED` |
| **`simultaneous_lift`**<br>宽横梁双臂同步平衡抬升 | 38 cm 宽重横梁 `balance_beam` 跨越双臂工作区，单手或非对称抓点均会因重力矩失衡倾覆 | • 左臂单手抓左端抬升 → `TORQUE_TOPPLED`<br>• 右臂单手抓右端抬升 → `TORQUE_TOPPLED`<br>• 双臂抓点不对称（中心 + 右端）导致力矩失衡 → `TORQUE_TOPPLED` |
| **`dual_bin_sort`**<br>双臂并行分拣入箱（扩展任务） | 左右臂并行抓起 `blue_cube` 与 `orange_cube` 并分别投入对应颜色收纳盒 | • 右臂越界跨投左极限收纳盒 → `IK_UNREACHABLE`<br>• 视觉坐标偏移抓空 → `MISSED_GRASP`<br>• 未抓取直接空手投放 → `NOT_HOLDING` |

---

## 3.5 物理保真度与精度边界声明（`physics_profile="assisted_v1"`）

这里记录程序化任务的检查范围。真机黄块回放使用 `assisted_v2`，见[带物体复验](../../../docs/assets/archive/real2sim_stability.html)。

- **运动学和空场景检查**　下列误差只描述对应测试，不能外推到真实抓取、滑落或相机标定。
  - 14-DoF Trossen 双臂正/逆运动学（独立 URDF FK 与 MuJoCo 误差 `< 0.01 mm / 0.01°`）；
  - 真机 FineART 6-DoF `ee_delta` 轨迹航点开环回放跟踪（跨 200 条真机片段航点位置误差 `median 0.025 mm / p95 0.15 mm`，姿态误差 `p95 0.05°`；每航点采用固定物理步进 `140 ticks = 0.28 s` 的近似时序包络，例如 `ep08691` 实录 `6.03 s` vs 仿真 `5.32~5.51 s`）；
  - 严格前缀不变性（`exec(steps[:k])` 不受后续步是否存在 `rotate` 影响）与分块执行不变性（`exec(A+B) == exec(A); exec(B)`）；
  - 四路 D405 相机标定内外参 3D→2D 重投影几何与重力自由沉降/碰撞窄相检测。
- **接触门控辅助物理近似项（适用于离散技能规划、因果 CoT 构建与任务级 RLVR，不适用于精细力控/滑移伺服）**：
  - **闭合抓取与 SE(3) 协同搬运**：抓取触发要求真实的 MuJoCo 双指窄相接触且法向相对向内（`con.dist <= 0` 且 `dot(n_L, n_R) <= -0.35`）；一旦满足双指夹持门控，被抓刚体在夹爪局部 SE(3) 坐标系下协同随动（包含手腕旋转、双臂拉伸脱落检测与偏心重力矩倾覆判定），而非纯摩擦锥力闭合；
  - **平面清障与扶稳拉抽屉**：必须先产生物理窄相接触才触发障碍推移或 `+22~36 N` 法向按压防滑耦合。
  - **不适用边界**：不用于评估亚毫米插孔柔顺力控、连续手指内滚动（in-hand rolling）、柔性织物/流体或摩擦系数敏感的临界滑移策略。

新任务的接入步骤、五项检查和精度限制见[无头仿真接入与验收](../../../docs/simulation.html#onboarding)。

---

## 4. 典型场景怎么跑

### 场景 A：一键校验/安装无头 MuJoCo 物理环境（纯 CPU，零 GPU 占用）

```bash
bash scripts/env/setup_mujoco_env.sh
```

### 场景 B · 生成四类任务的配对示范 `bimanual_causal_v2`

```bash
python3 tools/data/synthesize_bimanual_causal_traces.py \
  --out-dir ${DATA_DIR}/processed/llm_wm/bimanual_causal_v2/train \
  --episodes-per-scenario 200 --seed 42 --cot-style both --predict-ratio 0.25 --workers 16
```
产出（默认采用便携相对图像路径 `frames/...`）：
- `sft_action_free_cot.jsonl` & `sft_action_sim_cot.jsonl`：**纯动作策略配对 SFT 数据**（不含辅助 `PREDICT` 样本，生产 SFT 配方默认使用）；
- `sft_free_cot.jsonl` & `sft_sim_cot.jsonl`（及 `sft_chat.jsonl`、`sft_predict.jsonl`）：含反事实结果预测的多任务 SFT/评测数据；
- `rlvr_manifest.jsonl`：旧版起点，用于重建和排查重复布局。
- `world_state_records.jsonl`：带 `fork_group_id` 的同图异动 `world_state_v1` 记录。

### 场景 C · 启动 CoT SFT 和在线 RLVR

SFT 沿用上面的示范。RL 新批次用 `WM_TASK_MANIFEST` 和 `WM_VALID_TASK_MANIFEST` 分别指定训练和验证清单，测试集单独保留。见[起点与评测](../../../docs/rl.html#rl-data)。

```bash
# 1) Free-CoT / Sim-CoT 生产级全参 SFT（Qwen3.5-9B · FSDP2 · BF16）
bash scripts/train/run_sft.sh --TRAIN_CONFIG=configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_free_cot.yaml
bash scripts/train/run_sft.sh --TRAIN_CONFIG=configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_sim_cot.yaml

# 2) Direct Free-CoT RLVR（纯物理任务成败奖励，支持 ms-swift GRPO 与 AReaL 双后端）
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_direct_swift_grpo.yaml
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_direct_areal.yaml

# 3) Sim-Anchored Causal RLVR（成功优先奖励层级 + <sim> 探针物理核验，支持 ms-swift GRPO 与 AReaL）
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo.yaml
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_causal_areal.yaml

# 4) 新任务 / 新真机数据集接入五门禁一键校验
python3 tools/sim/headless_onboarding.py verify --spec configs/headless/fineart_bimanual_v2.yaml --gates all
python3 tools/sim/headless_onboarding.py verify --spec configs/headless/dual_bin_sort.yaml --gates all
python3 tools/sim/headless_onboarding.py verify --spec configs/headless/fineart_real_ep08691_replay.yaml --gates all
```
