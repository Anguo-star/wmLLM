# 无头物理仿真生产就绪度、精度边界、构建方法论与新任务/新数据准入交付报告

> [!IMPORTANT]
> **联合核验与交付结论（Antigravity × Codex `gpt-6.3-astra` `reasoning_effort="xhigh"` 4 轮实测共识签收：`JOINT CONSENSUS SIGN-OFF: PASS`，签收单详见 [`experiments/codex_63_astra_xhigh_production_signoff.md`](experiments/codex_63_astra_xhigh_production_signoff.md)）**
> 1. **能否直接作为仿真模拟、CoT 构建及 RL 训练环境？** —— **可以，已达到直接上卡开训的生产成品状态**。我们与 `gpt-6.3-astra` (`xhigh`) 经过多轮联合交叉实测与方案博弈，定位并彻底根除了首版环境与数据中的 **6 项深层隐患**（控制器前缀非不变性、Causal RLVR 奖励倒挂、慢思考 System Prompt 自相矛盾、`num_loss` 误监督 `<think>` 数字、`np.float64` 文本污染、把手状态矛盾与反事实提前抓空错位），全量重新合成了零污染便携版 **`bimanual_causal_v2`**（800 训练场景 + 200 盲测验证场景，全部 6 套生产级 SFT 与 RL 训练配置已直接指向 `bimanual_causal_v2` 并通过 `--dry-run` 校验）。
> 2. **准确性是否足够？** —— **运动学、6-DoF 轨迹回放与四相机投影达到亚毫米 / 亚度 / 像素级精确；接触物理采用诚实标定的接触门控辅助刚体动力学（`physics_profile="assisted_v1"`）**，足以高质量支撑多阶段双臂规划、反事实因果 CoT 构建与任务级 RLVR，同时明确划定了不适用精细力控/柔性体的物理边界。
> 3. **方法论是否沉淀、换新数据/新任务能否准确复现？** —— **已沉淀为四段式声明 YAML + 五道自动化准入门禁 CLI**（[`tools/sim/headless_onboarding.py`](../tools/sim/headless_onboarding.py) + [`docs/headless_onboarding.md`](../docs/headless_onboarding.md)），并在 **① 全新第 5 双臂任务 `dual_bin_sort`** 与 **② 真机 FineART LeRobot Parquet 轨迹 `ep08691`** 上双双通过全部 5 道门禁实证。

---

## 一、四问四答：核心结论与工程实证总览

### 1. 当前无头仿真环境能否直接用于仿真模拟、CoT 构建与 RL 训练？
**结论：完全可以，且已完成从“原型跑通”到“生产级防刷分、防污染成品”的闭环加固。**

在与 Codex `gpt-6.3-astra` (`xhigh`) 联合开展对抗性实测时，我们拒绝表面审计，直接针对物理引擎、已落盘数据集与训练器逐项写实验脚本排查，共同发现并彻底修复了 **6 项若直接上卡训练必然踩坑的 P0 隐患**：

| 编号 | 联合排查发现的真实隐患 | 根因定位 | 已落地的工程根治方案 | 复核结果 |
| --- | --- | --- | --- | --- |
| **P0-1** | 旧版 `bimanual_causal_v1` 中 `600/6800` 训练行出现 `np.float64(...)` 字符串，且把 IK 未收敛误写成半径超界 | `engine.py` 直接格式化 NumPy 标量；半径与 IK 残差分支合并报错 | 强制转原生 Python `float`，拆分工作区半径越界与 IK 残差报错，并在合成器加入 `zero_numpy_scalar_leak` 硬断言 | `bimanual_causal_v2` 全量 **`0` 泄漏** |
| **P0-2** | `hold_and_pull` 中 `WorldState.held_by["right"] == "drawer_handle"`，但物体列表里 `drawer_handle.held_by == "none"`，把手 Y 坐标偏差 `2.7 cm` | 把手坐标由柜体公式近似推算而非读取 MuJoCo 实时几何体，且归属字段未双向同步 | 直接读取实时 `geom_drawer_handle_bar` 世界坐标，统一由 `self._held` 派生双向一致的 `held_by / grasp_part / carrying` | 全种子 **100% 自洽** |
| **P0-3** | 反事实阶段错位：部分种子在 `cf_insert_tip_blocked_at_socket` 第 2 步换手时提前 `MISSED_GRASP`，未走到第 3 步插槽阻挡 | 换手俯仰与夹持部位偏移导致双指未稳定夹住待插端；合成器仅检查终局失败未校验首步失败码 | 建立 3D 准静态对中夹持与 6-DoF 俯仰避障，新增 `intended_failure_matched`（首步失败码严格等于预期失败码）硬门禁 | 5 场景 **`375 / 375`** 反事实精准命中预期阶段 |
| **P0-4** | 控制器破坏**前缀不变性**与**分块不变性**：末尾追加一步 `rotate` 会改变前序步 IK 模式导致轨迹失败 | `execute_ee_delta_batch` 预扫整批动作决定是否开启 6-DoF IK，且跨批次未保持命令参考态 | 默认锁定不可变 `controller_mode="pose_6dof"`（显式兼容 `xyz_nullspace` 并拒绝 `rotate`），持久化 `_commanded_arms` 并纳入 `snapshot/restore`，刚体随动升级为夹爪局部 SE(3) | **前缀不变性与分块不变性 100% 通过** |
| **P0-5** | Causal RLVR 奖励倒挂与崩溃风险：① 6 步半截失败动作+抄袭探针得 `0.5965` > 无探针完整成功 `0.45`；② 空字典 `{}` 骗取 grounding 分；③ 非法坐标抛未捕获异常打崩 ORM | 过程分与结果分线性相加无层级隔离；探针未核验实际执行轨迹里程碑；ORM 缺少单样本解析兜底 | 重构为**成功优先奖励层级（Success-First Hierarchy）**：格式错 `[-0.50,-0.25]` < 执行/碰撞错 `-0.20` < 失败 `[0.00,0.45]` < 成功 `[0.50,1.00]`（无探针成功 `0.60`，完整接地 `<sim>` 成功 `0.95~1.00`），要求目标物体坐标+状态接地并与实际执行轨迹对齐 | 刷分策略全面压制，畸形输出 **0 崩溃** |
| **P0-6** | SFT / RL 训练衔接冲突：① `SLOW` 模式 System Prompt 残留 `"without reasoning text"`；② `num_loss` 把 `<think>` 内推演坐标当动作数字监督；③ 绝对图片路径不可迁移 | `FineARTEeDeltaProtocol.render_system` 未按思考模式替换头句；`action_numbers` 全文正则扫描 | `SLOW/SLOW_FREE` 渲染为 `"After closing </think>, return one JSON object."`（`FAST` 保持逐字节不变）；`action_numbers` 严格仅在 `</think>` 之后提取动作数字；数据集全面改为便携相对路径 `frames/...` | `Qwen3.5-9B` Tokenizer + `NumberTargets` 实测通过 |

---

### 2. 无头仿真的准确性是否足够？（诚实物理边界表）

我们与 `gpt-6.3-astra` 达成一致：**绝不把接触门控辅助刚体物理吹嘘成全自由度摩擦锥力闭合物理，也绝不低估其在运动学几何与任务级因果规划上的高精度价值**。引擎现已显式标记 `controller_mode="pose_6dof"` 与 `physics_profile="assisted_v1"`：

| 评估维度 | 实测精度指标 | 能否支撑 CoT & RL？ | 诚实物理边界说明 |
| --- | --- | --- | --- |
| **双臂 14-DoF 正/逆运动学** | 独立纯 Python URDF FK vs MuJoCo FK 最大偏差 **`< 0.01 mm / < 0.01°`** | **完全足够（亚毫米级）** | 直接加载真机 `trossen_dual_arm_SA.urdf`（SHA256 锁定），无任何连杆近似 |
| **真机 6-DoF `ee_delta` 开环回放** | 跨 200 条真机轨迹（400 臂端点）位置 `median 0.025 mm`（`p95 0.151 mm`），姿态 `p95 0.049°`；`ep08691` 19 步连续开环航点回放 `p95 = 0.371 mm / 0.136°`，分块不变性偏差 `0.000000 mm` | **完全足够（亚毫米级航点几何 + 近似固定步长时序）** | 动作空间 `cm / deg / mm` 与真机 SFT 协议 0 字节差异；每航点按固定 `140 ticks (0.28 s)` 伺服步进（`ep08691` 实录 `6.033 s`，运动学/带物体仿真回放 `5.32~5.51 s`），属于精确航点回放 + 近似时序包络 |
| **四路相机几何（3D→2D）** | 四视角 `640×360` 渲染，3D 物体中心投影与渲染分割掩码质心残差 **`0.41 ~ 5.35 px`**（`cam_high` 仅 `0.41 ~ 1.06 px`） | **完全足够（空间几何对齐）** | 保证多视角遮挡关系、左右腕部局部视野与手眼方位完全一致；照片级背景纹理泛化由真机数据混训承担 |
| **接触门控与双臂因果动力学（`assisted_v1`）** | 5 大场景 × 25 种子：正例 6-DoF `125/125`、检查点 `125/125`、扰动恢复 `125/125`、反事实归因 `375/375` | **对任务级 CoT & RLVR 完全足够** | **真实窄相门控**：抓取要求双指同时接触（`con.dist <= 0`）且法向反向向内（`dot(nL, nR) <= -0.35`）；扶稳/推障要求真实接触；夹持后在夹爪局部 SE(3) 下随动并检测双臂过拉掉落、偏心重力矩倾覆、未扶稳滑移。<br>**不适用边界**：不用于训练纯摩擦系数滑移控制、亚毫米紧公差轴孔柔顺力控、指内滚动或柔性织物/液体操作。 |

---

### 3. 构造无头仿真的方法论是否已沉淀？

已沉淀为**“四段式声明 YAML + 可插拔任务注册表 + 五道自动化准入门禁 CLI”**的标准化工程体系：
- **核心引擎与五门禁校验器**：[`wmllm/env/bimanual_code/onboarding.py`](../wmllm/env/bimanual_code/onboarding.py)
- **统一命令行工具**：[`tools/sim/headless_onboarding.py`](../tools/sim/headless_onboarding.py)（支持 `build` 与 `verify --spec ... --gates all`）
- **完整 SOP 方法论文档**：[`docs/headless_onboarding.md`](../docs/headless_onboarding.md)
- **引擎物理边界文档**：[`wmllm/env/bimanual_code/README.md`](../wmllm/env/bimanual_code/README.md)

五道门禁将所有隐性工程假设显式化、自动化：
1. **Gate 1（资产锁与数据完整性）**：URDF/内参 SHA256、14-DoF 量程、Train/Val 零重叠、相对图片路径存在性、`0` NumPy 标量文本泄漏；
2. **Gate 2（运动学、时序回放与不变性）**：独立 URDF FK 对齐、6-DoF 轨迹回放残差、**前缀不变性**、**分块执行不变性**；
3. **Gate 3（观测几何与四相机重投影）**：四视角过曝/黑洞检测、物体分割可见性、3D→2D 针孔重投影像素误差；
4. **Gate 4（动力学因果、反事实归因与确定性）**：正例 `100%`、负控制（`all_wait` / 半程截断 / 反事实）`0%`、反事实首步失败码 `100%` 匹配、快照恢复比特级确定性；
5. **Gate 5（SFT 编码、`num_loss` 与 RL 防刷分集成）**：真实 `Qwen3.5-9B` Tokenizer 长度校验、`action_numbers` 严格仅提取 `</think>` 后数字、成功优先奖励排序、畸形 `<sim>` 容错与生产 YAML `--dry-run` 校验。

---

### 4. 换个新数据及新任务，能否依然准确构建无头仿真基础？

为证明方法论不是“只适配原 4 个场景的硬编码”，我们直接用同一套四段式 YAML 与五门禁 CLI 完成了两项跨任务/跨数据源实证：

| 验证实例 | 声明式配置文件 | 类型 | 关键实测结果 | 五门禁报告与结论 |
| --- | --- | --- | --- | --- |
| **实例 1：标准 4 场景生产库**<br>`bimanual_causal_v2` | [`configs/headless/fineart_bimanual_v2.yaml`](../configs/headless/fineart_bimanual_v2.yaml) | 4 大双臂刚体/铰接体场景（`800` 训练场景 + `200` 验证场景 + 6 套生产 YAML） | 独立 FK `0.0 mm`、前缀/分块不变、重投影 `≤ 3.40 px`、全量 `6,000/6,000` 物理回放与反事实归因 `100%`、6 套 SFT/RL 配置 `--dry-run` 全通 | **5 / 5 Gates PASS**<br>([`onboarding_gates_fineart_bimanual_v2.json`](experiments/onboarding_gates_fineart_bimanual_v2.json)) |
| **实例 2：全新第 5 双臂任务**<br>`dual_bin_sort` | [`configs/headless/dual_bin_sort.yaml`](../configs/headless/dual_bin_sort.yaml) | 双臂并行抓起蓝/橙积木并分别投入对应色箱（通过 `register_scenario_adapter` 插件化接入） | 一键 `build` 生成配对 Free-CoT / Sim-CoT / RLVR 数据；重投影 `≤ 4.73 px`、正例/扰动重规划 `8/8`、3 类反事实归因 `24/24` | **5 / 5 Gates PASS**<br>([`onboarding_gates_dual_bin_sort.json`](experiments/onboarding_gates_dual_bin_sort.json)) |
| **实例 3：真机 LeRobot Parquet 轨迹**<br>FineART `ep08691` | [`configs/headless/fineart_real_ep08691_replay.yaml`](../configs/headless/fineart_real_ep08691_replay.yaml) | 直接读取真机 `file-044.parquet`（`f0443→f0624` 保留夹爪闭合/释放拐点帧）+ `-4.6 cm` 真实桌高 + 动态黄积木与分拣盒 | 首帧同步一次 14-DoF 关节后 19 步开环 6-DoF `ee_delta` 连续夹起黄积木并落入右侧收纳盒（`p95 = 0.371 mm / 0.136°`，分块偏差 `0.0 mm`）；空等/半程截断/空中提前松爪三项负控制全部 `0%` 假阳性 | **5 / 5 Gates PASS**<br>([`onboarding_gates_real_ep08691.json`](experiments/onboarding_gates_real_ep08691.json)) |

---

## 二、成品交付清单与一键开训命令（随时可上卡启动）

> 按您的要求，当前**未占用任何 GPU 启动实际训练**（全程 `CUDA_VISIBLE_DEVICES=""` 完成合成与核验），所有数据、软链与 6 套生产级 YAML 均已就绪，您确认后即可直接运行以下任一命令开训：

### 1. 已就绪的数据集产物
- **规范主路径**：`${DATA_DIR}/processed/llm_wm/bimanual_causal_v2/{train,val}`（`800` 训练场景 / `200` 盲测验证场景，便携相对路径 `frames/...`，零 `np.float64` 污染，6-DoF `rotate+move+grip` 全量 `6,000/6,000` 物理回放与反事实阶段归因 100% 校验通过）
- **版本隔离说明**：全部 6 套生产级 SFT 与 RL 训练配置均直接绑定 `bimanual_causal_v2` 并开启 `production_strict: true`（旧版 `bimanual_causal_v1` 保留于共享盘只读归档，不混入任何 v2 训练流水线）
- **核心文件分工**：
  - `sft_action_free_cot.jsonl` / `sft_action_sim_cot.jsonl`：**纯动作策略配对 SFT 数据**（生产 SFT 配置默认指向，100% 聚焦动作与思维链，无辅助 `PREDICT` 干扰）；
  - `sft_free_cot.jsonl` / `sft_sim_cot.jsonl`：按 `25%` 概率整组抽样 4 分支反事实分叉组（约占最终多任务行数的 `30%`）的多任务 SFT 数据；
  - `sft_predict.jsonl` / `world_state_records.jsonl`：全量同图异动反事实分支预测评测集；
  - `rlvr_manifest.jsonl`：供 `ms-swift` GRPO 与 `AReaL-v2` 直接消费的零渲染在线物理 RLVR 任务清单。

### 2. 生产级 CoT SFT 启动命令（Qwen3.5-9B · FSDP2 · BF16）
```bash
# 方案 A 基线：自然语言因果慢思考 SFT（Free-CoT -> 6-DoF ee_delta）
bash scripts/train/run_sft.sh \
  --TRAIN_CONFIG=configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_free_cot.yaml

# 方案 B 实验组：内嵌 <sim> 探针因果慢思考 SFT（Sim-CoT -> 6-DoF ee_delta）
bash scripts/train/run_sft.sh \
  --TRAIN_CONFIG=configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_sim_cot.yaml
```
*(注：两套配置均已修复 `action_numbers` 仅监督 `</think>` 之后数字；如需开启动作数值辅助损失，直接取消 YAML 顶部 `loss: [{type: num_loss, weight: 0.2}]` 注释即可。)*

### 3. 生产级在线物理 RLVR 启动命令（支持 `ms-swift` GRPO 与 `AReaL-v2` 双后端）
```bash
# [轻量无 Ray 推荐] 路线一：Direct Free-CoT GRPO（纯物理任务达成度奖励 wmllm_bimanual_exec）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/bimanual_direct_swift_grpo.yaml

# [轻量无 Ray 推荐] 路线三：Sim-Anchored Causal GRPO（成功优先层级 + <sim> 探针物理核验 wmllm_causal_trace）
bash scripts/train/run_rl.sh \
  --RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo.yaml

# [大规模异步 SGLang + FSDP] 路线一 / 路线三 AReaL-v2 生产配置
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_direct_areal.yaml
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_causal_areal.yaml
```
*(若在 SFT 产出 HuggingFace checkpoint 后接力做 RL 热启动，仅需追加 `--MODEL_DIR=/path/to/sft_hf_ckpt`。)*

### 4. 新任务 / 新数据五门禁一键复验命令
```bash
python3 tools/sim/headless_onboarding.py verify --spec configs/headless/fineart_bimanual_v2.yaml --gates all
python3 tools/sim/headless_onboarding.py verify --spec configs/headless/dual_bin_sort.yaml --gates all
python3 tools/sim/headless_onboarding.py verify --spec configs/headless/fineart_real_ep08691_replay.yaml --gates all
```
