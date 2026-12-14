# 无头物理仿真构建与新数据/新任务准入方法论（Headless Sim Onboarding SOP）

> **真机回放请先看 [Real2Sim 入口与离线环境包](../examples/real2sim/README.md)。** 原有五项检查用于验证工程链路。空场景误差、仿真内投影误差不能证明真机精度。第 8691 段已通过单例带物体回放，夹爪和视觉仍有偏差，详见[交互示例](../reports/real2sim_ep08691.html)和[配对实测](../reports/real2sim_ep08691_audit.md)。

本文档沉淀 `wmLLM` 从**真机离线数据（LeRobot Parquet / FineART）或新操控任务定义**构建同构无头 MuJoCo 仿真底座（用于 **反事实 CoT 造数** 与 **在线 RLVR 训练**）的标准化工程方法论、四段式声明配置与五道自动化验收门禁。

---

## 1. 核心架构分层：什么必须 1:1 精确，什么采用接触门控辅助物理

构建面向 VLM 慢思考（CoT）与强化学习（RLVR）的无头仿真环境时，切忌把“背景视觉照片级还原”与“决策因果/运动学同构”混为一谈。`wmLLM` 将无头仿真划分为严格解耦的四层：

```mermaid
flowchart LR
    A["Layer 1: 资产与协议锁<br/>URDF SHA256 · 14-DoF 关节映射<br/>cm/deg/mm 动作协议 0 字节偏差"] --> B["Layer 2: 6-DoF 控制器与不变性<br/>pose_6dof SE(3) IK · 持久化命令态<br/>严格前缀不变性 & 分块执行不变性"]
    B --> C["Layer 3: 四相机几何与稀疏渲染<br/>标定内外参 3D->2D 重投影对齐<br/>仅在 t=0 / 检查点 / 扰动点渲染"]
    C --> D["Layer 4: 接触门控因果与训练闭环<br/>双指反向法向夹持 + 局部 SE(3) 搬运<br/>成功优先奖励层级 + 五门禁自动签收"]
```

### 物理边界诚实分级（`physics_profile="assisted_v1"`）
| 维度 | 精度等级 | 实测标定指标 | 适用任务 / 不适用边界 |
| --- | --- | --- | --- |
| **双臂正运动学 & 6-DoF 轨迹跟踪** | 亚毫米 / 亚度级精确 | 独立 FK 残差 `< 0.01 mm`；真机 6-DoF 回放 `p95 = 0.15 mm / 0.05°` | **适用**：动作坐标直接迁移真机、`num_loss` 数值监督、多步 `ee_delta` 几何推理 |
| **四路相机 3D→2D 投影几何** | 像素级几何精确 | 3D 刚体中心→渲染分割质心重投影残差 `< 5 px`（门禁 `< 14 px`） | **适用**：空间方位推理、跨视角防遮挡；**非目标**：照片级杂物纹理重建（真机视觉由混合 SFT 负责） |
| **接触门控刚体交互（`assisted_v1`）** | 因果级可靠近似 | 双指窄相接触 `dist <= 0` + 反向向内法向 `dot(nL, nR) <= -0.35` + 夹爪局部 SE(3) 协同搬运 | **适用**：长程双臂换手、扶稳拉抽屉、清障排序、力矩失衡反事实 CoT 与任务级 RLVR<br>**不适用**：毫米级紧公差轴孔柔顺力控、指内连续滚动、柔性体/流体或临界摩擦滑移策略 |

---

## 2. 四段式声明接入配置（`configs/headless/*.yaml`）

任何新数据集或新任务均通过统一的 `dataset / robot / scene / task` 四段式 YAML 描述，无需复制修改训练器或 RPC 框架：

1. **`dataset`（数据源与导出规格）**：
   - `mode: procedural_bimanual`（程序化双臂场景合成，指定 `train_episodes_per_task`、`val_episodes_per_task`、隔离种子段 `train_seed_offset / val_seed_offset` 与 `predict_ratio`）；
   - 或 `mode: real_lerobot_replay`（直接指向真机 LeRobot `.parquet` 分片、`episode_index`、`frame_start..frame_end` 及 `system_prompt_file`）。
2. **`robot`（本体资产锁与控制器配置）**：
   - 锁定 `urdf_path` + `urdf_sha256`、`intrinsics_path` + `intrinsics_sha256`、`geometry_lock_path`；
   - 显式声明 `controller_mode: pose_6dof`、`physics_profile: assisted_v1`、`dof: 14`、`gripper_range_mm: [0.0, 44.0]`。
3. **`scene`（工作台与交互物体）**：
   - 声明真实桌面高度 `table_z_m`（如真机桦木工作台 `-0.046 m`）、相机列表与分辨率 `[640, 360]`；
   - 对真机回放场景，仅需填入**与夹爪发生物理交互的任务物体**（如 `yellow_cube` 与 `right_bin`），无需重建背景无关杂物。
4. **`task`（任务目标、反事实分支与关联训练配方）**：
   - 指定注册场景列表 `scenarios`（通过 [`scenarios.py`](../wmllm/env/bimanual_code/scenarios.py) 的 `register_scenario_adapter` 插拔扩展）或声明式物理成功谓词 `goal: {type: object_in_socket, object: ..., socket: ...}`；
   - 可选绑定 `training_configs` 以便门禁 5 自动校验 SFT/RL 启动配方。

已随仓沉淀的 3 个标准示例：
- [`configs/headless/fineart_bimanual_v2.yaml`](../configs/headless/fineart_bimanual_v2.yaml)：4 大核心双臂基准场景 + 6 套生产级 SFT/RL 配方全量校验；
- [`configs/headless/dual_bin_sort.yaml`](../configs/headless/dual_bin_sort.yaml)：全新扩展第 5 双臂任务（双臂并行分拣入箱）接入示例；
- [`configs/headless/fineart_real_ep08691_replay.yaml`](../configs/headless/fineart_real_ep08691_replay.yaml)：真机 FineART LeRobot Parquet（`ep08691` `f0443→f0624`）开环 6-DoF + 动态黄积木抓放孪生接入示例。

---

## 3. 五道自动化准入门禁（5 Automated Readiness Gates）

任何新任务或新数据集在投喂 SFT / RL 训练前，**必须 100% 通过以下五道自动化门禁**（由 [`wmllm/env/bimanual_code/onboarding.py`](../wmllm/env/bimanual_code/onboarding.py) 与 [`tools/sim/headless_onboarding.py`](../tools/sim/headless_onboarding.py) 执行）：

| 门禁 | 校验核心内容 | 硬性通过阈值 | 防御的历史真实缺陷 |
| --- | --- | --- | --- |
| **Gate 1**<br>资产锁与数据完整性 | URDF/相机内参 SHA256、14-DoF 关节与 `[0,44] mm` 量程、Train/Val 零种子重叠、相对图片路径可解析、零 `np.float64(...)` 字符串泄露 | SHA256 100% 匹配、`overlap == 0`、`numpy_leaks == 0` | 防止 `np.float64(...)` 污染 CoT 文本、绝对路径跨目录失效、训练/验证集串种 |
| **Gate 2**<br>运动学、时序回放与不变性 | 独立纯 Python URDF FK vs MuJoCo FK、真机 6-DoF 轨迹开环误差、**前缀不变性**（末尾追加 `rotate` 不改变前序步）、**分块执行不变性**（`exec(A+B) == exec(A); exec(B)`） | 独立 FK `< 0.05 mm / 0.05°`；真机回放 `p95 < 2.0 mm / 1.5°`；前缀与分块零偏差 | 防止控制器偷看整批 `rotate` 破坏马尔可夫前缀一致性、防止分轮次推理出现伺服累积漂移 |
| **Gate 3**<br>观测几何与四相机重投影 | `640×360` 四路相机无过曝/黑洞、目标物体分割可见、3D 世界坐标按相机内外参投影回 2D 像素与渲染分割质心对齐 | 过曝 `< 0.5%`、黑洞 `< 5.0%`、3D→2D 重投影残差 `< 14 px` | 防止相机四元数光轴翻转、视场裁切或渲染器回退纯黑画面 |
| **Gate 4**<br>接触因果、反事实归因与确定性 | 6-DoF 正例与扰动重规划 `100%` 物理达成；`all_wait` / 截断半程 / 反事实分支 `0%` 假阳性；反事实首步失败码 `100%` 命中预期阶段；快照恢复比特级确定性 | 正例 `100%`、负例 `0%`、`intended_failure_matched == 100%`、`ws_run1 == ws_run2` | 防止反事实在换手阶段提前抓空却误标插槽阻挡、防止 `held_by` 与物体锚点归属自相矛盾 |
| **Gate 5**<br>SFT 编码、`num_loss` 与 RL 防刷分 | 真实 `Qwen3.5-9B` Tokenizer 长度预算、`action_numbers` 严格仅监督 `</think>` 之后数字、畸形 `<sim>` 异常兜底、**成功优先奖励排序**与生产 YAML `--dry-run` | token `<= 2048`、`think` 内数字 `0` 误纳入、`grounded_sim > probe_free (0.60) > partial_fail (<=0.45) > oob (-0.20) > format` | 防止 `<think>` 内坐标被 `num_loss` 错训、防止“半截失败动作 + 抄袭 `<sim>` 探针”反超真实任务成功、防止非法坐标打崩 GRPO 进程 |

---

## 4. 新任务 / 新真机数据集接入 4 步实操 SOP

### 场景一：接入一个全新的双臂仿真任务（以 `dual_bin_sort` 为例）
1. **注册场景适配器**：在 [`wmllm/env/bimanual_code/scenarios.py`](../wmllm/env/bimanual_code/scenarios.py)（或独立插件模块）实现 `build_fn / eval_fn / recovery_fn` 并调用 `register_scenario_adapter(ScenarioAdapter(...))`。
2. **编写四段式 YAML**：复制 [`configs/headless/dual_bin_sort.yaml`](../configs/headless/dual_bin_sort.yaml)，填写 `dataset / robot / scene / task`。
3. **一键合成配对数据**：
   ```bash
   python3 tools/sim/headless_onboarding.py build --spec configs/headless/dual_bin_sort.yaml
   ```
4. **运行五道门禁签收**：
   ```bash
   python3 tools/sim/headless_onboarding.py verify --spec configs/headless/dual_bin_sort.yaml --gates all
   ```
   当输出 `"all_passed": true` 时，产出的 `sft_action_{free,sim}_cot.jsonl` 与 `rlvr_manifest.jsonl` 即可直接喂给 `run_sft.sh` 与 `run_rl.sh`。

### 场景二：接入一段全新的真机离线数据（LeRobot Parquet）构造反事实/孪生轨迹
1. **锁定本体几何与协议**：核对真机 URDF 与相机内参哈希（若为新机型，先生成对应的 `geometry.lock.json` 与 `system_prompt.txt`）。
2. **声明交互物体初态**：复制 [`configs/headless/fineart_real_ep08691_replay.yaml`](../configs/headless/fineart_real_ep08691_replay.yaml)，填入 `.parquet` 路径、`episode_index`、帧区间 `frame_start..frame_end`、实测桌面高度 `table_z_m` 以及被操作刚体/容器的初始 3D 位置（可由首帧双目/深度或夹爪闭合时刻的 FK 坐标直接反推！）。
3. **执行孪生回放构建与五门禁校验**：
   ```bash
   python3 tools/sim/headless_onboarding.py build  --spec configs/headless/fineart_real_ep08691_replay.yaml
   python3 tools/sim/headless_onboarding.py verify --spec configs/headless/fineart_real_ep08691_replay.yaml --gates all
   ```
   > **与真机混合训练原则**：凡模拟器中已建模交互物体且通过 Gate 1~5 的片段，可在快照点分叉生成 `<sim>` 正负反事实样本；凡模拟器未建模的柔性/复杂背景交互片段，直接保留真机原轨迹做 FAST/Free-CoT 动作监督，严禁把几何回放失配段强标为物理反事实。
