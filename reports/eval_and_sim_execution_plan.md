# wmLLM 轻量具身智能体、可插拔后端与训评执一体化执行计划

> 核心原则：**极简轻耦合 · 不重复造轮子 · 简洁可读 · 可复用可扩展**。  
> 文档同步准则：**每个阶段完成代码的同时，必须同步交付“免读代码 1 分钟看懂”的精简 `README`**（一句话定位 + 一张直观链路图 + 文件一句话表 + 典型场景怎么跑）。  
> 本文档定义 `wmLLM` 覆盖 **训练（SFT/RL）— 客观评测 — 仿真与真机任务执行** 的轻量系统架构、三维度可插拔后端清单与分阶段执行任务表。

---

## 1. 系统定位与职责边界

`wmLLM` 定位于**轻量级、语言原生的具身世界模型与智能体核心层**，严格只维护高价值自有能力，后端已有的重型能力直接通过极薄适配器调用：

| `wmLLM` 核心只负责（轻量自研） | 外部成熟后端负责（零重复造轮子，即插即用） |
| --- | --- |
| **统一语言原生协议**：`ACT / DESCRIBE / PREDICT / COMPARE` 单源渲染与解析（同时兼容结构化张量动作块） | **大模型与策略推理服务**：`SGLang`、`vLLM`、云端 API、`LaWAM / OpenPI` 推理引擎 |
| **具身 Agent 编排 (`wmllm/agent/`)**：任务理解、轻量 `WorldState` 记忆、快直出（Fast Act）与慢推演纠偏（Predict & Replan） | **底层控制与物理仿真**：IK / 碰撞规划（`mplib / curobo`）、3D 渲染（`SAPIEN / Isaac`）、高频伺服与相机同步（`LeRobot / ROS2`） |
| **训评严格解耦 (`reward/` vs `eval/`)**：无状态分层硬门控 RL 奖励 vs 零主观权重的客观物理评测 | **分布式训练调度**：`ms-swift / Megatron-SWIFT`（SFT & 轻量 GRPO）、`AReaL-v2`（异步多轮闭环 RL）、`verl` |
| **三向极薄后端适配**：双向兼容 `OpenAI HTTP`、`stdio JSON-RPC` 与 `WebSocket + msgpack_numpy` | **外部评测生态**：`RoboTwin 2.0 / XPolicyLab / RoboDojo`（可直接把 `wmLLM` 当标准策略服务调用） |

---

## 2. 目标目录结构与单向依赖

核心代码统一收进单根包 `wmllm/`（9 个高内聚子包，顶层保持零 PyTorch / ROS / 仿真器重依赖）：

```text
wmLLM/
├── wmllm/                        # 唯一核心 Python 包
│   ├── api/                      # 不可变契约与协议（零外部重依赖）
│   │   ├── types.py              # TaskSpec / Observation / ActionChunk / WorldState(ObjectAnchor) / ThinkMode(FAST|SLOW_FREE|SLOW)
│   │   ├── protocol.py           # ee_delta_mm_deg_v3（弹性 1..24 步长动作链）& 世界状态文本协议单源编解码
│   │   └── causal.py             # 7 类接地双臂技能原语、多阶段长动作链编译器 & <sim> 探针 / free_cot 双模式编解码
│   ├── dataset/                  # 跨阶段共享数据集与单源 Prompt 渲染
│   ├── loss/                     # 自定义数值损失插件（num_loss_*）
│   ├── agent/                    # 轻量具身智能体编排、显式未来预演与策略后端适配
│   │   ├── agent.py              # 任务理解、WorldState 记忆、三种模式（direct | predict_replan | lookahead）
│   │   ├── world_model.py        # 显式未来预演器（VLM 语言推演 / 外部视觉 WM 未来帧生成 / 影子物理仿真试演）
│   │   ├── registry.py           # create_agent() 统一工厂
│   │   ├── serve.py              # 反向暴露为标准 WebSocket Policy Server（无缝接入 RoboTwin / OpenPI / LeRobot 客户端）
│   │   └── backends/             # 可插拔推理与外部 VLA/WAM 适配
│   │       ├── openai_api.py     # SGLang / vLLM / ms-swift deploy / 云端大模型 API（多模态 HTTP/SSE）
│   │       └── ws_policy.py      # OpenPI / LaWAM / starVLA / XPolicyLab（WebSocket + msgpack_numpy）
│   ├── env/                      # 仿真与真机环境适配层
│   │   ├── registry.py           # register_env / create_env
│   │   ├── guard.py              # 薄安全护栏（越界拦截、异常转自然语言 feedback、人工接管 intervened 透传）
│   │   ├── mock.py               # 纯 CPU 确定性双臂回归环境
│   │   ├── offline_fineart.py    # 真机离线回放与纯几何轨迹误差引擎（零仿真依赖）
│   │   ├── remote.py             # 跨机器/跨容器通用远程环境客户端（对接真机边缘端或远程仿真服）
│   │   ├── rpc/                  # 轻量通信底座：stdio JSON-RPC（client.py / server.py）+ WebSocket（ws.py / msgpack_numpy.py）
│   │   ├── robotwin/             # RoboTwin 2.0 薄封装：env.py + worker.py（直接调原生 endpose/qpos 控制）
│   │   ├── bimanual_code/        # 无头 Trossen 双臂 MuJoCo 刚体因果引擎（仅首帧 I_0 渲染 + 亚毫秒参数化原语物理推演）
│   │   └── libero/               # LIBERO / 通用操作仿真扩展槽位
│   ├── workflow/                 # 同步/异步闭环执行流（EpisodeRunner / AsyncEpisodeDriver / ContextWindow / TrajectorySink）
│   ├── reward/                   # 纯函数可验证 RL 奖励（fineart 离线门控 / verifier 闭环进度 / causal_trace 双重因果奖励）
│   ├── eval/                     # 纯客观评测套件（fineart_offline / sim_closed_loop / state_predict / vqa_guard / compare）
│   └── trainer/                  # 训练入口与可替换训练框架后端（sft.py / rl.py / backends/{swift, areal, verl}）
│
├── tools/data/                   # 离线数据处理、真机状态/原语打标、慢思考多任务编译、无头反事实合成与轨迹筛选 CLI
├── examples/real_robot/          # 真机边缘端 WebSocket 环境模板（FineART Trossen 堵转检测 & LeRobot HIL 人工接管回流）
├── configs/                      # 协议、数据集、SFT/RL 训练、评测与任务执行 YAML 配置
├── scripts/                      # 一键环境初始化、训练（train/）、评测（eval/）与任务运行（run/）脚本
├── environments/                 # 各后端独立 Python 环境依赖锁与启动说明（零业务代码）
├── reports/                      # 架构设计与本执行计划
└── tests/                        # 纯 CPU 快速回归单测
```

**单向依赖约束**：
- `configs/ + scripts/` ──► `wmllm.{trainer, eval, agent}` ──► `wmllm.{workflow, dataset, loss, env, reward}` ──► `wmllm.api`
- `tools/` ──► `wmllm.*`（严格单向，`wmllm` 永不反向 `import tools`）
- **第三方后端与仿真资产零源码目录耦合**：所有开源 Python 框架（`areal`、`ms-swift`、`sglang`、`pin`、`mujoco` 等）均通过 `environments/<stack>/requirements*.lock` 锁定精确版本/Commit，以**非 editable 实体包**装入 `$WM_RUNTIME/envs/<venv>/lib/.../site-packages`；资产型仿真器（如 `RoboTwin 2.0`）亦通过离线归档与 SHA256 校验统一收拢至 `$WM_RUNTIME/{offline,assets,simulators,envs}/robotwin`，全仓运行时**零 `../<外部代码仓>` 路径依赖**。

---

## 3. 三维度可插拔后端全景清单与适配契约

通过统一最小接口，三个维度的后端均可独立替换、组合复用，不侵入核心业务逻辑：

### 3.1 推理引擎、VLA 与世界动作模型（WAM）后端（`wmllm/agent/`）

- **统一调用契约**：`AgentPolicy.act(obs, task, history) -> ActionChunk`（内部同时支持语言协议动作与连续张量动作块 `ee_delta / ee_pose / joint_pos`）。
- **双向互通能力**：既可作为 **Client** 调用下方任意后端，也可通过 `wmllm/agent/serve.py` 作为 **Server** 对外提供标准 `WebSocket + msgpack_numpy` 策略服务。

| 类别 | 目标后端 | 用途与定位 | 通信协议 | `wmLLM` 适配模块 | 状态 |
| --- | --- | --- | --- | --- | --- |
| **本地/集群 VLM 推理** | **`SGLang`** | 主力高吞吐多模态推理服务（支持前缀缓存，已在 `areal-py312` 验证 `Qwen3.5-9B`） | OpenAI Multimodal HTTP / SSE | `agent/backends/openai_api.py` | **已完成** |
| **本地/集群 VLM 推理** | **`vLLM` / `ms-swift deploy`** | SFT / LoRA Checkpoint 本地一键拉起与推理对比 | OpenAI Multimodal HTTP / SSE | `agent/backends/openai_api.py` | 已支持 |
| **云端/自建大模型** | **OpenAI / Gemini / Claude / MaaS** | 零样本能力上界基线、高层复杂任务拆解、世界状态自动标注 | OpenAI Multimodal HTTP / SSE | `agent/backends/openai_api.py` | 已支持 |
| **外部 WAM / VLA** | **`LaWAM` / `starVLA`** | 潜空间视觉子目标 + 动作块世界动作模型，同台闭环对照或作可选下游子策略 | `WebSocket + msgpack_numpy` | `agent/backends/ws_policy.py` | **已完成** |
| **外部 VLA** | **`OpenPI`（$\pi_0 / \pi_{0.5} / \pi_0\text{-FAST}$）** | 社区标准通用双臂 VLA 基线即插即用 | `WebSocket + msgpack_numpy` (`infer`) | `agent/backends/ws_policy.py` | **已完成** |
| **策略评测生态** | **`XPolicyLab`（40+ 策略集）** | **双向适配**：可调用其策略服务；也可把 `wmLLM` 暴露给 `RoboTwin / RoboDojo` 原生评测脚本直接评测 | `WebSocket + msgpack_numpy` (`WsModelClient`) | `ws_policy.py` + `agent/serve.py` | **已完成** |
| **外部世界模型 / VLA** | **`ContextWorld` / 视觉视频 WM / `ShadowSim`** | **显式未来预演 (`FutureSimulator`)**：输入 `(当前帧, 候选动作)` 生成未来画面/状态供 `lookahead` 审阅择优（已原生支持 VLM `PREDICT`、外部视觉 WM 与 `RoboTwin 2.0` SAPIEN 3.0 `physx_system` 物理快照试演） | `WebSocket + msgpack_numpy` / `EnvBackend` | `agent/world_model.py` + `env/robotwin/worker.py` | **已完成** |

---

### 3.2 仿真器与真机执行环境后端（`wmllm/env/`）

- **统一环境契约**：`EnvBackend`（`reset(task) -> Observation`、`step(ActionChunk) -> StepOutcome`、`close()`），外包一层极薄 `EnvGuard` 统一处理安全限幅、报错转自然语言 `feedback` 与人工接管标记 `intervened`。
- **双模轻量隔离通信**：同机多进程仿真使用 **标准库 `stdio` JSON-RPC**（零端口冲突、零额外依赖）；跨容器仿真与真机边缘端使用 **`WebSocket + msgpack_numpy`**（毫秒级多视角图像传输）。

| 类别 | 目标后端 | 用途与定位 | 隔离与传输方式 | `wmLLM` 适配模块 | 状态 |
| --- | --- | --- | --- | --- | --- |
| **真机离线回放** | **`offline_fineart`** | FineART 48 任务真机留出集轨迹回放与精确 SO(3)/前缀插值**离线几何评测标尺**（严禁拿离线动作 GT 伪装 RL 训练） | 进程内纯 Python | `env/offline_fineart.py` | **已完成** |
| **单元测试环境** | **`mock`** | 纯 CPU 双臂确定性闭环测试与 CI 冒烟 | 进程内纯 Python | `env/mock.py` | **已完成** |
| **主力双臂物理仿真** | **`RoboTwin 2.0`**（`$WM_RUNTIME/simulators/robotwin`） | SAPIEN 双臂操作主基准 + RL 轨道 B 闭环交互环境（离线包 + 3D 资产统一收拢于 `$WM_RUNTIME`，复用原生 `mplib/curobo` `endpose/qpos` 控制与 PhysX 快照） | `stdio` JSON-RPC 或 `WebSocket` | `env/robotwin/{env.py, worker.py}` | **已完成** |
| **无头刚体因果先知** | **`bimanual_code`（无头 Trossen MuJoCo）** | **训练/RLVR 期专用因果动力学先知**：加载 FineART 同构 `trossen_dual_arm_SA.urdf`，Code-First 仅稀疏渲染首帧/扰动帧（$I_0 / I_t$），同时支撑**零特权纯 `ee_delta` 1..24 步长链路物理执行**与 **`<sim>` 探针树状反事实核验**（**推理部署期完全卸除**） | `stdio` JSON-RPC（`fineart-mujoco-py310`） | `env/bimanual_code/` | **已完成** |
| **通用操作仿真扩展** | **`LIBERO` / `RoboDojo` / `ManiSkill3`** | 单臂/双臂开源基准泛化评测，直接复用通用 RPC Worker 底座 | `stdio` JSON-RPC 或 `WebSocket` | `env/libero/` + `env/rpc/server.py` | 预留槽位 |
| **自研双臂真机** | **FineART Trossen 双臂硬件** | 实验室真机任务执行与在线微调；边缘工控机跑硬件驱动（含主从堵转 `[STALL_DETECTED]` 中途截断唤醒慢思考），`wmLLM` 主控零 ROS 依赖 | 远程 `WebSocket + msgpack_numpy` | `env/remote.py` ↔ `examples/real_robot/trossen_edge_server.py` | **已完成** |
| **开源真机生态** | **`HuggingFace LeRobot` / `Dora-rs`** | 直接复用 `LeRobot` (`Robot` / `HILSerlRobotEnv`) 现成 50~100Hz 伺服、多相机同步与主臂人工接管 `intervened` 透传，支撑真机执行与 HIL-RL | 远程 `WebSocket + msgpack_numpy` | `env/remote.py` ↔ `examples/real_robot/lerobot_edge_server.py` | **已完成** |

---

### 3.3 SFT 与强化学习（RL）训练框架后端（`wmllm/trainer/backends/`）

- **统一训练契约**：所有训练后端共享同一套 `wmllm/dataset` 单源协议渲染、同一套纯函数无状态 `wmllm/reward` 打分器与 `wmllm/workflow` 轨迹采样协议，YAML 中切换 `backend: swift | areal | verl` 即可迁移。

| 类别 | 目标后端 | 用途与适用场景 | 核心复用机制 | `wmLLM` 适配模块 | 状态 |
| --- | --- | --- | --- | --- | --- |
| **SFT + 轻量单轮 RL** | **`ms-swift` / `Megatron-SWIFT`** | 1. PyTorch BF16 与 Megatron FP8 高吞吐多模态 SFT（含 `num_loss`）；<br>2. **零 Ray 依赖的轻量仿真 GRPO RL**（基于无头双臂物理引擎 `bimanual_code` 支撑纯任务结果直接 RL 与 `<sim>` 因果轨迹内化 RLVR） | 数据集注册桥 + 薄 ORM Reward 插件直调 `wmllm.reward` | `trainer/backends/swift/{sft.py, rl.py, orm_plugin.py}` | **已完成** |
| **异步多轮闭环 RL** | **`AReaL-v2`**（`areal==2.1.2` 锁定包） | SGLang 异步推理 + FSDP/Megatron 训练 + Ray 调度，主力支撑**多轮仿真/真机闭环 Agentic RL**（轨道 B）及大规模异步单轮/多步 RLVR | `AsyncEpisodeDriver` + `RolloutWorkflow` 桥接 | `trainer/backends/areal/` | **已完成** |
| **通用 RL 扩展对比** | **`verl` / `RLinf`** | 预留可替换分布式 RL 槽位（如 `verl + LMCache` 多轮长上下文前缀复用，或 `RLinf` 连续 VLA-RL 横向对比） | 实现统一 `RLBackend` 接口，直接复用 `wmllm.reward` 与 `wmllm.env` | `trainer/backends/verl/` | 预留槽位 |

---

## 4. 全景技术路线（一条统一顶层契约 × 三条正交技术路线 × 四维客观评测）

### 4.1 一条统一顶层协议契约（兼容快慢思考、自然推演/结构探针、单轮长链/多轮交替）
所有路线均建立在**同一个 VLM 权重**与**同一套输入输出外壳**之上，推理部署期**零外部代码解释器、零视频生成器**：
- **统一输出外壳**：可选 `<think>...</think>` + 标准动作 JSON `{"progress": "...", "steps": [...]}`（`ee_delta_mm_deg_v3`，单轮弹性允许 **`1..24` 步**）：
  - **一轮充分思考直出长动作链**：确定性跨阶段任务（如“抓取 → 抬升 → 中央换手 → 插槽”或“推开障碍 → 抓取 → 放入托盘”）可在单轮推演后直出 **`4..11+` 步**完整多阶段 `steps`；
  - **多轮检查点交替闭环**：接触不确定处主动在检查点截断 `steps` 取下一帧真实观测，符合预期则走 **FAST（空 `<think></think>`）** 极速续接，若发生滑移或边缘端上报 `[STALL_DETECTED]` 则自动唤醒 **SLOW** 重规划。
- **双模式思考空间（告别生硬的整块 JSON 键值堆砌）**：
  - **`free_cot`（`ThinkMode.SLOW_FREE`）**：纯自然语言连贯推演（覆盖“过去→现在”状态与接触约束锚定、what-if 反事实后果预判、动作链地平线与坐标差分锚定），零内部标签束缚；
  - **`sim_cot`（`ThinkMode.SLOW`）**：自然语言推演中按需穿插单行可验证世界模型探针 `<sim>{"skill": ..., "pred": ..., "verdict": "reject|commit"}</sim>`（同时向后兼容纯 JSON `CausalTrace`），既保留自然思考流畅性，又让后台物理引擎可精确提取探针校验每一步因果预判。

### 4.2 三条正交、可独立推进且可任意组合的技术路线

| 技术路线 | 核心思路与监督信号 | 关键代码与配置入口 | 独特价值与组合方式 |
| --- | --- | --- | --- |
| **路线一：Prompt 约定直接 RL**<br>（Direct RLVR） | **零慢思考 SFT 造数前置、零动作 GT 依赖**：与路线三共用物理仿真环境（`bimanual_code` / `RoboTwin 2.0`），通过 `SLOW_FREE` System Prompt 约定状态与后果推演要素及 `1..24` 步动作协议约束，完全由**物理引擎真实任务达成度奖励**驱动模型自主涌现长程 CoT 与动作链 | • `ThinkMode.SLOW_FREE`（[`protocol.py`](../wmllm/api/protocol.py)）<br>• 无头双臂纯物理结果 RL：`bimanual_direct_free_cot_grpo_smoke.yaml`（`wmllm_bimanual_exec`）<br>• 3D 视觉多轮闭环 RL：`robotwin_smoke.yaml` | 启动最快、零标注依赖；既可直接在基座/FAST SFT 上单独跑真实物理交互 RL，也可接在路线二/三冷启动之后做二阶段强化 |
| **路线二：真机状态/原语描述打标与慢思考 CoT SFT** | 从真实四视角演示证据（`FineART`）提炼 `world_state_v1` 状态锚点、接地技能原语与阶段变化，自动过滤静止伪决策点，确定性编译多任务慢思考 SFT 数据 | • 真机证据导出：[`export_fineart_annotation_evidence.py`](../tools/data/export_fineart_annotation_evidence.py)<br>• 状态与原语打标：[`annotate_fineart_world_states.py`](../tools/data/annotate_fineart_world_states.py)<br>• 防泄漏多任务编译器：[`compile_slow_sft_jsonl.py`](../tools/data/compile_slow_sft_jsonl.py) | 零 Sim2Real 视觉画风鸿沟，赋予模型在真实多相机画面上的状态追踪（`DESCRIBE / COMPARE / PREDICT`）与接地 `SLOW ACT` 冷启动能力 |
| **路线三：Code / 无头刚体仿真与反事实因果内化** | 用同构 Trossen 无头 MuJoCo 引擎（仅在 $I_0 / I_t$ 稀疏渲染，中间 0 渲染）极速分叉反事实失败分支，合成同源配对的 `free_cot / sim_cot` SFT 数据，并提供过程+终局双重因果奖励 RLVR | • 无头物理内核：[`wmllm/env/bimanual_code/`](../wmllm/env/bimanual_code/README.md)<br>• 成对反事实合成：[`synthesize_bimanual_causal_traces.py`](../tools/data/synthesize_bimanual_causal_traces.py)<br>• 双重因果 RLVR：`bimanual_causal_swift_grpo_smoke.yaml` & `bimanual_causal_areal_smoke.yaml` | 补齐真实离线演示缺失的**同图异动反事实因果边界**与双臂力学约束（防滑移扶稳、跨区换手、可供性遮挡、力矩防倾覆），消灭 CoT 脑补幻觉 |

> **四组核心对照消融矩阵**（统一由 Phase 6 四维评测套件客观裁决；**双终端并行落地的分步操作手册、坑点排查与文件防冲突边界详见 [`reports/parallel_ab_execution_guide.md`](parallel_ab_execution_guide.md)**）：
> 1. **纯路线一**（FAST 基线 / 基座 + Prompt 约定直接 RL）；
> 2. **路线二 → 路线一**（真机状态原语 CoT SFT 冷启动 + 直接 RL）；
> 3. **路线二 + 路线三 SFT（`free_cot` vs `sim_cot` 同源对照）**（检验反事实分叉与结构化 `<sim>` 探针增益）；
> 4. **路线二 + 路线三 SFT → 混合 RLVR**（`R_task` 纯结果奖励 vs `R_world + R_task + R_bridge` 过程探针+结果双重奖励）。

```text
Phase 0 [已完成]  wmllm/ 单根包架构收敛
   │
   ▼
Phase 1 [已完成]  FineART 客观离线物理评测 (wmllm/eval) + 5 层硬门控 RL 奖励解耦 (wmllm/reward) + Qwen3.5-9B 基线
   │
   ▼
Phase 2 [已完成]  统一动作/状态契约 + 轻量具身 Agent 核心 (direct / predict_replan / lookahead) + 双向策略后端适配
   │
   ▼
Phase 3 [已完成]  极薄环境护栏 (EnvGuard) + 双模 RPC 底座 (stdio/WS) + RoboTwin 2.0 仿真闭环执行与评测
   │
   ▼
Phase 4 [已完成]  多后端可切换 RL (ms-swift GRPO + AReaL-v2 仿真闭环 RL) + 闭环轨迹筛选回流飞轮
   │
   ▼
Phase 5 [已完成]  三条技术路线协议合流：弹性长动作链无头引擎 + 真机状态/原语打标与慢思考编译 + 双模式 (free_cot / <sim>) 反事实合成与 RLVR
   │
   ▼
Phase 6 [已完成]  单步/多步世界状态与因果推演评测 (state_predict) + VQA 防遗忘与对比总表 (compare) + 真机快慢思考边缘接入模板
```

---

## 5. 分阶段任务清单与验收标准

### Phase 0 · 目录结构收敛至 `wmllm/` 单根包（已完成）
- [x] 收拢全仓核心代码至 `wmllm/{api, dataset, loss, env, reward, workflow, trainer, eval}`，消除顶层包名冲突
- [x] 保持 `configs/`、`scripts/`、`environments/` 对外启动体验不变，修复 `num_loss_megatron.py` 边界单测
- **验收记录**：全量关联单测通过，`run_rl.sh --dry-run` 与零重依赖纯标准库导入验证通过。

---

### Phase 1 · 离线客观动作评测与分层 RL 奖励严格解耦（已完成）
- [x] 导出锁定 `group-6` episode-disjoint 均衡验证集（`N=192`，覆盖全部 48 任务 / 175 episodes，记录 SHA256）
- [x] `wmllm/eval/fineart_offline.py` + `scripts/eval/run_eval.sh`：严格只汇报零主观权重的标准物理指标（`1-Step L2`、`Chunk ADE / FDE`、精确 `SO(3)` 测地角误差、夹爪 ADE 与开合三态宏 F1、活跃臂准确率、TTFT 延迟）及离线单文件 `badcases.html`
- [x] `wmllm/reward/fineart.py`：独立 5 层硬门控 RL 奖励（格式解析 → 硬件越界 → 活跃臂/夹爪意图门控 → 活跃自由度归一化误差下降 × 静止自由度保持稳定性），192 条真实样本对抗审计 `0 / 192` 奖励倒挂
- [x] 精简重写各模块 `README.md`（聚焦“做什么 → 怎么执行 → 结果/打分说明”）
- **验收记录**：`Qwen3.5-9B` 零样本 192 条真实评测跑通并归档；纯 CPU 单测 21/21 全通。

---

### Phase 2 · 统一动作/状态契约 + 轻量具身 Agent 核心与策略后端（已完成）

#### `2.1` 动作块与世界状态契约扩展 + 轻量张量序列化
- [x] 扩展 `wmllm/api/types.py`：新增通用 `ActionChunk`（兼容语言协议生成的 `ee_delta` 以及外部 VLA/仿真的 `ee_pose`、`joint_pos`）、轻量结构化 `WorldState`、`AgentPolicy` 协议与 `StepOutcome.intervened`（人工接管标记），100% 向后兼容现有 `ActionBatch`
- [x] 新增 `wmllm/env/rpc/msgpack_numpy.py`（轻量 `numpy` 数组与嵌套字典安全编解码）与零第三方 WebSocket 包依赖的 `wmllm/env/rpc/ws.py`（标准 RFC 6455 客户端/多线程服务端）
- **验收标准**：现有全部离线评测与 RL 单测零回归通过；`ActionChunk` 与 `msgpack_numpy` 往返编解码单测通过。（**已验收**）

#### `2.2` 可插拔推理与外部 VLA / WAM 策略后端（`wmllm/agent/backends/`）
- [x] 将 `wmllm/eval/client.py` 平滑迁入 `wmllm/agent/backends/openai_api.py`（在 `wmllm/eval/client.py` 保留完整重导出别名，确保现有脚本零破坏），统一服务 `SGLang / vLLM / ms-swift deploy / 云端 API`
- [x] 实现 `wmllm/agent/backends/ws_policy.py`：标准 `WebSocket + msgpack_numpy` 策略客户端适配器，开箱即用连接 `LaWAM / starVLA`、`OpenPI` 与 `XPolicyLab` 策略服务
- **验收标准**：本地回环 WebSocket Mock Server 与 `openai_api` 客户端单测全通。（**已验收**）

#### `2.3` 具身智能体编排器、显式未来预演与反向标准 Policy Server（`wmllm/agent/`）
- [x] 实现 `wmllm/agent/agent.py` + `world_model.py` + `registry.py`：统一具身任务理解与 `WorldState` 维护，支持三种模式：
  - `direct`（快直出 + 单次格式自修复）；
  - `predict_replan`（首轮/周期/报错反馈触发 `WorldState` 状态推演重规划）；
  - `lookahead`（显式未来预演择优：先提候选动作，再通过 `FutureSimulator` 调用 **VLM `PREDICT`**、**外部视觉世界模型 WebSocket 生成未来帧** 或 **影子物理仿真试演**，预判有风险当场重采修正动作）
- [x] 实现 `wmllm/agent/serve.py`：将任意 `wmLLM` Agent 一键暴露为标准 `WebSocket + msgpack_numpy` Policy Server，同时兼容 `OpenPI / starVLA / LaWAM` 与 `XPolicyLab / RoboTwin 2.0` 双协议，并同步升级直观版 `README`
- **验收标准**：三种模式与三类未来预演器闭环单测通过；`ws_policy.py` 客户端与 `XPolicyLab` RPC 直连 `agent/serve.py` 服务端端到端回环测试通过。（**已验收**：32/32 单测全通，零重依赖导入验证通过）

---

### Phase 3 · 极薄环境护栏、双模 RPC 底座与 RoboTwin 2.0 仿真闭环（已完成）

#### `3.1` 薄安全护栏 `EnvGuard` 与 `stdio` / `WebSocket` 环境通信底座
- [x] 实现 `wmllm/env/guard.py`：跨仿真/真机复用的轻量外层装饰器（单步位移/行程/工作空间限幅校验、`NaN/Inf` 拦截、底层控制报错转化为模型可读的自然语言 `feedback`、透传真机手柄人工接管 `intervened` 与实际示教动作）
- [x] 实现 `wmllm/env/rpc/server.py`（纯标准库 `stdio` JSON-RPC 服务端，自动复制 `fd 1` 并把底层 C++/SAPIEN 杂日志重定向至 `stderr`）与 `wmllm/env/remote.py`（远程 WebSocket 环境服务端/客户端）
- **验收标准**：纯 CPU 子进程 `stdio` Worker 与本地 `WebSocket` 环境服务的连接、报错恢复、超时回收单测全通。（**已验收**）

#### `3.2` RoboTwin 2.0 薄隔离 Worker（`wmllm/env/robotwin/worker.py`）
- [x] 在隔离仿真环境中实现 `wmllm/env/robotwin/worker.py`：直接调用 RoboTwin 2.0 原生控制器执行 `ee_delta / ee_pose / qpos`（精确对齐 `wxyz ↔ xyzw` 四元数与 `[0, 1] ↔ [0, 44] mm` 夹爪映射，不重复实现 IK 与碰撞规划），返回标准多视角图像（3×D435 320×240 RGB）、本体状态与标准化 `privileged_state`
- **验收标准**：在 RoboTwin 隔离环境中跑通至少 1 个双臂任务的 `reset → step → close` 全链路，进程退出干净无残留。（**已验收**：在真实 `RoboTwin 2.0` `click_bell` 任务上跑通完整闭环，退出后进程零残留、GPU 显存归零）

#### `3.3` 统一闭环任务执行入口与多策略基线评测
- [x] 实现 `wmllm/eval/sim_closed_loop.py` 及一键运行脚本 `scripts/run/{run_task.sh, serve_agent.sh}`，并同步交付直观版 [wmllm/env/README.md](../wmllm/env/README.md)：同一入口可切换运行 `wmLLM` VLM（`direct / predict_replan / lookahead`）或外部 `LaWAM / OpenPI` 服务，输出客观成功率、报错恢复率、人工接管占比、步均延迟与 `trajectories.jsonl` 轨迹记录
- **验收标准**：单测与真实 RoboTwin 最小闭环运行验证通过并产出标准 `summary.json`。（**已验收**：35/35 核心单测 + RoboTwin 实测全通）

---

### Phase 4 · 多后端可切换 RL 训练与纠错恢复数据飞轮（已完成）

#### `4.1` 补齐 `ms-swift` 轻量 GRPO RL 后端适配（`wmllm/trainer/backends/swift/rl.py`）
- [x] 实现 `SwiftRLBackend` 及薄 ORM 奖励插件桥接（`orm_plugin.py`：`WmFineArtORM` 与 `WmActionFormatORM`）：直接复用无状态 `wmllm.reward`（`score_fineart_response`）与单源 Prompt 编译 `prepare_swift_grpo_dataset`，支持通过 `scripts/train/run_rl.sh` 一键切换 `backend: swift`（适合单机/多机轻量单轮 GRPO，零 Ray 依赖）与 `backend: areal`（适合异步多轮闭环 RL）
- **验收标准**：`SwiftRLBackend` 命令构建、`--dry-run` 与 ORM 奖励桥接单测 100% 通过。（**已验收**）

#### `4.2` `AReaL-v2` 轨道 B 仿真闭环 RL 连通 + 闭环轨迹筛选飞轮
- [x] 对接 `configs/training/rl/robotwin_smoke.yaml`、`default_smoke_tasks("robotwin")`、`WmVlmRolloutWorkflow`（内建 `EnvGuard` 护栏）与 `wmllm/env/robotwin/worker.py`
- [x] 增强 `wmllm.workflow.TrajectorySink`（支持按需落盘多视角图像帧 `save_frames=True`），实现 `tools/data/curate_rollout_trajectories.py` 自动筛选闭环反馈适应与人工示教高价值片段，并导出可直接被 `wmllm.dataset.chat_files` 加载混训的多模态样本 `sft_chat.jsonl`；同步升级直观版 `wmllm/{trainer,reward,eval}/README.md`
- **验收标准**：单测与闭环 rollout → 轨迹筛选导出 → `chat_files` 直读验证全通。（**已验收**：39/39 核心单测全通）

---

### Phase 5 · 无头双臂刚体因果引擎与“执行轨迹内化” SFT / RLVR（已完成）

> **对照项目原始终极目标的 5 项一致性硬约束（杜绝偏离主线或沦为孤立合成玩具）**：
> 1. **坚持“同一个 VLM、统一语言输出空间”（不退化为依赖外部小模型的割裂分层系统）**：快思考（空 `<think></think>` + `ee_delta_mm_deg_v3` `steps`）与慢思考（结构化因果推演 `<think>...</think>` + 当前首段 `ee_delta_mm_deg_v3` `steps`）始终由**同一个 VLM 权重**原生输出并直接控臂；外部连续 VLA（`LaWAM / OpenPI`）仅作同台对比或可选插件，绝非前置依赖。
> 2. **打通“起点多步前瞻”与“闭环中途真实反馈核验 & 快慢自适应切换”**：绝不只训“看首帧 $I_0$ 一口气开环脑补到底”。无头引擎同时合成两类互补样本：
>    - **起点/阶段切点慢规划**（看 $I_0$ 在 `<think>` 内前瞻推演 2–4 个状态节点排除反事实死路，输出第 1 阶段 `steps`）；
>    - **闭环中途事件重锚（Event-Triggered Sparse Render）**：在关键接触/注入扰动步渲染单张新观测 $I_t$，若与上步预期 $\hat{s}_t$ 一致则走 **FAST（空 `<think>`）** 低延迟直出下一段动作；若偏离预期（夹空/滑移/限位 `feedback`）则自动唤醒 **SLOW（`<think>{diagnosis + replan}</think>`）** 推翻旧计划并纠错。
> 3. **用“本体坐标锚定差分”弥合“定性关系强、定量 `dx/dy/dz` 弱”的鸿沟**：慢思考原语**不引用特权 `obj_id`**，统一通过视觉可观测的基座 `cm` 空间几何锚点与可供性面寻址；并在 `<think>` 末尾将“目标抓取部位锚点”与输入 Prompt 中的精确 `robot_state` 当前末端坐标做显式相对位移对齐，配合 `fineart_num_loss` 直接拉升底层 `ee_delta` 定量精度。
> 4. **机器人构型与 `world_state_v1` 100% 同构**：直接加载已锁定的 FineART **`trossen_dual_arm_SA.urdf` + 四视角相机标定**（`$WM_RUNTIME/assets/fineart_geometry_20261130` + `$WM_RUNTIME/envs/fineart-mujoco-py310`），并在现有 `world_state_v1` `objects[]` 上原地向后兼容增补 4 个极简刚体要素（`zone/pos_cm`、`major_axis`、`grasp_part`、`stabilized_by`），不另起第二套状态协议。
> 5. **三源数据合流防视觉过拟合与遗忘**：无头刚体合成轨迹（负责反事实因果与双臂力学约束）必须与 **FineART 真机数据流**（`fineart_fast` + 伪决策点清洗后的真机状态账本，负责真实四相机视觉锚定）及 **`honey_vqa` 通用多模态流**（防灾难性遗忘）按配比混训，最终不仅在 4 大刚体反事实基准验收，更要在 **FineART 真机留出集与 `RoboTwin 2.0` 真实 3D 物体闭环**上验证跨环境增益。

#### `5.1` 量化几何锚点状态协议、双模式 CoT（`free_cot` / `sim_cot`）与弹性长动作链契约（`wmllm/api/` + `tools/data/`）
- [x] 在 `wmllm/api/{types.py, protocol.py, causal.py}` 与 `configs/protocols/state/world_state_v1/schema.json` 中冻结带 4 维刚体几何锚点的 `WorldState`（`ObjectAnchor`）编解码器、弹性 `1..24` 步长动作链协议，以及双模式 `<think>` 契约：`ThinkMode.SLOW_FREE`（自然语言 `past -> now -> future` 推演）与 `ThinkMode.SLOW`（自然推演穿插 `<sim>{"skill": ..., "pred": ..., "verdict": "reject|commit"}</sim>` 探针，向后兼容 `CausalTrace`）
- [x] 定义 7 类接地双臂参数化技能原语契约：`grasp`、`place`、`hold_stabilize`、`handover`、`articulate`、`push_clear`、`simultaneous`（零特权 ID 泄露），实现跨多阶段长动作链确定性编译器 `compile_skill_chain_to_ee_delta`（`4..11` 步连续控臂），并同步交付**路线二**真机状态/原语自动打标器 `tools/data/annotate_fineart_world_states.py`（`kinematics | openai` 双模式 + 伪决策点清洗）与防泄漏多任务编译器 `tools/data/compile_slow_sft_jsonl.py`（**已验收**）

#### `5.2` 无头 Trossen 双臂 MuJoCo 纯 `ee_delta` 刚体物理引擎与 4 大反事实基准（`wmllm/env/bimanual_code/` + `tools/data/`）
- [x] 在隔离环境 `fineart-mujoco-py310` 下实现无头双臂刚体/单自由度铰链引擎 `wmllm/env/bimanual_code/`（通过 `stdio` JSON-RPC 暴露，主训练/评测环境零 `mujoco` 包依赖），支持**零特权技能输入的纯 `ee_delta` `1..24` 步连续接触物理执行**（含机械臂重力补偿 `qfrc_bias`、法向按压防滑锁、包围闭合抓取、空中换手、抽屉拉动阻尼耦合与单臂偏心力矩倾覆）以及基于快照回滚的 `<sim>` 探针分支核验
- [x] 构建并通过纯 `ee_delta` 长动作链实测校验 **4 个最小闭环双臂刚体反事实基准场景**（4/4 纯 `ee_delta` 长链物理执行 100% 达成，12/12 反事实干预精确触发预期物理失败码）：
  1. `handover_reorient`（跨区换手与朝向重整，11 步纯 `ee_delta` 闭环：`IK_UNREACHABLE` + `AFFORDANCE_BLOCKED`）；
  2. `hold_and_pull`（左臂按压扶稳 + 右臂拉抽屉，4 步纯 `ee_delta` 闭环：`BASE_SLIPPED` + `IK_UNREACHABLE`）；
  3. `obstacle_deconfliction`（右臂推离清障 + 左臂抓块入盘，11 步纯 `ee_delta` 闭环：`TARGET_ZONE_OCCUPIED` + `ARM_ARM_COLLISION`）；
  4. `simultaneous_lift`（38 cm 宽横梁双臂同步平衡抬升，4 步纯 `ee_delta` 闭环：`TORQUE_TOPPLED`）
- [x] 升级离线合成工具 `tools/data/synthesize_bimanual_causal_traces.py`：仅在首帧 $I_0$、检查点与中途滑移时刻 $I_t$ 稀疏渲染，一键输出**严格同源配对**的 `sft_free_cot.jsonl` 与 `sft_sim_cot.jsonl`（覆盖一轮多阶段长链、多轮检查点续接、中途滑移重规划与同图异动 `PREDICT`）、`rlvr_manifest.jsonl` 与 `world_state_records.jsonl`（**已验收**）

#### `5.3` 双风格可验证奖励（纯结果 `outcome_only` + 因果内化 `world_and_outcome`）（`wmllm/reward/causal_trace.py`）
- [x] 升级无状态打分器 `wmllm/reward/causal_trace.py`（支持 `reward_style="outcome_only" | "world_and_outcome" | "auto"`）：
  - **路线一直接 RL 模式（`outcome_only` / `WmBimanualDirectExecORM`）**：对 `<think>` 内部零格式束缚，直接在无头物理引擎中闭环执行 `1..24` 步 `ee_delta` 动作链，按真实物理达成、步数效率与碰撞安全给分；
  - **路线三因果探针 + 结果双奖励模式（`world_and_outcome` / `WmCausalTraceORM` & `BimanualCausalTraceVerifier`）**：同时对 `<sim>` 探针（含 `"reject"` 反事实排雷与 `"commit"` 正向推演，脑补幻觉乘 `0.15x` 重罚）与纯 `ee_delta` 物理执行打分（`0.45·R_world + 0.45·R_task + 0.10·R_bridge`）
- [x] 配套提供三条即插即用 RL 配方：`bimanual_direct_free_cot_grpo_smoke.yaml`（路线一自由 CoT 直接 RL）、`bimanual_causal_swift_grpo_smoke.yaml` 与 `bimanual_causal_areal_smoke.yaml`（路线三双后端因果内化 RLVR，双后端奖励 `1e-5` 精度对齐）（**已验收**）

---

### Phase 6 · 单步/多步世界状态评测、VQA 防遗忘总表与真机快慢思考边缘接入（已完成）

#### `6.1` 单步与多步世界推演客观评测（`wmllm/eval/state_predict.py`）
- [x] 实现 `wmllm/eval/state_predict.py`（`python -m wmllm.eval state-predict`，零 `torch` / 零 `wmllm.reward` 依赖）：基于 `world_state_v1` 盲测集自动化评测单步 `DESCRIBE`（夹持状态、4 维几何锚点、空间关系宏 F1、遮挡诚实报空率）、`COMPARE`（9 类动作结果准确率与宏 F1）与 `PREDICT`（**同图异动 `pairwise_fork_contrast_accuracy` 成对因果区分度**，专门击穿“盲猜成功”捷径）
- [x] 实现 4 大双臂刚体反事实基准单轮首帧 $I_0$ 盲测 `evaluate_bimanual_causal_benchmark`：同台评测零外部模拟条件下的**一次规划纯 `ee_delta` 物理达成率（`one_shot_success_rate`）**、**逐步状态追踪保真度（`step_state_fidelity`）**与反事实探针拒绝准确率（**已验收**）

#### `6.2` 通用多模态防遗忘与多 Checkpoint 横向对比（`vqa_guard.py` + `compare.py`）
- [x] 实现 `wmllm/eval/vqa_guard.py`（`python -m wmllm.eval vqa-guard`：支持精确匹配、多选字母提取与带容差数值空间问答的防遗忘抽测）与 `wmllm/eval/compare.py`（`python -m wmllm.eval compare`：自动聚合 **FineART 真机离线动作**、**世界状态与双臂反事实推演**、**RoboTwin 2.0 仿真闭环**、**通用 VQA 防遗忘** 四维 `summary.json`，计算相对基线 $\Delta$ 并一键生成 `comparison.{json,md,html}` 决策总表）（**已验收**）

#### `6.3` 真机边缘端快慢思考极简接入模板（`examples/real_robot/`）
- [x] 交付开箱即用的边缘端 `WebsocketEnvServer` 双模板（内置 `--dry-run` 回环驱动，主控侧通过 `EnvGuard(create_env("remote", uri=...))` 零 ROS 依赖直连）：
  - [`examples/real_robot/trossen_edge_server.py`](../examples/real_robot/trossen_edge_server.py)：流式执行 `1..24` 步 `ee_delta` 长动作链，实时监测主从关节/滑块跟踪误差，一旦发生接触卡阻立即中止剩余步并回传 `[STALL_DETECTED]` 自然语言反馈唤醒慢思考重规划；
  - [`examples/real_robot/lerobot_edge_server.py`](../examples/real_robot/lerobot_edge_server.py)：对接 `LeRobot` 双臂主从遥操作，自动捕获人类主臂接管 `intervened=True` 与实际示教动作 `executed_action`，无缝回流 [`curate_rollout_trajectories.py`](../tools/data/curate_rollout_trajectories.py) 数据飞轮（**已验收**）

---

## 6. 进度日志

| 日期 | 阶段 | 状态 | 备注 |
| --- | --- | --- | --- |
| 2026-12-07 | Phase 0 目录收敛 | 已完成 | 收拢至 `wmllm/` 单根包，核心单测全通 |
| 2026-12-07 | Phase 1 离线评测与 RL 奖励解耦 | 已完成 | 完成 `group-6` 192 条均衡验证集、`Qwen3.5-9B` 客观物理评测基线、5 层防作弊 RL 奖励（0/192 倒挂）与精简版 README |
| 2026-12-08 | 训评执一体化架构与后端清单升级 | 已完成 | 明确极简轻耦合定位，增补 `wmllm/agent/`、三维度可插拔后端全景清单与 `Phase 2 → Phase 5` 新执行顺序 |
| 2026-12-08 | Phase 2 轻量具身 Agent 与双向策略适配 | 已完成 | 完成 `ActionChunk/WorldState`、`msgpack_numpy` + 纯标准库 RFC 6455 WS、`EmbodiedAgent`（`direct`/`predict_replan`/`lookahead`）及兼容 `OpenPI/LaWAM/XPolicyLab` 的 `WebsocketAgentServer` |
| 2026-12-08 | Phase 3 环境护栏、RPC 底座与 RoboTwin 闭环 | 已完成 | 完成 `EnvGuard`、`StdioJsonRpcServer`、`remote.py`、`robotwin/worker.py`（含 SAPIEN PhysX 快照回滚）、`sim_closed_loop.py` 及 `scripts/run/*`；36/36 单测与真实 `RoboTwin 2.0` 闭环实测全通 |
| 2026-12-08 | Phase 4 双后端 RL 与闭环轨迹飞轮 | 已完成 | 完成 `ms-swift` GRPO 适配 + `WmFineArtORM` 插件、`AReaL-v2` `RoboTwin` 闭环 RL 连通、`curate_rollout_trajectories.py`（直通 `chat_files` SFT 数据源）及全模块直观版 README 对齐 |
| 2026-12-08 | 融入“无头刚体执行轨迹内化”新规划 | 已更新 | 将原有 Phase 5 扩展升级为 **Phase 5（无头 Trossen 双臂刚体因果引擎 + 仅首帧 $I_0$ 反事实 CoT + $R_{\text{world}}+R_{\text{task}}$ 轨迹内化 RLVR）** 与 **Phase 6（单步/多步因果评测、防遗忘对比总表与真机快慢思考边缘模板）** |
| 2026-12-08 | Phase 5 无头双臂因果引擎与轨迹内化 RLVR | 已完成 | 完成 `ObjectAnchor` / 7 类接地双臂原语与 `ee_delta` 编译器、`bimanual_code` 无头 Trossen MuJoCo 引擎（4/4 正向 + 12/12 反事实实测通过，`~11.9 ms/分支`）、稀疏渲染四类防泄漏数据合成器，以及 `ms-swift` GRPO 与 `AReaL` 奖励 `1e-5` 字节级对齐的 `R_world + R_task + R_bridge` 因果 RLVR |
| 2026-12-09 | 三条正交技术路线合流升级 & Phase 6 全量收口 | 已完成 | 确立“一条统一契约（弹性 `1..24` 步长链 + `free_cot / <sim>` 双模式思考）× 三条正交可组合路线（Prompt 约定直接 RL / 真机状态原语打标 CoT SFT / 无头刚体反事实与因果内化）”架构；升级 `bimanual_code` 纯 `ee_delta` 长动作链接触物理（4/4 场景零特权纯 `ee_delta` 100% 通关），完成路线二 `annotate_fineart_world_states.py` + `compile_slow_sft_jsonl.py`、Phase 6 四维评测（`state_predict` / `vqa_guard` / `compare`）与 `examples/real_robot/` 真机边缘端双模板 |
