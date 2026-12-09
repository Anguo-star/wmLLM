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
│   │   ├── types.py              # TaskSpec / Observation / ActionChunk(ee_delta|ee_pose|joint_pos) / WorldState / AgentPolicy / EnvBackend
│   │   └── protocol.py           # ee_delta_mm_deg_v3 & 世界状态文本协议单源编解码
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
├── tools/data/                   # 离线数据处理、采样与纠错轨迹筛选 CLI（单向调用 wmllm）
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
| **真机离线回放** | **`offline_fineart`** | FineART 48 任务真机轨迹回放与精确 SO(3)/前缀插值几何评估（RL 轨道 A 底座） | 进程内纯 Python | `env/offline_fineart.py` | **已完成** |
| **单元测试环境** | **`mock`** | 纯 CPU 双臂确定性闭环测试与 CI 冒烟 | 进程内纯 Python | `env/mock.py` | **已完成** |
| **主力双臂物理仿真** | **`RoboTwin 2.0`**（`$WM_RUNTIME/simulators/robotwin`） | SAPIEN 双臂操作主基准 + RL 轨道 B 闭环交互环境（离线包 + 3D 资产统一收拢于 `$WM_RUNTIME`，复用原生 `mplib/curobo` `endpose/qpos` 控制与 PhysX 快照） | `stdio` JSON-RPC 或 `WebSocket` | `env/robotwin/{env.py, worker.py}` | **已完成** |
| **无头刚体因果先知** | **`bimanual_code`（无头 Trossen MuJoCo）** | **训练/RLVR 期专用因果动力学先知**：加载 FineART 同构 `trossen_dual_arm_SA.urdf`，Code-First 仅渲染首帧 $I_0$ 四视角图，中间步 0 渲染亚毫秒推演双臂刚体/铰接原语、树状反事实分叉与 $R_{\text{world}}+R_{\text{task}}$ 双重奖励（**推理部署期完全卸除**） | `stdio` JSON-RPC（`fineart-mujoco-py310`） | `env/bimanual_code/` | **Phase 5 核心** |
| **通用操作仿真扩展** | **`LIBERO` / `RoboDojo` / `ManiSkill3`** | 单臂/双臂开源基准泛化评测，直接复用通用 RPC Worker 底座 | `stdio` JSON-RPC 或 `WebSocket` | `env/libero/` + `env/rpc/server.py` | 预留槽位 |
| **自研双臂真机** | **FineART Trossen 双臂硬件** | 实验室真机任务执行与在线微调；边缘工控机跑硬件驱动（Interbotix / ROS2），`wmLLM` 主控零 ROS 依赖 | 远程 `WebSocket + msgpack_numpy` | `env/remote.py` ↔ 边缘端薄 `EnvServer` | Phase 6 模板 |
| **开源真机生态** | **`HuggingFace LeRobot` / `Dora-rs`** | 直接复用 `LeRobot` (`Robot` / `HILSerlRobotEnv`) 现成 50~100Hz 伺服、多相机同步与手柄人工接管信号，支撑真机执行与真机 HIL-RL | 远程 `WebSocket + msgpack_numpy` | `env/remote.py` ↔ `LeRobot EnvServer` | Phase 6 模板 |

---

### 3.3 SFT 与强化学习（RL）训练框架后端（`wmllm/trainer/backends/`）

- **统一训练契约**：所有训练后端共享同一套 `wmllm/dataset` 单源协议渲染、同一套纯函数无状态 `wmllm/reward` 打分器与 `wmllm/workflow` 轨迹采样协议，YAML 中切换 `backend: swift | areal | verl` 即可迁移。

| 类别 | 目标后端 | 用途与适用场景 | 核心复用机制 | `wmLLM` 适配模块 | 状态 |
| --- | --- | --- | --- | --- | --- |
| **SFT + 轻量单轮 RL** | **`ms-swift` / `Megatron-SWIFT`** | 1. PyTorch BF16 与 Megatron FP8 高吞吐多模态 SFT（含 `num_loss`）；<br>2. **零 Ray 依赖的轻量 GRPO RL**（直接支撑单轮离线动作 RLVR 与**仅首帧 $I_0$ 多步语言因果轨迹内化 RLVR**） | 数据集注册桥 + 薄 ORM Reward 插件直调 `wmllm.reward` | `trainer/backends/swift/{sft.py, rl.py, orm_plugin.py}` | **已完成** |
| **异步多轮闭环 RL** | **`AReaL-v2`**（`areal==2.1.2` 锁定包） | SGLang 异步推理 + FSDP/Megatron 训练 + Ray 调度，主力支撑**多轮仿真/真机闭环 Agentic RL**（轨道 B）及大规模异步单轮/多步 RLVR | `AsyncEpisodeDriver` + `RolloutWorkflow` 桥接 | `trainer/backends/areal/` | **已完成** |
| **通用 RL 扩展对比** | **`verl` / `RLinf`** | 预留可替换分布式 RL 槽位（如 `verl + LMCache` 多轮长上下文前缀复用，或 `RLinf` 连续 VLA-RL 横向对比） | 实现统一 `RLBackend` 接口，直接复用 `wmllm.reward` 与 `wmllm.env` | `trainer/backends/verl/` | 预留槽位 |

---

## 4. 总体执行顺序（融合“无头刚体执行轨迹内化”双层范式）

核心闭环逻辑：**在已完成 `wmllm/` 训评执底座（Phase 0–4）之上，新增 Phase 5“具身执行轨迹内化（Embodied Execution-Trace Internalization）”——在训练与 RLVR 期利用同构 Trossen 无头刚体物理引擎（仅渲染首帧 $I_0$，中间 0 渲染）极速合成树状反事实 CoT 并提供双重可验证因果奖励（$R_{\text{world}} + R_{\text{task}}$），将刚体几何与双臂协同动力学蒸馏进 VLM 语言空间 `<think>`；在推理部署期彻底卸除代码解释器与视频生成模型，仅凭视觉观测 + 语言空间前向推演完成 System 2 慢思考规划，并向下无缝驱动 System 1（`ee_delta_mm_deg_v3` 快动作块或外部连续 VLA）**；最后在 Phase 6 统一完成单步/多步因果评测、防遗忘总表与真机边缘接入。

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
Phase 5 [下一步]  无头双臂刚体因果引擎 (Code-First 仅首帧 I_0) + 树状反事实 CoT 合成 + (R_world + R_task) 语言轨迹内化 RLVR
   │
   ▼
Phase 6 [收口层]  单步/多步世界状态与因果推演评测 (state_predict) + VQA 防遗忘与对比总表 (compare) + 真机快慢思考边缘接入模板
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

### Phase 5 · 无头双臂刚体因果引擎与“执行轨迹内化” SFT / RLVR（核心创新闭环）

> **对照项目原始终极目标的 5 项一致性硬约束（杜绝偏离主线或沦为孤立合成玩具）**：
> 1. **坚持“同一个 VLM、统一语言输出空间”（不退化为依赖外部小模型的割裂分层系统）**：快思考（空 `<think></think>` + `ee_delta_mm_deg_v3` `steps`）与慢思考（结构化因果推演 `<think>...</think>` + 当前首段 `ee_delta_mm_deg_v3` `steps`）始终由**同一个 VLM 权重**原生输出并直接控臂；外部连续 VLA（`LaWAM / OpenPI`）仅作同台对比或可选插件，绝非前置依赖。
> 2. **打通“起点多步前瞻”与“闭环中途真实反馈核验 & 快慢自适应切换”**：绝不只训“看首帧 $I_0$ 一口气开环脑补到底”。无头引擎同时合成两类互补样本：
>    - **起点/阶段切点慢规划**（看 $I_0$ 在 `<think>` 内前瞻推演 2–4 个状态节点排除反事实死路，输出第 1 阶段 `steps`）；
>    - **闭环中途事件重锚（Event-Triggered Sparse Render）**：在关键接触/注入扰动步渲染单张新观测 $I_t$，若与上步预期 $\hat{s}_t$ 一致则走 **FAST（空 `<think>`）** 低延迟直出下一段动作；若偏离预期（夹空/滑移/限位 `feedback`）则自动唤醒 **SLOW（`<think>{diagnosis + replan}</think>`）** 推翻旧计划并纠错。
> 3. **用“本体坐标锚定差分”弥合“定性关系强、定量 `dx/dy/dz` 弱”的鸿沟**：慢思考原语**不引用特权 `obj_id`**，统一通过视觉可观测的基座 `cm` 空间几何锚点与可供性面寻址；并在 `<think>` 末尾将“目标抓取部位锚点”与输入 Prompt 中的精确 `robot_state` 当前末端坐标做显式相对位移对齐，配合 `fineart_num_loss` 直接拉升底层 `ee_delta` 定量精度。
> 4. **机器人构型与 `world_state_v1` 100% 同构**：直接加载已锁定的 FineART **`trossen_dual_arm_SA.urdf` + 四视角相机标定**（`$WM_RUNTIME/assets/fineart_geometry_20261130` + `$WM_RUNTIME/envs/fineart-mujoco-py310`），并在现有 `world_state_v1` `objects[]` 上原地向后兼容增补 4 个极简刚体要素（`zone/pos_cm`、`major_axis`、`grasp_part`、`stabilized_by`），不另起第二套状态协议。
> 5. **三源数据合流防视觉过拟合与遗忘**：无头刚体合成轨迹（负责反事实因果与双臂力学约束）必须与 **FineART 真机数据流**（`fineart_fast` + 伪决策点清洗后的真机状态账本，负责真实四相机视觉锚定）及 **`honey_vqa` 通用多模态流**（防灾难性遗忘）按配比混训，最终不仅在 4 大刚体反事实基准验收，更要在 **FineART 真机留出集与 `RoboTwin 2.0` 真实 3D 物体闭环**上验证跨环境增益。

#### `5.1` 量化几何锚点状态协议与接地双臂技能原语契约（`wmllm/api/` + `configs/protocols/state/`）
- [ ] 在 `wmllm/api/{types.py, protocol.py}` 与 `configs/protocols/state/world_state_v1/` 中冻结带 4 维刚体几何锚点的 `WorldState` 编解码器及多步因果思维链格式：`<think>{"state_0": ..., "plan": [{"skill": ..., "pred_state": ...}, ...]}</think>{"progress": ..., "steps": [...]}`
- [ ] 定义 7 类接地双臂参数化技能原语契约：`grasp`、`place`、`hold_stabilize`、`handover`、`articulate`、`push_clear`、`simultaneous`（全部通过工作台 `cm` 坐标/分区与可供性面寻址，零特权 ID 泄露），并提供单源语法解析与校验单测

#### `5.2` 无头 Trossen 双臂 MuJoCo 引擎与“Code-First, Render-Once ($I_0$)”4 大反事实基准（`wmllm/env/bimanual_code/` + `tools/data/`）
- [ ] 在隔离环境 `fineart-mujoco-py310` 下实现轻量无头双臂刚体/单自由度铰链引擎 `wmllm/env/bimanual_code/`（通过现有 `stdio` JSON-RPC 暴露，主进程零 MuJoCo 依赖），内置 Trossen 双臂 IK 可达域、双臂碰撞、抓取部位遮挡、未扶稳滑移与偏心倾覆物理判定（单原语推演 `< 2 ms`）
- [ ] 构建 **4 个最小闭环双臂刚体反事实基准场景**：
  1. `handover_reorient`（跨区换手与朝向重整：测试单臂可达域极限 + 抓取面遮挡跨 3 步前瞻）；
  2. `hold_and_pull`（单手按压扶稳 + 单手开盖/拉抽屉：测试摩擦滑移双臂力学协同反事实）；
  3. `obstacle_deconfliction`（障碍物推离腾挪 + 左右臂中线交叉避让排序）；
  4. `simultaneous_lift`（偏心长杆/宽托盘双臂同步平衡抬升：测试单手倾覆力矩约束）
- [ ] 实现离线合成工具 `tools/data/synthesize_bimanual_causal_traces.py`：**仅在 $t=0$ 渲染一次四视角静态首帧 $I_0$**（域随机化桌面/物体颜色），后续全无头极速分叉合成“正向成功链 + 4 类反事实失败诊断反思 CoT + 执行期突发滑移重规划样本”，直出 `sft_chat.jsonl`（接入 `chat_files` SFT 混训）与 RLVR `manifest.jsonl`；同步交付直观版 `wmllm/env/bimanual_code/README.md`

#### `5.3` 双重可验证因果奖励（$R_{\text{world}} + R_{\text{task}}$）与零渲染轨迹内化 RLVR（`wmllm/reward/causal_trace.py`）
- [ ] 实现无状态因果轨迹打分器 `wmllm/reward/causal_trace.py`（`score_causal_trace` / `score_causal_trace_group`）：模型仅看 `(首帧四图 I_0, 任务目标 G)` 在单轮内自回归输出完整多步状态-技能推演链 $\tau = (\hat{s}_0 \to a_1 \to \hat{s}_1 \dots \to a_K \to \hat{s}_K)$，无头引擎后台同步步进 $(a_1 \dots a_K)$ 产出解耦双奖励：
  - **$R_{\text{world}}$（世界推演保真度奖励）**：逐步比对 $\hat{s}_t$ 与真实物理步进状态 $s_t$（位置分区、朝向、夹持部位、是否滑移/碰撞/倾覆），严惩“动作实际撞了但在 CoT 里脑补成功”的动力学幻觉；
  - **$R_{\text{task}}$（任务达成与安全效率奖励）**：考核最终物理目标达成度、冗余步数惩罚及碰撞/跌落安全硬门控
- [ ] 挂载至 `wmllm/trainer/backends/swift/orm_plugin.py`（新增 `WmCausalTraceORM`，零 Ray 依赖即可跑高吞吐单轮 GRPO 内化多步物理法则）与 `AReaL-v2` 配置配方 `configs/training/rl/bimanual_causal_grpo_smoke.yaml`，验证推理期 **0 代码解释器、0 视频生成** 下的内化推演闭环

---

### Phase 6 · 单步/多步世界状态评测、VQA 防遗忘总表与真机快慢思考边缘接入

#### `6.1` 单步与多步世界推演客观评测（`wmllm/eval/state_predict.py`）
- [ ] 基于升级后的 `world_state_v1` 盲测集，自动化评测单步 `DESCRIBE`（夹持状态、几何锚点、空间关系 F1、遮挡诚实报空率）、`COMPARE`（9 类动作结果宏 F1 与混淆矩阵）与 `PREDICT`（同图异动 `fork_group_id` 因果区分度）
- [ ] 支持在 4 大双臂刚体反事实基准上评测**仅看首帧 $I_0$ 的多步状态追踪准确率（Step-wise State Fidelity）与一次规划物理执行成功率**，同台横向对比 `direct`（纯快思考）、`predict_replan`（内化语言世界模型，0 外部模拟）与 `lookahead`（显式影子仿真上界）

#### `6.2` 通用多模态防遗忘与多 Checkpoint 横向对比（`vqa_guard.py` + `compare.py`）
- [ ] 实现 `wmllm/eval/vqa_guard.py`（轻量通用 VQA 与空间理解防退化抽测）与 `wmllm/eval/compare.py`（聚合 FineART 离线动作、4 大双臂多步因果推演、RoboTwin 2.0 仿真闭环、通用 VQA 四维 `summary.json`，一键输出 Markdown/HTML 对比总表）

#### `6.3` 真机边缘端快慢思考极简接入模板（`examples/real_robot/`）
- [ ] 提供约 100 行开箱即用的边缘端 `WebsocketEnvServer` 参考模板（示范包装 **FineART Trossen 双臂驱动** 与 **`LeRobot` `Robot/HILSerlRobotEnv`**），支持在任务起始、阶段切换或主从跟踪误差突增（Stall）时唤醒内化 System 2 慢思考重规划，日常阶段走高频 System 1 动作块执行。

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
