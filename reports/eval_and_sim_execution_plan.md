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
│   ├── agent/                    # 【新增】轻量具身智能体编排、显式未来预演与策略后端适配
│   │   ├── agent.py              # 任务理解、WorldState 记忆、三种模式（direct | predict_replan | lookahead）
│   │   ├── world_model.py        # 显式未来预演器（VLM 语言推演 / 外部视觉 WM 未来帧生成 / 影子物理仿真试演）
│   │   ├── registry.py           # create_agent() 统一工厂
│   │   ├── serve.py              # 反向暴露为标准 WebSocket Policy Server（无缝接入 RoboTwin / OpenPI / LeRobot 客户端）
│   │   └── backends/             # 可插拔推理与外部 VLA/WAM 适配
│   │       ├── openai_api.py     # SGLang / vLLM / ms-swift deploy / 云端大模型 API（多模态 HTTP/SSE）
│   │       └── ws_policy.py      # OpenPI / LaWAM / starVLA / XPolicyLab（WebSocket + msgpack_numpy）
│   ├── env/                      # 仿真与真机环境适配层
│   │   ├── registry.py           # register_env / create_env
│   │   ├── guard.py              # 【新增】薄安全护栏（越界拦截、异常转自然语言 feedback、人工接管 intervened 透传）
│   │   ├── mock.py               # 纯 CPU 确定性双臂回归环境
│   │   ├── offline_fineart.py    # 真机离线回放与纯几何轨迹误差引擎（零仿真依赖）
│   │   ├── remote.py             # 【新增】跨机器/跨容器通用远程环境客户端（对接真机边缘端或远程仿真服）
│   │   ├── rpc/                  # 轻量通信底座：stdio JSON-RPC（client.py / server.py）+ WebSocket（ws.py / msgpack_numpy.py）
│   │   ├── robotwin/             # RoboTwin 2.0 薄封装：env.py + worker.py（直接调原生 endpose/qpos 控制）
│   │   └── libero/               # LIBERO / 通用操作仿真扩展槽位
│   ├── workflow/                 # 同步/异步闭环执行流（EpisodeRunner / AsyncEpisodeDriver / ContextWindow / TrajectorySink）
│   ├── reward/                   # 纯函数可验证 RL 奖励与 GRPO 组过滤（与 eval 严格解耦）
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

---

## 3. 三维度可插拔后端全景清单与适配契约

通过统一最小接口，三个维度的后端均可独立替换、组合复用，不侵入核心业务逻辑：

### 3.1 推理引擎、VLA 与世界动作模型（WAM）后端（`wmllm/agent/`）

- **统一调用契约**：`AgentPolicy.act(obs, task, history) -> ActionChunk`（内部同时支持语言协议动作与连续张量动作块 `ee_delta / ee_pose / joint_pos`）。
- **双向互通能力**：既可作为 **Client** 调用下方任意后端，也可通过 `wmllm/agent/serve.py` 作为 **Server** 对外提供标准 `WebSocket + msgpack_numpy` 策略服务。

| 类别 | 目标后端 | 用途与定位 | 通信协议 | `wmLLM` 适配模块 | 状态 |
| --- | --- | --- | --- | --- | --- |
| **本地/集群 VLM 推理** | **`SGLang`** | 主力高吞吐多模态推理服务（支持前缀缓存，已在 `areal-py312` 验证 `Qwen3.5-9B`） | OpenAI Multimodal HTTP / SSE | `agent/backends/openai_api.py` | 已验证（迁入 `agent/`） |
| **本地/集群 VLM 推理** | **`vLLM` / `ms-swift deploy`** | SFT / LoRA Checkpoint 本地一键拉起与推理对比 | OpenAI Multimodal HTTP / SSE | `agent/backends/openai_api.py` | 已支持 |
| **云端/自建大模型** | **OpenAI / Gemini / Claude / MaaS** | 零样本能力上界基线、高层复杂任务拆解、世界状态自动标注 | OpenAI Multimodal HTTP / SSE | `agent/backends/openai_api.py` | 已支持 |
| **外部 WAM / VLA** | **`LaWAM` / `starVLA`**（`../LaWAM`） | 潜空间视觉子目标 + 动作块世界动作模型，同台闭环对照或作子策略执行器 | `WebSocket + msgpack_numpy` | `agent/backends/ws_policy.py` | Phase 2 接入 |
| **外部 VLA** | **`OpenPI`（$\pi_0 / \pi_{0.5} / \pi_0\text{-FAST}$）** | 社区标准通用双臂 VLA 基线即插即用 | `WebSocket + msgpack_numpy` (`infer`) | `agent/backends/ws_policy.py` | Phase 2 接入 |
| **策略评测生态** | **`XPolicyLab`（40+ 策略集）** | **双向适配**：可调用其策略服务；也可把 `wmLLM` 暴露给 `RoboTwin / RoboDojo` 原生评测脚本直接评测 | `WebSocket + msgpack_numpy` (`WsModelClient`) | `ws_policy.py` + `agent/serve.py` | Phase 2 接入 |
| **外部世界模型 / VLA** | **`ContextWorld` / 视觉视频 WM / `ShadowSim`** | **显式未来预演 (`FutureSimulator`)**：输入 `(当前帧, 候选动作)` 生成未来画面/状态供 `lookahead` 审阅择优（已原生支持 VLM `PREDICT`、外部视觉 WM 与 `RoboTwin 2.0` SAPIEN 3.0 `physx_system` 物理快照试演） | `WebSocket + msgpack_numpy` / `EnvBackend` | `agent/world_model.py` + `env/robotwin/worker.py` | **已完成** |

---

### 3.2 仿真器与真机执行环境后端（`wmllm/env/`）

- **统一环境契约**：`EnvBackend`（`reset(task) -> Observation`、`step(ActionChunk) -> StepOutcome`、`close()`），外包一层极薄 `EnvGuard` 统一处理安全限幅、报错转自然语言 `feedback` 与人工接管标记 `intervened`。
- **双模轻量隔离通信**：同机多进程仿真使用 **标准库 `stdio` JSON-RPC**（零端口冲突、零额外依赖）；跨容器仿真与真机边缘端使用 **`WebSocket + msgpack_numpy`**（毫秒级多视角图像传输）。

| 类别 | 目标后端 | 用途与定位 | 隔离与传输方式 | `wmLLM` 适配模块 | 状态 |
| --- | --- | --- | --- | --- | --- |
| **真机离线回放** | **`offline_fineart`** | FineART 48 任务真机轨迹回放与精确 SO(3)/前缀插值几何评估（RL 轨道 A 底座） | 进程内纯 Python | `env/offline_fineart.py` | **已完成** |
| **单元测试环境** | **`mock`** | 纯 CPU 双臂确定性闭环测试与 CI 冒烟 | 进程内纯 Python | `env/mock.py` | **已完成** |
| **主力双臂物理仿真** | **`RoboTwin 2.0`**（`../RoboTwin_lawam`） | SAPIEN 双臂操作主基准 + RL 轨道 B 闭环交互环境（直接复用其原生 `mplib/curobo` `endpose/qpos` 控制） | `stdio` JSON-RPC 或 `WebSocket` | `env/robotwin/{env.py, worker.py}` | Phase 3 接入 |
| **通用操作仿真扩展** | **`LIBERO` / `RoboDojo` / `ManiSkill3`** | 单臂/双臂开源基准泛化评测，直接复用通用 RPC Worker 底座 | `stdio` JSON-RPC 或 `WebSocket` | `env/libero/` + `env/rpc/server.py` | 预留槽位 |
| **自研双臂真机** | **FineART Trossen 双臂硬件** | 实验室真机任务执行与在线微调；边缘工控机跑硬件驱动（Interbotix / ROS2），`wmLLM` 主控零 ROS 依赖 | 远程 `WebSocket + msgpack_numpy` | `env/remote.py` ↔ 边缘端薄 `EnvServer` | Phase 5 模板 |
| **开源真机生态** | **`HuggingFace LeRobot` / `Dora-rs`** | 直接复用 `LeRobot` (`Robot` / `HILSerlRobotEnv`) 现成 50~100Hz 伺服、多相机同步与手柄人工接管信号，支撑真机执行与真机 HIL-RL | 远程 `WebSocket + msgpack_numpy` | `env/remote.py` ↔ `LeRobot EnvServer` | Phase 5 模板 |

---

### 3.3 SFT 与强化学习（RL）训练框架后端（`wmllm/trainer/backends/`）

- **统一训练契约**：所有训练后端共享同一套 `wmllm/dataset` 单源协议渲染、同一套纯函数无状态 `wmllm/reward` 打分器与 `wmllm/workflow` 轨迹采样协议，YAML 中切换 `backend: swift | areal | verl` 即可迁移。

| 类别 | 目标后端 | 用途与适用场景 | 核心复用机制 | `wmLLM` 适配模块 | 状态 |
| --- | --- | --- | --- | --- | --- |
| **SFT + 轻量单轮 RL** | **`ms-swift` / `Megatron-SWIFT`** | 1. PyTorch BF16 与 Megatron FP8 高吞吐多模态 SFT（含 `num_loss`）；<br>2. **零 Ray 依赖的轻量 GRPO RL**（单轮离线动作 RLVR 与世界状态预测 RL 快速迭代） | 数据集注册桥 + 薄 ORM Reward 插件直调 `wmllm.reward` | `trainer/backends/swift/{sft.py, rl.py}` | SFT **已完成**；<br>GRPO Phase 4 补齐 |
| **异步多轮闭环 RL** | **`AReaL-v2`**（`../AReaL-v2`） | SGLang 异步推理 + FSDP/Megatron 训练 + Ray 调度，主力支撑**多轮仿真/真机闭环 Agentic RL**（轨道 B）及大规模异步轨道 A | `AsyncEpisodeDriver` + `RolloutWorkflow` 桥接 | `trainer/backends/areal/` | 轨道 A 已就绪；<br>轨道 B Phase 4 连通 |
| **通用 RL 扩展对比** | **`verl` / `RLinf`** | 预留可替换分布式 RL 槽位（如 `verl + LMCache` 多轮长上下文前缀复用，或 `RLinf` 连续 VLA-RL 横向对比） | 实现统一 `RLBackend` 接口，直接复用 `wmllm.reward` 与 `wmllm.env` | `trainer/backends/verl/` | 预留槽位 |

---

## 4. 重新规划的总体执行顺序

调整核心逻辑：**先把 `wmllm/agent/` 与双向策略协议立起来（Phase 2），再接仿真/真机环境闭环（Phase 3），随后打通双后端 RL 与纠错数据飞轮（Phase 4），最后补齐状态预测评测、VQA 防遗忘总表与真机边缘接入模板（Phase 5）**。这样 Phase 3 仿真闭环一落地，就能同时跑原生 VLM、慢思考世界模型推演以及外部 `LaWAM / OpenPI` 基线，无需返工。

```text
Phase 0 [已完成]  wmllm/ 单根包架构收敛
   │
   ▼
Phase 1 [已完成]  FineART 客观离线物理评测 (wmllm/eval) + 5 层硬门控 RL 奖励解耦 (wmllm/reward) + Qwen3.5-9B 基线
   │
   ▼
Phase 2 [已完成]  统一动作/状态契约 + 轻量具身 Agent 核心 (快直出 & 慢推演) + 双向策略后端适配 (OpenAI HTTP + OpenPI/LaWAM WS)
   │
   ▼
Phase 3 [已完成]  极薄环境护栏 (EnvGuard) + 双模 RPC 底座 (stdio/WS) + RoboTwin 2.0 仿真闭环执行与评测
   │
   ▼
Phase 4 [已完成]  多后端可切换 RL (补齐 ms-swift GRPO + 连通 AReaL-v2 仿真闭环 RL) + 失败/接管恢复轨迹数据飞轮
   │
   ▼
Phase 5 [下一步]  世界状态推演评测 (DESCRIBE/COMPARE/PREDICT) + VQA 防遗忘与多模型对比总表 + 真机边缘端接入模板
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

#### `4.2` `AReaL-v2` 轨道 B 仿真闭环 RL 连通 + 失败/接管纠错轨迹飞轮
- [x] 对接 `configs/training/rl/robotwin_smoke.yaml`、`default_smoke_tasks("robotwin")`、`WmVlmRolloutWorkflow`（内建 `EnvGuard` 护栏）与 `wmllm/env/robotwin/worker.py`
- [x] 增强 `wmllm.workflow.TrajectorySink`（支持按需落盘多视角图像帧 `save_frames=True`），实现 `tools/data/extract_recovery_trajectories.py` 自动筛选“越界/报错/人工干预/预演重采 → 修正成功”高价值片段，并导出可直接被 `wmllm.dataset.chat_files` 加载混训的多模态样本 `recovery_sft_chat.jsonl`；同步升级直观版 `wmllm/{trainer,reward,eval}/README.md`
- **验收标准**：单测与闭环 rollout → 纠错样本提取 → `chat_files` 直读验证全通。（**已验收**：39/39 核心单测全通）

---

### Phase 5 · 世界状态预测评测、VQA 防遗忘总表与真机边缘接入模板

#### `5.1` 世界状态与因果推演评测（`wmllm/eval/state_predict.py`）
- [ ] 基于 `world_state_v1` 锁定盲测窗口，自动化评测 `DESCRIBE`（夹持状态、空间关系 F1、遮挡诚实报空率）、`COMPARE`（动作结果分类宏 F1）与 `PREDICT`（看当前帧+动作预测未来状态准确率及同图异动因果区分度）

#### `5.2` 通用多模态防遗忘与多 Checkpoint 横向对比（`vqa_guard.py` + `compare.py`）
- [ ] 实现 `wmllm/eval/vqa_guard.py`（轻量通用 VQA 与空间理解防退化抽测）与 `wmllm/eval/compare.py`（聚合离线动作、仿真闭环、状态预测、通用 VQA 四维 `summary.json`，一键输出 Markdown/HTML 对比总表）

#### `5.3` 真机边缘端极简接入模板
- [ ] 提供约 100 行开箱即用的边缘端 `EnvServer` 参考模板（分别示范包装 **FineART Trossen 双臂驱动** 与 **`LeRobot` `Robot/HILSerlRobotEnv`**），主控侧直接通过 `wmllm/env/remote.py` 连接即可零改动复用整套 Agent 执行、闭环评测与轨迹采集管线。

---

## 6. 进度日志

| 日期 | 阶段 | 状态 | 备注 |
| --- | --- | --- | --- |
| 2026-12-07 | Phase 0 目录收敛 | 已完成 | 收拢至 `wmllm/` 单根包，核心单测全通 |
| 2026-12-07 | Phase 1 离线评测与 RL 奖励解耦 | 已完成 | 完成 `group-6` 192 条均衡验证集、`Qwen3.5-9B` 客观物理评测基线、5 层防作弊 RL 奖励（0/192 倒挂）与精简版 README |
| 2026-12-08 | 训评执一体化架构与后端清单升级 | 已完成 | 明确极简轻耦合定位，增补 `wmllm/agent/`、三维度可插拔后端全景清单与 `Phase 2 → Phase 5` 新执行顺序 |
| 2026-12-08 | Phase 2 轻量具身 Agent 与双向策略适配 | 已完成 | 完成 `ActionChunk/WorldState`、`msgpack_numpy` + 纯标准库 RFC 6455 WS、`EmbodiedAgent`（`direct`/`predict_replan`/`lookahead`）及兼容 `OpenPI/LaWAM/XPolicyLab` 的 `WebsocketAgentServer` |
| 2026-12-08 | Phase 3 环境护栏、RPC 底座与 RoboTwin 闭环 | 已完成 | 完成 `EnvGuard`、`StdioJsonRpcServer`、`remote.py`、`robotwin/worker.py`（含 SAPIEN PhysX 快照回滚）、`sim_closed_loop.py` 及 `scripts/run/*`；36/36 单测与真实 `RoboTwin 2.0` 闭环实测全通 |
| 2026-12-08 | Phase 4 双后端 RL 与纠错数据飞轮 | 已完成 | 完成 `ms-swift` GRPO 适配 + `WmFineArtORM` 插件、`AReaL-v2` `RoboTwin` 闭环 RL 连通、`extract_recovery_trajectories.py`（直通 `chat_files` SFT 数据源）及全模块直观版 README 对齐 |
