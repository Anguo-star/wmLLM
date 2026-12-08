# wmLLM 目录收敛、物理仿真闭环与统一评测执行计划

> 遵循工程四原则：**简洁性 · 可读性 · 可复用 · 可扩展**。  
> 本文档作为 **目录重构（Step 0）+ 方向 1（物理仿真闭环 Worker 与轨道 B 底座）+ 方向 2（解耦式统一评测体系）** 的持久化执行清单，每完成一项即更新勾选状态与验收记录。

---

## 0. 目标架构与依赖约束（对标 `AReaL-v2/areal`）

核心 Python 代码统一收进单根包 `wmllm/`，根目录精简为 **8 个目录**，彻底消除多框架 `PYTHONPATH` 撞名、`env_runtime` vs `environments` 歧义与双 `backends` 冲突：

```text
wmLLM/
├── wmllm/                        # 唯一核心 Python 包（零顶层撞名）
│   ├── api/                      # 不可变契约与协议（零外部依赖）
│   │   ├── types.py              # TaskSpec / Observation / ActionBatch / EpisodeRecord / EnvBackend Protocol
│   │   └── protocol.py           # ee_delta_mm_deg_v3 渲染、解析与安全限幅
│   ├── dataset/                  # 跨阶段共享数据集与单源渲染（FineARTFastDataset）
│   ├── loss/                     # 自定义损失插件（num_loss_*）
│   ├── env/                      # 交互与仿真环境（原 env_runtime/backends/ + 新增 worker）
│   │   ├── registry.py           # register_env / create_env
│   │   ├── mock.py               # 纯 CPU 双臂测试环境
│   │   ├── offline_fineart.py    # 轨道 A：零仿真 FineART 确定性环境
│   │   ├── rpc/                  # 通用进程隔离 JSON-RPC（client.py + server.py）
│   │   ├── robotwin/             # RoboTwin 高内聚：env.py（客户端）+ worker.py（隔离服务端）
│   │   └── libero/               # LIBERO 预留：env.py + worker.py
│   ├── reward/                   # 校验与奖励（Eval / RL 共用校验器）
│   │   ├── verifier.py           # Terminal / StagedProgress / OfflineFineART
│   │   └── reward.py             # RewardComposer / GRPO 组过滤
│   ├── workflow/                 # 多轮闭环执行流（Eval / RL / 真机共用）
│   │   ├── context.py            # ContextBudget / ContextWindow
│   │   ├── runner.py             # 同步闭环 EpisodeRunner
│   │   ├── driver.py             # 异步多轮 AsyncEpisodeDriver
│   │   └── sink.py               # TrajectorySink 轨迹落盘
│   ├── trainer/                  # 训练入口 + 框架后端适配（合并原 trainer/ + backends/）
│   │   ├── sft.py                # 原 trainer/trainer_sft.py
│   │   ├── rl.py                 # 原 trainer/trainer_rl.py
│   │   └── backends/             # 外部训练框架适配（base.py + swift/ + areal/ + verl/）
│   └── eval/                     # 方向 2：解耦式统一评测套件（复用 workflow/ + env/）
│       ├── client.py             # 统一推理客户端（vLLM / SGLang / OpenAI API / Mock）
│       ├── fineart_offline.py    # 2.1 FineART 离线定量动作评测 + Badcase HTML
│       ├── sim_closed_loop.py    # 1.2 仿真闭环评测入口 + B0 基线
│       ├── state_predict.py      # 2.2 状态预测 / 阶段切换评测
│       ├── vqa_guard.py          # 2.3 通用 VQA 防遗忘回归
│       └── compare.py            # 多 checkpoint 横向对比表
│
├── tools/                        # 纯离线 CLI 工具（只单向 import wmllm，绝不被反向依赖）
│   └── data/                     # FineART 采样、FK 转换、证据导出、RLVR manifest、纠错轨迹筛选
├── configs/                      # 协议、数据准备、分阶段训练/评测配方（对外路径不变）
├── scripts/                      # 云启动与运维脚本（对外入口不变）
├── environments/                 # 保留原名：各技术栈 Python 依赖锁与云启动文档（零业务代码）
├── reports/                      # 方案文档与本执行计划
├── examples/                     # 单条真实数据样例
└── tests/                        # 按域单元测试
```

### 严格单向依赖与隔离约束（零循环、零污染）

```text
configs/ + scripts/
        │
        ├──► wmllm.trainer (sft, rl + backends/{swift,areal,verl}) ──► dataset / loss / env / reward / workflow / api
        └──► wmllm.eval    (offline, sim, state, vqa, compare)     ──► dataset / env / reward / workflow / api
tools/  ───────────────────────────────────────────────────────────► wmllm.*（单向，wmllm 永不 import tools）
```

- `wmllm/__init__.py` 与 `wmllm/env/__init__.py` 保持轻量无重依赖导入；`wmllm/env/rpc/server.py` 纯 Python 3.10+ 标准库实现，确保隔离仿真环境可直接 `python -m wmllm.env.robotwin.worker` 而不触发任何训练框架或 PyTorch 依赖。
- `EnvBackend` 抽象协议位于 `wmllm/api/types.py`，`wmllm/workflow` 仅依赖 `wmllm/api` 与 `wmllm/reward`，与 `wmllm/env` 彻底无循环依赖。

---

## 1. 总体执行顺序

```text
Step 0（目录收敛至 wmllm/） ──► 2.1（离线动作评测，先产出收益并沉淀推理客户端）
                            ──► 1.1（RPC Worker 底座 + RoboTwin Worker）
                            ──► 1.2（仿真闭环评测 + B0 基线）
                            ──► 1.3（RL 轨道 B 冒烟 + 失败-恢复轨迹筛选）
                            ──► 2.2（状态预测 / 阶段切换评测）
                            ──► 2.3（通用 VQA 防遗忘 + 多模型对比表）
```

---

## 2. 逐项任务清单与验收标准

### Step 0 · 目录结构重构（收敛至 `wmllm/` 单根包）
- [x] 创建 `wmllm/` 根包，拆分迁移 `env_runtime/` → `wmllm/{api, env, reward, workflow}`
- [x] 迁移 `dataset/` → `wmllm/dataset/`、`loss/` → `wmllm/loss/`
- [x] 合并 `trainer/` + `backends/` → `wmllm/trainer/`（含 `sft.py`, `rl.py`, `backends/{base.py, swift/, areal/, verl/}`）
- [x] 同步更新全仓 `import`、`scripts/train/run_{sft,rl}.sh`、`scripts/env/`、`tools/data/`、`tests/` 及各 README，保持 `environments/`、`configs/`、`scripts/` 对外启动命令不变
- [x] 修复 `wmllm/loss/num_loss_megatron.py` 在 `targets=None` 下的零权重对照臂单测失败
- **验收标准**：全量相关 `pytest` 100% 通过（97/97 passed + Swift 插件测试全通）；`run_rl.sh --dry-run` 与纯标准库隔离导入验证通过。

---

### 方向 2 · 解耦式统一评测体系

#### `2.1` FineART 离线定量动作评测套件（优先启动）
- [x] 实现 `wmllm/eval/client.py`：统一推理客户端（支持本地 vLLM / SGLang OpenAI-compatible HTTP 接口、远程 API、CPU 单测 `MockPolicyClient`），封装 4 视角图像编码、空/短 `<think>` 控制、超时重试与延迟统计（TTFT / 总耗时）
- [x] 锁定 episode-disjoint 的标准 FineART 验证清单导出（按任务均衡抽样，复用 `tools/data/export_fineart_rlvr_manifest.py` 逻辑并记录 manifest SHA256）
- [x] 实现 `wmllm/eval/fineart_offline.py`：复用 `wmllm.workflow.EpisodeRunner` + `wmllm.env.offline_fineart` + `wmllm.reward.OfflineFineARTVerifier`，并发批量评测并输出：
  - `predictions.jsonl`（逐样本原始回复、解析结果、各项误差与延迟）
  - `summary.json`（总表 + 分任务明细：首答解析率、越界率、首步/累计位置误差 mm 中位数/P95/均值、旋转误差 deg、夹爪幅值误差 mm 与开合三态符号 F1、活跃臂准确率、步数偏差 + 全 `wait` 零基线对照）
  - 单文件离线 Badcase HTML 审阅页（Top-K 误差样本四视角图 + GT/预测动作逐段对照）
- **验收标准**：纯 CPU 单测全过；对本地 `Qwen3.5-9B`（或现有 SFT checkpoint）跑通 100~300 条验证样本并产出首份 `summary.json` 与 Badcase HTML。（**已验收**：`wmllm/eval/` 严格汇报零主观权重的业界标准物理量，RL 分层硬门控打分独立收归 `wmllm/reward/`；在 `group-6` 均衡验证集 `N=192` / 48 任务 / 175 episodes 上：`Qwen3.5-9B` 零样本基线解析率 `17.7%`、越界率 `41.2%`、活跃臂准确率 `92.6%`、`1-Step L2 / Chunk ADE / Chunk FDE` 中位数 `19.80 / 19.80 / 21.17 mm`、`SO(3) Rot ADE` 中位数 `4.33°`、`Gripper ADE` 中位数 `4.03 mm`、夹爪三态宏 F1 `0.184`、TTFT 中位数 `180 ms`；独立 `wmllm.reward` 在同集上 `Oracle = 1.000`、`all-wait = 0.031 (max 0.05)`）

#### `2.2` 状态预测 / 阶段切换评测模块（衔接状态打标小批产出）
- [ ] 锁定固定盲测集（50~200 个经人工复核的真实/仿真窗口，遵循 `reports/semantic_state_and_counterfactual_data_design.html` 的 `world_state_v1` 字段）
- [ ] 实现 `wmllm/eval/state_predict.py`，独立评测三项能力：
  - `DESCRIBE`：物体夹持 `held_by` 准确率、受控 `relations` 三元组 F1、遮挡/不确定诚实报 `null` 召回率
  - `COMPARE`：`outcome_category` 宏 F1 + 混淆矩阵、伪决策点识别准确率
  - `PREDICT`：仅看当前帧 + 指定动作的未来状态预测准确率，对照“恒猜无变化 / 恒猜成功”基线，并统计同图不同动作（`fork_group_id`）的因果区分度
- **验收标准**：在样板测试集上跑通自动化打分并输出 `summary.json` + 单测覆盖。

#### `2.3` 通用 VQA / 空间理解防遗忘回归 + 多 Checkpoint 对比汇总
- [ ] 实现 `wmllm/eval/vqa_guard.py`：锁定 200~500 条轻量通用多模态回归子集（Honey VQA 留出子集 + 基础空间关系题），复用 `wmllm/eval/client.py` 一键抽测
- [ ] 实现 `wmllm/eval/compare.py`：读取多个 checkpoint 的评测目录（`2.1 / 2.2 / 2.3 / 1.2` 的 `summary.json`），一键生成 Markdown + HTML 横向对比总表
- **验收标准**：单测验证聚合与缺失维度容错；传入任意两份评测产物可生成完整对比表。

---

### 方向 1 · 物理仿真闭环 Worker + 评测 / 纠错底座（轨道 B）

#### `1.1` 通用 JSON-RPC Worker 服务端底座 + `wmllm/env/robotwin/worker.py`
- [ ] 实现 `wmllm/env/rpc/server.py`：纯 Python 3.10+ 标准库 stdin/stdout 换行 JSON-RPC 服务端底座（接管 `reset / step / close`、重定向仿真器杂日志到 stderr 防止污染通信流、异常规范化为 JSON error），任何新仿真器直接复用
- [ ] 实现 `wmllm/env/robotwin/worker.py`（在隔离仿真 Python 环境中运行）：
  - 将 `ee_delta_mm_deg_v3` 动作段映射为 RoboTwin 可执行动作（IK、限幅安全拦截、某步失败跳过剩余步并生成可读 `feedback`）
  - 渲染标准多视角图像并读取本体状态（`position_mm / quaternion_xyzw / carriage_mm`）
  - 导出标准化 `privileged_state`（`approach_score / grasped / lifted / placed / task_success`）对接 `wmllm.reward.StagedProgressVerifier`
- **验收标准**：纯 CPU 下用虚拟 worker 单测验证 RPC 协议、错误恢复与超时强杀；在隔离仿真环境下跑通至少 1 个任务的 `reset → step → close` 全链路，进程退出无残留。

#### `1.2` 仿真闭环评测入口 + 官方 nanoAstra（B0）最小基线复现
- [ ] 实现 `wmllm/eval/sim_closed_loop.py`：复用 `wmllm/eval/client.py` + `wmllm.workflow.EpisodeRunner` + `wmllm.env.robotwin`，支持单命令多任务、多种子闭环评测，输出成功率、分阶段进度、平均轮数、解析失败恢复率与步均延迟
- [ ] 按 `reports/experiments/nanoastra_fineart_reproduction_plan.json` 跑通 B0 最小闭环对照（先 1 任务功能验证 → 扩展多任务），记录基线指标
- **验收标准**：同一评测入口可一键切换跑 B0 与自训 SFT / RL checkpoint，并输出与 `2.3` 兼容的 `summary.json`。

#### `1.3` RL 轨道 B 冒烟连通 + 失败-恢复轨迹采集筛选
- [ ] 使用 `configs/training/rl/robotwin_smoke.yaml` 对接 `wmllm/env/robotwin/worker.py`，跑通 `scripts/train/run_rl.sh --dry-run` 与最小单任务 rollout
- [ ] 启用 `wmllm.workflow.TrajectorySink` 落盘闭环轨迹 JSONL，新增轻量筛选脚本（`tools/data/extract_recovery_trajectories.py`）提取“失败/偏斜 → 反馈 → 修正成功”的多轮纠错片段
- **验收标准**：产出可回放的闭环轨迹 JSONL 与筛选后的纠错样本统计报告，单测通过。

---

## 3. 进度日志

| 日期 | 步骤 | 状态 | 备注 |
| --- | --- | --- | --- |
| 2026-12-07 | 规划定稿 | 已完成 | 确认采用 `wmllm/` 单根包架构（对标 `AReaL-v2/areal`），按 `Step 0 → 2.1 → 1.1 → 1.2 → 1.3 → 2.2 → 2.3` 逐项推进 |
| 2026-12-07 | Step 0 目录收敛 | 已完成 | 收拢至 `wmllm/{api,dataset,loss,env,reward,workflow,trainer,eval}`，修复 `num_loss_megatron.py` 零权重单测，97 项核心单测全通 |
| 2026-12-07 | Step 2.1 离线定量评测 | 已完成 | 完成 `wmllm/eval/{client.py,fineart_offline.py}` 与均衡验证清单导出（`group-6` 192 条 / 48 任务 / 175 episodes），跑通 `Qwen3.5-9B` SGLang 零样本基线与单文件离线 `badcases.html` |
