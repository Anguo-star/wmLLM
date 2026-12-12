# 无头物理仿真 × 配对因果 CoT SFT × 在线物理 RLVR：完整技术原理、可视化实证与老板自查验收手册

> [!IMPORTANT]
> **先给最直观的入口与结论**
> - **离线交互式可视化主看板（强烈推荐下载双击浏览器打开，含全部高清主图 + 动画 GIF + 分标签导航）**：[`reports/headless_sim_cot_rlvr_visual_handbook.html`](headless_sim_cot_rlvr_visual_handbook.html)
> - **历史真机逐帧对齐动态看板（FineART 真机视频 vs 无头 MuJoCo 并列对比）**：[`reports/step1_visual_alignment_showcase.html`](step1_visual_alignment_showcase.html)
> - **Codex `gpt-6.3-astra` (`reasoning_effort="xhigh"`) 4 轮对抗实测终审签收单**：[`experiments/codex_63_astra_xhigh_production_signoff.md`](experiments/codex_63_astra_xhigh_production_signoff.md)（结论：**`JOINT CONSENSUS SIGN-OFF: PASS`**）
> - **核心状态**：全部数据（`bimanual_causal_v2`）、6 套生产级训练配置、3 套准入规范的 **15/15 道自动化门禁** 与 **21/21 项 Pytest 回归测试** 均已实测通过；全程 `CUDA_VISIBLE_DEVICES=""`，**尚未占用任何 GPU 启动训练**，您看完本手册并确认方案细节后即可随时上卡。

---

## 0. 一张主图看懂全貌：我们到底搭了什么系统、怎么训练、怎么部署？

为了避免“只给一堆 YAML 配置和 PASS 结论、看不清背后怎么运作”，下面这张全景主图把**无头仿真底座 → CoT 数据构造 → SFT 热启动 → 在线物理 RLVR → 部署期零仿真推理**的完整链路一次画透：

![主架构全景图：共享无头物理仿真 → 配对 CoT SFT → 双后端在线物理 RLVR → 零仿真部署](assets/v2_production_handbook/fig01_end_to_end_architecture.png)

用 4 句话概括整个工程设计的底层逻辑：
1. **为什么共用无头 MuJoCo 仿真？** —— 让 CoT 数据构造（离线蒸馏）和在线 RLVR（在线打分）共享同一套真机 URDF 运动学与物理裁判，避免“SFT 学一套动作坐标、RL 用另一套环境打分”导致的分布撕裂；同时 RL 训练期**完全关闭相机渲染（0 渲染）**，只用纯 CPU 跑物理推演（`~12 ms/条`），绝不抢占宝贵的 GPU 显存。
2. **为什么要做 Free-CoT vs Sim-CoT 双路线严格配对？** —— 在完全相同的 4 路输入图、完全相同的任务指令、以及完全相同的 6-DoF 动作标签下，只改变 `<think>...</think>` 内部形态（纯自然语言 vs 内嵌可机检 `<sim>` 物理探针），从而在后续实验中能够科学、公平地对照验证：**“把世界模型显式锚定进思维链（`<sim>` RLVR）”到底比“直接结果奖励 RL（Direct RL）”强多少**。
3. **训练分哪两步？** —— **第 1 步 CoT SFT** 先教会 Qwen3.5-9B 看懂 4 路图像、写出规范 `<think>` 因果推演并吐出合法的 6-DoF `ee_delta` JSON；**第 2 步在线物理 RLVR** 让模型在每个场景一次生成 8 条候选推演+动作，直接丢进无头 MuJoCo 跑真实物理验证，按“成功优先防刷分奖励阶梯”算出组内相对优势更新模型权重。
4. **实际真机部署时还需要仿真器吗？** —— **完全不需要**。到了部署期彻底卸掉 MuJoCo 和一切外挂，只留一个训练好的 Qwen3.5-9B 权重，输入真机 4 路相机图与机械臂末端状态，直接输出 6-DoF `ee_delta` 动作序列。

---

## 一、深度拆解：CoT SFT 到底怎么训？（真实样本解剖 + `num_loss` 掩码原理）

很多时候只说“我们生成了 `bimanual_causal_v2` 和 2 套 SFT 配置”太抽象。下面直接拿验证集第 1 条真实样本 **`handover_reorient_s10000`** 做逐字段解剖：

![SFT 配对样本解剖图：一条真实 bimanual_causal_v2 样本究竟长什么样](assets/v2_production_handbook/fig03_cot_sft_paired_anatomy.png)

### 1.1 一条 SFT 训练样本的 3 段真实结构

- **Input（`system` + `user` + 4 张相对路径图片）**：
  - `images`：4 张 `640×360` 视角图（`cam_high`、`cam_low`、`cam_left_wrist`、`cam_right_wrist`），采用便携相对路径 `frames/handover_reorient_s10000/t0_*.jpg`，拷贝到任何机器都不会断链。
  - `system`：定义 Trossen 双臂 14-DoF 坐标系、`[0, 44] mm` 夹爪范围和 `ee_delta_mm_deg_v3`（cm/deg/mm）动作编码。**已修复首版冲突**：`SLOW` / `SLOW_FREE` 模式下明确写 `"After closing </think>, return one JSON object."`（消除原版残留的 `"without reasoning text"` 矛盾），而 `FAST` 模式保持与真机 FineART 0 字节一致。
  - `user`：4 个 `<image>` 占位符 + 自然语言任务指令 + 当前左右臂末端坐标/四元数/夹爪开合度。**严格反泄漏校验（`anti_leakage_verified=true`）**：绝不塞入任何特权物体 ID 或未来帧。
- **Target 前半段（`<think>...</think>` 思维链——两条路线的唯一区别）**：
  - **路线 A（`sft_action_free_cot.jsonl`）**：纯自然语言因果推演——先锚定当前双臂与物体位置，再用 What-if 反事实排除错误做法（例如“右臂直接抓左极限区 `blue_rod`，径向距离 `66.9 cm > 62.5 cm` → `IK_UNREACHABLE` → 拒绝”），再给出 3 步可行计划。
  - **路线 B（`sft_action_sim_cot.jsonl`）**：在自然语言推演的每个反事实/正向节点后，内嵌一条结构化 `<sim>{skill, pred:{outcome, failure, arm_cm, obj}, verdict, from_step}</sim>` 探针。每条探针里的坐标与状态都来自无头 MuJoCo 实时推演真值，RL 阶段会用同一个 MuJoCo 引擎对它逐条机检。
- **Target 后半段（`</think>` 之后的动作 JSON——两条路线 100% 逐字节相同）**：
  - 输出 `1..24` 步 6-DoF `ee_delta` 动作链（例如 `handover_reorient_s10000` 为完整的 15 步 `rotate roll/pitch/yaw + move x/y/z + grip`），每条样本落盘前都必须经过**真实无头 MuJoCo 物理回放通过门禁**（全量 `6,000 / 6,000` 回放 100% 通过，`0` 条失败动作混入动作标签）。

### 1.2 SFT 数据集里的几个文件分别给谁用？

路径位于 `${DATA_DIR}/processed/llm_wm/bimanual_causal_v2/{train,val}`（`800` 训练场景 + `200` 盲测验证场景，Seed 空间完全隔离，0 重叠）：

| 文件名 | 训练/验证行数 | 包含样本类型 | 用途说明 |
| --- | --- | --- | --- |
| `sft_action_free_cot.jsonl` | `2,000` / `500` | 起点慢思考(`800`) + 检查点快续接(`400`) + 扰动重规划(`800`) | **Track A 生产 SFT 默认输入**（纯动作策略，无辅助 `PREDICT` 干扰） |
| `sft_action_sim_cot.jsonl` | `2,000` / `500` | 与上行逐条配对（仅 `<think>` 内嵌 `<sim>` 探针） | **Track B 生产 SFT 默认输入**（与 Track A 严格同题异思对照） |
| `sft_free_cot.jsonl` / `sft_sim_cot.jsonl` | `2,860` / `1,300` | 上述动作行 + 按 `25%` 概率整组抽样的 4 分支反事实 `PREDICT` 题（约占多任务总行数 `30%`） | 如需在 SFT 阶段同步多任务训练“给定动作预测物理结果”，把 YAML 路径改指此处即可 |
| `sft_predict.jsonl` / `world_state_records.jsonl` | `3,200` / `800` | 全量同图异动 4 分支对比预测集（正例 + 3 反事实） | 专供四把尺子中 `state-predict` 反事实分叉准确率评测 |
| `rlvr_manifest.jsonl` | `800` / `200` | 每场景 1 条 `TaskSpec`（含 `t=0` 4 视角图路径、场景名、种子） | **4 套在线物理 RLVR 配置的唯一任务输入源** |

### 1.3 我们为什么修了 `num_loss` 和 `streaming: false`？（Codex 联合排查实录）

1. **`num_loss` 掩码修复（[num_loss_targets.py](../wmllm/loss/num_loss_targets.py)）**：`wmLLM` 原有数字辅助损失会对输出中的数字做十进制位权回归。若直接用于 CoT SFT，会把 `<think>` 里推演的物体坐标（如 `[18.7, 64.2, 1.4]`）错当成动作位移去监督！现已改为**检测到 `</think>` 时严格只在 `</think>` 之后扫描动作数字**（经真实 `Qwen3.5-9B` Tokenizer 实测：精准对齐 `87` 个动作数字、`229` 个数字位、`87` 个正负号位，`<think>` 内 0 泄漏）。
2. **`streaming: false` 修复（Codex Round 3 实测捕获）**：首版 SFT YAML 写了 `streaming: true` + `num_train_epochs: 3` 却未设 `max_steps`，由于流式 `IterableDataset` 无 `__len__`，HuggingFace `Trainer` 启动会直接报错退出。现已全部改为 `streaming: false` 并删除 `validation` 下多余的 `samples: 550`（验证集正好 500 行），确保开卡零启动崩溃。

---

## 二、深度拆解：在线物理 RLVR 到底怎么搞？（单步闭环 + 防刷分奖励阶梯）

RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）的核心不是训练一个黑盒裁判模型，而是**直接把 VLM 生成的文字动作扔进确定性的无头物理仿真引擎里真跑一遍，看物理世界里到底成没成、想的对不对**。

下面这张图把 **1 个 RLVR 训练 Step 内部发生的 6 件事** 和 **我们在真实场景上现场跑出来的 8 类防刷分实测分数** 全部摊开：

![在线物理 RLVR 单步训练闭环拆解 + 防刷分奖励阶梯现场实测](assets/v2_production_handbook/fig02_rlvr_step_and_anti_exploit_scorecard.png)

### 2.1 用 1 个具体场景走完 1 个 RLVR Step（逐代码模块对应）

以场景 `handover_reorient_s10000` 为例，当训练跑起 `bash scripts/train/run_rl.sh ...` 时，每 1 步内部实际执行以下流程：

```mermaid
sequenceDiagram
    participant M as rlvr_manifest.jsonl
    participant P as Qwen3.5-9B 策略模型
    participant B as RL 后端 (Swift ORM / AReaL Workflow)
    participant W as 隔离 CPU 无头 MuJoCo Worker 池 (0 渲染)
    participant Opt as GRPO / AReaL 组优势优化器

    M->>P: 送入 t=0 四视角预存图 + 任务指令 + 初始臂状态
    P->>B: 同一场景采样 G=8 条完整回答 (T=1.0)
    Note over B: 预校验格式与 ≤12 探针硬上限 (超限直接 -0.25 不进仿真)
    B->>W: 并发派发 8 条候选的 6-DoF ee_delta (+可选 <sim> 探针)
    Note over W: 1. 纯物理执行 6-DoF 动作链 (~12 ms, 0 相机渲染)<br/>2. Causal 路线再用 snapshot/restore 逐探针核验因果与物体接地
    W->>B: 返回真实物理结果 (成功/进度/碰撞/探针接地匹配度)
    B->>Opt: 按成功优先防刷分阶梯算出 r_1..r_8 ∈ [-0.50, 1.00]
    Opt->>P: 计算组相对优势 A_i = (r_i - mean(r)) / std(r) 并更新权重
```

1. **输入零渲染开销**：`rlvr_manifest.jsonl` 里每条任务只带着预存好的 `t=0` 四张图，RL 在线 rollout 期间**一张新图片都不渲染**（`render_init=False, render_steps=False`）。
2. **同题采一组（`G = 8`）**：Qwen3.5-9B 以 `temperature = 1.0` 对同一场景一次生成 8 条回答。好的回答完整想通换手并成功插槽，差的回答可能抓空、碰撞、夹爪超限、或者偷懒抄探针。
3. **跨后端统一物理裁判**：
   - `ms-swift` GRPO 走 [`wmllm/trainer/backends/swift/orm_plugin.py`](../wmllm/trainer/backends/swift/orm_plugin.py)（`wmllm_bimanual_exec` 或 `wmllm_causal_trace`）；
   - `AReaL-v2` 走 [`wmllm/trainer/backends/areal/workflow_vlm.py`](../wmllm/trainer/backends/areal/workflow_vlm.py)（内建 `asyncio.Semaphore(8)` + 空闲池防异常死锁）。
   - 两个后端底层**调用同一套物理评分核 [`wmllm/reward/causal_trace.py`](../wmllm/reward/causal_trace.py)**，实测双后端得分偏差 `< 1e-5`（逐位一致）。
4. **防刷分成功优先奖励阶梯（为什么模型绝对钻不了空子？）**：
   我们与 Codex `gpt-6.3-astra` 进行了多轮红队刷分攻防，把历史上所有可能被 RL 模型学会的“捷径作弊”全部封死：

| 候选输出类型（现场实测场景 `handover_reorient_s10000`） | 旧版漏洞分 | **新版 Causal RLVR 实测分** | **Direct RL 实测分** | 为什么这样设计？ |
| --- | ---: | ---: | ---: | --- |
| **① 完整接地 Sim-CoT 教师**（动作成功 + `<sim>` 物体坐标/状态 + 臂坐标吻合） | `1.000` | **`+1.000`** | `+1.000` | 物理执行成功 + 思维链真正预测对了物体运动与夹持关系，拿满分 |
| **② 纯自然思考无探针成功**（动作成功，但没写 `<sim>`） | `0.450` | **`+0.600`** | `+1.000` | **成功优先底座**：真把任务做成了，得分一定严格高于一切失败轨迹（`≤ 0.45`） |
| **③ [攻击 1] 成功动作 + 删掉物体预测仅留臂坐标** | `0.880` | **`+0.600`** | `+1.000` | 封堵“只算机械臂运动学、不预测物体状态”的偷懒行为，0 额外探针加分 |
| **④ [攻击 2] 成功动作 + 空 `<sim>` 仅写 `outcome="progressed"`** | `0.835` | **`+0.600`** | `+1.000` | 强制要求 `_has_grounded_target_fields`（必须同时预测目标物体 `pos_cm` + `held_by/zone/stabilized_by`） |
| **⑤ [攻击 3] 半截失败动作（6/15 步）+ 照抄满分 `<sim>`** | `0.596` | **`+0.180`** | `+0.193` | 彻底消除旧版“失败抄探针 `0.596` > 无探针成功 `0.45`”的致命倒挂！一切失败严格封顶 `≤ 0.45` |
| **⑥ [攻击 4] 原地空等 `all_wait` + 照抄满分 `<sim>`** | `0.450` | **`+0.000`** | `+0.000` | 不动就绝不给任何世界模型过程分（杜绝“嘴炮不干活”） |
| **⑦ [越界] 夹爪超限 `grip +35 mm`（超过 `44 mm` 硬件限）或臂间碰撞** | `-0.200` | **`-0.200`** | `-0.200` | 任何控制越界、IK 不可达或臂间碰撞立即清零进度并罚 `-0.20` |
| **⑧ [攻击 5] 13 个探针刷 RPC / 非法非数值坐标畸形探针** | 曾抛异常 | **`-0.250`** | `+1.000` / `-0.250` | 进入 MuJoCo RPC 前即按 `MAX=12` 拦截，畸形 JSON 兜底返回 `[-0.50, -0.25]` 绝不打崩训练进程 |

5. **组内优势更新（GRPO / AReaL）**：拿到同组 8 条回答的奖励 `[r_1..r_8]` 后，计算组内标准化优势 `A_i = (r_i - mean(r)) / (std(r) + eps)`：
   - 完整接地且物理成功的 rollout `A_i > 0`，策略梯度拉高其生成概率；
   - 失败、偷懒、空探针、碰撞的 rollout `A_i < 0`，策略梯度压低其生成概率。

---

## 三、6 套生产级训练配置全拆透：每套干什么、怎么选、需要什么卡？

您之前提到“给了 6 套配置但不知道每套细节和区别”，下面一张表把 6 套 YAML 彻底讲透：

| 序号 | 配置文件 | 阶段与路线 | 后端与并行架构 | 微调方式与关键超参 | 消费数据与奖励函数 | 适用场景与硬件建议 |
| --- | --- | --- | --- | --- | --- | --- |
| **1** | [`qwen3_5_9b_fsdp2_bf16_bimanual_free_cot.yaml`](../configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_free_cot.yaml) | **阶段 1 · SFT**<br>路线 A (Free-CoT) | `ms-swift` + PyTorch **FSDP2 BF16** | **全参微调 (`full`)**，`streaming: false`，3 Epochs，`global_batch=32`，`lr=1e-5`，`max_len=8192` | `bimanual_causal_v2/{train,val}/sft_action_free_cot.jsonl` (`2000`/`500` 行) | **A/B 对照基线 SFT**：8 卡训练最快，先产出 Free-CoT 热启动权重 |
| **2** | [`qwen3_5_9b_fsdp2_bf16_bimanual_sim_cot.yaml`](../configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_sim_cot.yaml) | **阶段 1 · SFT**<br>路线 B (Sim-CoT) | `ms-swift` + PyTorch **FSDP2 BF16** | 同上（严格控制变量，仅数据换成内嵌 `<sim>` 探针版；取消注释即可开 `num_loss`） | `bimanual_causal_v2/{train,val}/sft_action_sim_cot.jsonl` (`2000`/`500` 行) | **A/B 对照实验组 SFT**：教会模型显式使用 `<sim>` 物理探针 |
| **3** | [`bimanual_direct_swift_grpo.yaml`](../configs/training/rl/bimanual_direct_swift_grpo.yaml) | **阶段 2 · RLVR**<br>路线一 (Direct RL) | **`ms-swift` GRPO**<br>（轻量无 Ray） | **LoRA (`r=32, α=64`)**，`G=8`，`max_comp=1536`，`lr=5e-6`，`β=0.01`，500 steps | `rlvr_manifest.jsonl` (`800`/`200`) + **`wmllm_bimanual_exec`** (`outcome_only`) | **快速迭代首选**：单机 1~8 卡零 Ray 运维成本，直接验证纯结果物理 RL 收益 |
| **4** | [`bimanual_causal_swift_grpo.yaml`](../configs/training/rl/bimanual_causal_swift_grpo.yaml) | **阶段 2 · RLVR**<br>路线三 (Causal RL) | **`ms-swift` GRPO**<br>（轻量无 Ray） | **LoRA (`r=32, α=64`)**，`G=8`，`max_comp=2048`，`lr=5e-6`，`β=0.01`，500 steps | `rlvr_manifest.jsonl` (`800`/`200`) + **`wmllm_causal_trace`** (`world_and_outcome`) | **快速迭代核心实验**：验证 `<sim>` 过程物理核验对长程因果规划的增益 |
| **5** | [`bimanual_direct_areal.yaml`](../configs/training/rl/bimanual_direct_areal.yaml) | **阶段 2 · RLVR**<br>路线一 (Direct RL) | **`AReaL-v2` 异步**<br>4 卡 SGLang + 4 卡 FSDP | **全参 FSDP Actor**，`G=8`，`max_new=1536`，`lr=1e-6`，3 Epochs，`eps_clip=0.4` | `rlvr_manifest.jsonl` (`800`/`200`) + `bimanual_causal_trace` (`slow_free`→`outcome_only`) | **大规模高吞吐全参 RL**（8 卡满配，Rollout 与训练异步重叠，吞吐远高于同步 GRPO） |
| **6** | [`bimanual_causal_areal.yaml`](../configs/training/rl/bimanual_causal_areal.yaml) | **阶段 2 · RLVR**<br>路线三 (Causal RL) | **`AReaL-v2` 异步**<br>4 卡 SGLang + 4 卡 FSDP | **全参 FSDP Actor**，`G=8`，`max_new=2048`，`lr=1e-6`，3 Epochs，`eps_clip=0.4` | `rlvr_manifest.jsonl` (`800`/`200`) + `bimanual_causal_trace` (`slow`→`world_and_outcome`) | **最终冲榜全参 Causal RLVR**（8 卡满配，推荐接在配置 #2 SFT 权重后启动） |

> **推荐标准训练节奏（窗口 A vs 窗口 B 严格对照）**：
> - **路线 A（Direct Free-CoT）**：先跑配置 **#1（Free-CoT SFT）** → 再用产出的 HF 权重追加 `--MODEL_DIR=/path/to/free_sft_hf` 跑配置 **#3（Swift GRPO）** 或 **#5（AReaL 全参）**；
> - **路线 B（Sim-Anchored Causal）**：先跑配置 **#2（Sim-CoT SFT）** → 再用产出的 HF 权重追加 `--MODEL_DIR=/path/to/sim_sft_hf` 跑配置 **#4（Swift GRPO）** 或 **#6（AReaL 全参）**；
> - **为什么全部开启 `production_strict: true`？** —— 防止路径写错或数据漏建时静默回退到 4 条 smoke 玩具题空跑烧卡；任何清单缺失都会在启动前立刻 Fail-Fast 报错中止。

---

## 四、可视化实证：怎么用肉眼判断“新任务”和“真机新数据”真的跑通了？

### 4.1 换一个全新双臂任务也能构建无头仿真吗？—— 第 5 任务 `dual_bin_sort` 实拍实证

我们没有修改核心引擎逻辑，仅通过插件注册函数 `register_scenario_adapter` + 一份声明式配置 [`configs/headless/dual_bin_sort.yaml`](../configs/headless/dual_bin_sort.yaml)，就零侵入接入了第 5 个全新双臂任务——**`dual_bin_sort`（左臂抓蓝块入蓝箱、右臂同步抓橙块入橙箱）**，并一键跑通了全部 5 道门禁（[`onboarding_gates_dual_bin_sort.json`](experiments/onboarding_gates_dual_bin_sort.json)）：

![新任务泛化实证：dual_bin_sort 正例 4 阶段 + 3 类反事实实拍](assets/v2_production_handbook/fig04_new_task_dual_bin_sort_proof.png)

**完整四视角连续动态图（GIF）**：

![全新第 5 任务 dual_bin_sort 四视角连续执行动态图](assets/v2_production_handbook/fig04_dual_bin_sort_rollout.gif)

**怎么用肉眼看懂图里的验证逻辑？**
- 看**上排 4 帧（正例）**：`t=0` 双块在桌 → 双臂同步闭合夹起蓝/橙积木 → 空中分向运至蓝/橙箱上方 → 同步松爪稳落箱底（`prog=1.00, OK=True`，`8/8` 种子全部通过）。
- 看**下排 3 帧（反事实）**：同一初态下故意做错 3 件事——① 右臂越界跨投左箱（直接拦截 `IK_UNREACHABLE`）；② 视觉坐标偏移抓空（两爪合在空气里 `MISSED_GRASP`）；③ 没抓起直接空手去放（`NOT_HOLDING`）——`24/24` 全部精确命中预期失败码，`0%` 假阳性。

---

### 4.2 换一套真机新数据也能构建无头仿真吗？—— FineART 真机 `ep08691` Parquet 接入实证

通过 [`configs/headless/fineart_real_ep08691_replay.yaml`](../configs/headless/fineart_real_ep08691_replay.yaml)，我们的接入框架直接读取 FineART 真机 LeRobot v3 原始数据文件 `${DATA_DIR}/lerobot/FineART/data/chunk-000/file-044.parquet`（`episode_index=8691`, `f0443 → f0624`），保留夹爪闭合（`f0517`）与释放（`f0585`）拐点帧，设定真实桦木桌面高度 `table_z = -4.6 cm`，并跑通全部 5 道门禁（[`onboarding_gates_real_ep08691.json`](experiments/onboarding_gates_real_ep08691.json)）：

![真机新数据接入实证：FineART ep08691 正向开环抓放 vs 三项负控制](assets/v2_production_handbook/fig05_real_ep08691_onboarding_and_neg_controls.png)

**怎么用肉眼看懂这张图为什么不是“摆拍”？**
- **上排（正例）**：**只在第 0 帧 `f0443` 同步一次真机 14-DoF 关节角**，随后把 19 步转换成的标准 6-DoF `ee_delta` 动作一次性纯开环放进物理引擎。你可以在 `cam_right_wrist` 里清楚看到右爪在 `f0517` 真实双指夹住黄积木、`f0554` 跨桌搬运到白盒上方、`f0624` 松爪稳落右盒槽底（`floor=True`），全程位置跟踪 `p95 = 0.371 mm`、姿态 `p95 = 0.136°`、分块执行偏差 `0.000000 mm`！
- **下排（三项负控制，0% 假阳性）**：如果仿真判定在作弊，随便给动作也会过；但图中你可以一眼看到——① `all_wait` 静止时黄积木纹丝不动（判负）；② 只跑前 10/19 步半程截断时黄积木悬在半空未进盒（判负）；③ 第 11 步空中提前松爪时黄积木在重力下真实坠落桌面（判负）。

---

### 4.3 怎么判断“准确性够不够、有没有夸大物理能力”？—— 像素标靶实测 + 红绿灯边界

我们与 `gpt-6.3-astra` 达成绝对共识：**既不能低估它在几何、运动学与多阶段因果规划上的高精度，也绝不把接触门控辅助物理吹嘘成全自由度摩擦锥力闭合物理**。

![如何自己判断仿真准不准：3D→2D 像素标靶实测 + 15/15 门禁看板 + 诚实物理边界](assets/v2_production_handbook/fig06_five_gates_and_accuracy_boundaries.png)

看左图即可 3 秒判断手眼几何到底准不准：我们在渲染画面上同时打出了 **绿十字（3D 世界坐标经 D405 内外参公式算出来的像素投影）** 和 **红圆（渲染图里 `blue_rod` 分割掩码的真实质心）**——三视角肉眼完全重合（`cam_high 1.06 px`、`cam_low 2.09 px`、`cam_right_wrist 3.40 px`）。

| 评估维度 | 实测指标 | 是否满足 CoT & RL？ | 诚实边界说明 |
| --- | --- | --- | --- |
| **14-DoF 双臂运动学** | 独立纯 Python URDF FK vs MuJoCo FK 偏差 **`0.00000 mm / 0.00000°`** | **完全足够（亚毫米级）** | 直接加载 SHA256 锁定的真机 URDF，无连杆近似 |
| **真机 6-DoF 航点回放** | 200 条真机片段 `median 0.025 mm`（`p95 0.151 mm / 0.049°`）；`ep08691` `p95 0.371 mm / 0.136°` | **完全足够（精确航点 + 近似固定步长时序）** | 每航点固定伺服 `140 ticks (0.28 s)`：`ep08691` 实录 `6.033 s` vs 仿真 `5.32~5.51 s` |
| **控制器前缀与分块不变性** | 全批次追加 `rotate` 前序轨迹 0 偏差；单批 vs 拆块执行偏差 **`0.000000 mm`** | **完全足够** | 彻底根治旧版因末尾动作改变前序 IK 模式的隐患 |
| **四相机 3D→2D 几何** | `640×360` 0% 过曝与黑洞；3D→2D 重投影残差 **`0.41 ~ 5.35 px`** | **完全足够** | 空间遮挡与手眼方位完全准确；真实实验室照片纹理泛化由真机数据混训承担 |
| **接触动力学 (`assisted_v1`)** | 4 标准场景全量 `6,000/6,000` 回放 + `dual_bin_sort` + `ep08691` 全部 `100%` 通过，负控制 `0%` 假阳性 | **任务级 CoT & RLVR 完全足够** | 抓取需双指窄相接触且法向相对向内（`dot ≤ -0.35`），夹持后按夹爪局部 SE(3) 随动；**不用于**精细力控插孔、临界摩擦滑移伺服、指内滚动或柔性体/流体 |

---

## 五、方法论沉淀：换新数据 / 新任务的标准 4 步接入 SOP

沉淀下来的方法论已经完全代码化为 **四段式声明 YAML + 可插拔任务注册表 + 五道自动化准入门禁 CLI**（详见完整工程文档 [`docs/headless_onboarding.md`](../docs/headless_onboarding.md)）：

```text
Step 1: 写一份四段式 YAML (configs/headless/<your_task>.yaml)
        ├─ dataset : 数据源 (procedural_bimanual 程序化 | real_lerobot_replay 真机 Parquet)
        ├─ robot   : URDF / 内参 SHA256 锁、14-DoF 协议、controller_mode=pose_6dof
        ├─ scene   : 桌面高度 table_z_m、四相机分辨率、场景物体几何与质量
        └─ task    : 场景列表 / 目标判定 / 配套训练 YAML 清单
              │
              ▼
Step 2: 若是全新任务类型，通过 register_scenario_adapter(...) 注册场景构建与目标评估（零修改核心引擎）
              │
              ▼
Step 3: 一键构建数据或孪生回放
        python3 tools/sim/headless_onboarding.py build --spec configs/headless/<your_task>.yaml
              │
              ▼
Step 4: 一键运行全部 5 道自动化准入门禁（全绿才允许进入 SFT / RLVR 训练！）
        python3 tools/sim/headless_onboarding.py verify --spec configs/headless/<your_task>.yaml --gates all
```

---

## 六、老板独立自查验收清单（不需要听我口说，复制任意一行 1 分钟亲眼核验）

如果您想自己抽查确认我们没有夸大任何一项结论，直接复制运行以下纯 CPU 命令（全程 `CUDA_VISIBLE_DEVICES=""`，绝不碰 GPU）：

```bash
# 1. 复验标准 4 场景生产库 + 6 套 SFT/RL 配置 Dry-Run + Qwen3.5 Tokenizer/num_loss（看 all_passed == true）
CUDA_VISIBLE_DEVICES="" /opt/huawei/explorer-env/dataset/ag_data/wm_runtime/envs/fineart-mujoco-py310/bin/python \
  tools/sim/headless_onboarding.py verify --spec configs/headless/fineart_bimanual_v2.yaml --gates all

# 2. 复验全新第 5 任务 dual_bin_sort 全部 5 道门禁
CUDA_VISIBLE_DEVICES="" /opt/huawei/explorer-env/dataset/ag_data/wm_runtime/envs/fineart-mujoco-py310/bin/python \
  tools/sim/headless_onboarding.py verify --spec configs/headless/dual_bin_sort.yaml --gates all

# 3. 复验真机 FineART LeRobot Parquet ep08691 全部 5 道门禁
CUDA_VISIBLE_DEVICES="" /opt/huawei/explorer-env/dataset/ag_data/wm_runtime/envs/fineart-mujoco-py310/bin/python \
  tools/sim/headless_onboarding.py verify --spec configs/headless/fineart_real_ep08691_replay.yaml --gates all

# 4. 复验全部 21 项单元测试与对抗防刷分回归测试（看 21 passed）
CUDA_VISIBLE_DEVICES="" /opt/huawei/explorer-env/dataset/ag_data/wm_runtime/envs/swift-py311/bin/python \
  -m pytest tests/test_headless_onboarding_and_gates.py tests/test_bimanual_causal.py tests/test_num_loss_megatron.py tests/test_headless_fineart_alignment.py -v
```

**怎么判断输出算真的没问题？**
- 上述前 3 条命令最后都必须输出 `"all_passed": true`，且 `gate5_training_and_rl_integration` 中满足：
  - `grounded_sim_success == 1.0`、`ungrounded_sim_success == 0.6`、`probe_free_success == 0.6`、`all_wait_with_probes == 0.0`、`partial_fail_with_probes <= 0.45`、`carriage_oob == -0.2`、`malformed_probe == -0.25`；
  - `training_config_dry_runs` 全部 6 套配置均为 `true`。
- 第 4 条 Pytest 全部 21 项绿灯通过，0 Failed。

---

## 七、一键开训命令速查（待您确认后直接上卡执行）

```bash
# === 阶段 1：CoT SFT（Qwen3.5-9B 全参 FSDP2 BF16，非流式 3 Epoch）===
# Track A 基线：自然语言因果 Free-CoT
bash scripts/train/run_sft.sh --TRAIN_CONFIG=configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_free_cot.yaml

# Track B 实验组：内嵌 <sim> 探针因果 Sim-CoT
bash scripts/train/run_sft.sh --TRAIN_CONFIG=configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_sim_cot.yaml

# === 阶段 2A：轻量无 Ray 在线物理 GRPO（ms-swift，LoRA r=32）===
# 路线一 Direct RL（纯物理达成度 wmllm_bimanual_exec）
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_direct_swift_grpo.yaml

# 路线三 Causal RLVR（成功优先 + <sim> 探针接地核验 wmllm_causal_trace）
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo.yaml

# === 阶段 2B：8 卡高吞吐异步全参在线物理 RLVR（AReaL-v2：4 卡 SGLang + 4 卡 FSDP）===
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_direct_areal.yaml
bash scripts/train/run_rl.sh --RL_CONFIG=configs/training/rl/bimanual_causal_areal.yaml
```
*(若在阶段 1 SFT 产出 HuggingFace 权重后热启动阶段 2 RL，只需在 `run_rl.sh` 末尾追加 `--MODEL_DIR=/path/to/sft_hf_ckpt` 即可。)*
