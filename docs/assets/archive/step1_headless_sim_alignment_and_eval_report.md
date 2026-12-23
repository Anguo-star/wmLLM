# 第一阶段记录 · 空场景对齐、配对造数与评测

> 下文保留当时的实验记录。通过的范围限于所列检查。真实抓取、释放和入箱请看[带物体回放](real2sim_ep08691.html)与[扩展批复验](real2sim_stability.html)。

> [!IMPORTANT]
> **独立最高规格审计签收结论（Codex `gpt-6.2-astra` · `reasoning_effort="xhigh"` · 第 6 轮终审）**：
> **`PASS — Step 1 signed off for both Window A and Window B`**（签收单原件：[experiments/step1_codex_astra_xhigh_final_pass.md](../experiments/step1_codex_astra_xhigh_final_pass.md)）。
> 全程遵守 **`CUDA_VISIBLE_DEVICES=""`（零 GPU 占用）** 与 **单线程防死机限制（CPU 并发 worker ≤ 16，`OMP/MKL/OPENBLAS/LP_NUM_THREADS=1`）**；冻结契约 [wmllm/api/types.py](../../../wmllm/api/types.py)、[wmllm/api/protocol.py](../../../wmllm/api/protocol.py)、[schema.json](../../../configs/protocols/state/world_state_v1/schema.json) 与基线提交 `6b59a29` 逐字节一致，[wmllm/api/causal.py](../../../wmllm/api/causal.py) 全部 27 个公开接口向后兼容，**18 / 18 项 Step 1 Pytest 回归测试 100% 通过**。

---

## 一、直观动态展示：真机输入如何变成无头仿真、全过程并列变化与最终结果帧对齐

- **单文件自包含交互式 HTML 展示看板**（可直接下载到本地双击浏览器打开，或直接在 IDE 预览）：[step1_visual_alignment_showcase.html](step1_visual_alignment_showcase.html)
- **独立高清原图与动态 GIF 目录**：[assets/step1_showcase/](../media/step1_showcase)

### 1. 一张真机四视角输入图 + 6-DoF 状态如何 1:1 映射为无头 MuJoCo 孪生初态（含真机像素 3D 夹爪重投影）
左侧为 FineART 实验室 Trossen 双臂真机 4 路相机原始输入帧（`ep08691` `f000443`，`640×360`），上面**直接叠画了无头 MuJoCo 由 14-DoF 运动学与 D405 相机标定内参/外参实时投影回真机像素的 3D 夹爪标记（青色左爪、亮绿右爪双指连线）**；中间为 **0 字节差异的规范 Prompt、1:1 对齐范围与非 Real2Sim 背景杂物重建边界说明**；右侧为真实桌面高度（`table_z = -4.6 cm` 桦木桌面）上含动态可抓取黄积木与左右收纳盒的 MuJoCo 孪生初态：

![一张真机输入图如何变成无头仿真孪生初态](../media/step1_showcase/showcase_01_real_input_to_sim_twin.png)

### 2. 真机完整“抓黄积木→跨桌搬运→投入收纳盒”连续过程 vs 无头 MuJoCo 单批次纯开环物理推演（仅在 `f0443` 初始化一次）
下图选取 `ep08691` 完整抓放段（`f000443 → f000624`，共 20 个严格非重叠时刻）：**仅在首帧 `f0443` 同步一次真机 14-DoF 关节角**，随后作为**单一 19 步 `ee_delta_mm_deg_v3`（cm 制）开环批次一次性连续执行**，全程不重置状态，且每帧直接对比**真机真实关节编码器正运动学真值**（终局左臂误差 `0.06 mm / 0.05°`，右臂误差 `0.18 mm / 0.07°`）。左侧真机画面上的亮绿投影轨迹与右侧无头仿真中**物理夹起动态黄积木、跨桌搬运（左腕相机同样可见）并松爪落入右侧收纳盒**完全同步：

![真机连续过程 vs 无头仿真纯开环推演并列动态对比](../media/step1_showcase/showcase_02_real_vs_sim_rollout.gif)

### 3. 首帧输入 (`f0443`) → 夹紧黄积木 (`f0517`) → 空中跨桌搬运 (`f0554`) → 投入收纳盒最终结果帧 (`f0624`) 定格对比
四阶段定格视图将真机四相机（带 3D 仿真夹爪重投影）与无头仿真四相机上下并列，底部列出真机编码器坐标与纯开环仿真坐标、夹爪开合度及动态黄积木位置：

![首帧 → 过程帧 → 最终结果帧高清定格对比](../media/step1_showcase/showcase_03_real_vs_sim_keyframes_and_result.png)

### 4. Window A（Direct RL）与 Window B（Causal RLVR）共用的四大双臂接触物理场景：分场景逐物理步连续推演（零跳帧、零场景切换闪现）
按照 [parallel_ab_execution_guide.md](parallel_ab_execution_guide.md) 的核心前提，Window A 与 Window B **严格共用同一套无头 MuJoCo 刚体接触物理环境** [wmllm/env/bimanual_code/engine.py](../../../wmllm/env/bimanual_code/engine.py)。以下为四大场景各自独立的**连续物理步采样 GIF（每 35~65 个 MuJoCo 物理 tick 连续取帧，彻底消除跨任务切镜与跳步瞬移）**及同屏四宫格总览与最终结果帧：

| 4A. `handover_reorient`（空中换手插槽 vs 插头端阻挡） | 4B. `hold_and_pull`（左扶右拉抽屉 vs 未扶稳整柜滑移） |
| --- | --- |
| ![handover_reorient](../media/step1_showcase/showcase_04a_handover_reorient.gif) | ![hold_and_pull](../media/step1_showcase/showcase_04b_hold_and_pull.gif) |

| 4C. `obstacle_deconfliction`（推离红障入槽 vs 未清障叠放失败） | 4D. `simultaneous_lift`（双臂平举重横梁 vs 单臂力矩倾覆） |
| --- | --- |
| ![obstacle_deconfliction](../media/step1_showcase/showcase_04c_obstacle_deconfliction.gif) | ![simultaneous_lift](../media/step1_showcase/showcase_04d_simultaneous_lift.gif) |

![四大共享 RL 双臂接触物理场景同屏四宫格连续对比](../media/step1_showcase/showcase_04_shared_rl_physics_nominal_vs_counterfactual.gif)

![四大共享 RL 双臂接触物理场景最终结果帧总览](../media/step1_showcase/showcase_05_shared_rl_result_frames.png)

---

## 二、共用无头仿真与双窗口 A/B 架构关系

```mermaid
flowchart TD
    subgraph SharedSim["共用无头物理仿真底座 (wmllm/env/bimanual_code · fineart-mujoco-py310 + OSMesa)"]
        ENG["HeadlessTrossenEngine (双侧真实夹持力接触 + 6-DoF SE3 IK + 零瞬移重力释放)"]
        SCEN["4 大双臂接触场景: handover_reorient / hold_and_pull / obstacle_deconfliction / simultaneous_lift"]
        ENG --- SCEN
    end

    FA["FineART 真机轨迹 (200 条跨 23 任务回放审计)"] -->|"0 字节 Prompt 差异 + p95 0.1508 mm"| ENG
    SYN["Step B2 配对合成: bimanual_causal_v1 (train 800 场景 / val 200 场景)"] -->|"4,000/4,000 状态转移零回放偏差"| DS["严格同题异思配对数据 (sft_free_cot vs sft_sim_cot)"]

    SharedSim --> SYN
    DS --> WINA["Window A: Direct Free-CoT SFT + 在线物理 GRPO (outcome_only, WmBimanualDirectExecORM)"]
    DS --> WINB["Window B: Sim-CoT SFT + 双因果在线物理 RLVR (R_world + R_task + R_bridge, WmCausalTraceORM)"]
    SharedSim -->|"同一物理环境实时执行 ee_delta"| WINA
    SharedSim -->|"同一物理环境实时执行 ee_delta + <sim> 探针"| WINB
    WINA --> EVAL["四把尺子统一单目录对比 (wmllm.eval compare -> 7 维客观指标)"]
    WINB --> EVAL
```

---

## 三、精细校验与定量评测结果总表

### 1. 运行时防死机加固与 Step B1 真机对齐 + 16 并发 1,000 次 RPC 压测
审计脚本：[tools/data/verify_fineart_headless_alignment.py](../../../tools/data/verify_fineart_headless_alignment.py) · 报告产物：[experiments/step1_b1_fineart_alignment_1000rpc.json](../experiments/step1_b1_fineart_alignment_1000rpc.json)

| 校验维度 | 实测指标 | 门禁要求 | 结果 |
| --- | --- | --- | --- |
| **持久化无头 OSMesa 渲染器** | 将 `libOSMesa.so.8` / `libGL` 固化至持久化运行环境并自动预加载，脱离易丢失的 `/tmp`；单 worker 线程数锁死为 `1` | 重启后零依赖丢失、防机器卡死 | **PASS** |
| **FineART Prompt 逐字节一致性** | `200 / 200` 条 System Prompt（2,035 字符）与 User Prompt **0 字节差异** | `200 / 200` byte-exact | **PASS** |
| **真机 6-DoF 轨迹无头物理回放（400 个臂端点）** | 位置误差中位数 **`0.0246 mm`**（`p95 = 0.1508 mm`）；姿态误差中位数 **`0.0058°`**（`p95 = 0.0494°`）；夹爪误差 `p95 = 0.01 mm` | `median < 1 mm`、`p95 < 2.5 mm` | **PASS** |
| **逐航点真实物理步数与速度标定** | 跨 215 个独立航点由 `data.time / dt` 实测中位数 **`140.0 ticks/waypoint`**（`dt = 0.002 s`），285 次臂移动中位速度 **`0.5963 mm/tick` (`0.2981 m/s`)** | 与真机 30Hz 速度包络一致、零瞬移 | **PASS** |
| **四相机视觉质量与桌面沉降审计** | 4 场景 × 4 相机均无全白过曝（`0.0%`）或黑洞空洞（`0.0%`），腕部相机目标像素 `7,518 ~ 13,890 px`，扰动后物体自然重力贴合桌面 | 视觉非退化、重力接触真实 | **PASS** |
| **程序化正例 / 扰动重规划 / 反事实分支验证** | 正例 `ee_delta` **`20 / 20`**，扰动重规划 `ee_delta` **`20 / 20`**，12 类反事实分支 × 5 种子 **`60 / 60`** 精准触发预期物理失败码 | `100%` 物理因果闭环 | **PASS** |
| **16 并发 Worker × 1,000 次 `score_causal_trace` RPC 压测** | 吞吐 **`69.75 calls/sec`**（中位延迟 `6.55 ms`），注入 **`16 / 16` 次 `SIGKILL` 全部自动拉起恢复**，关闭后 FD 泄漏 `max_fd_delta = -3`（零泄漏），RSS 增量中位数仅 `3.08 MB` | 零死锁、零孤儿进程、零句柄泄漏 | **PASS** |

---

### 2. Step B2 配对因果数据集 `bimanual_causal_v1` 合成与全量 4,000 条新建物理引擎回放审计
合成脚本：[tools/data/synthesize_bimanual_causal_traces.py](../../../tools/data/synthesize_bimanual_causal_traces.py) · 审计报告：[experiments/step1_b2_dataset_4000replay_audit.json](../experiments/step1_b2_dataset_4000replay_audit.json)

- **数据路径**：
  - 训练集（800 场景，`seed=42`）：`/opt/huawei/explorer-env/dataset/ag_data/data/processed/llm_wm/bimanual_causal_v1/train`
  - 验证集（200 场景，`seed=10000`）：`/opt/huawei/explorer-env/dataset/ag_data/data/processed/llm_wm/bimanual_causal_v1/val`

| 审计项 | `train` (800 场景) | `val` (200 场景) | 审计结果 |
| --- | --- | --- | --- |
| **同题异思严格配对 (`sft_free_cot` vs `sft_sim_cot`)** | `5,200` 对（图像、User Prompt、`</think>` 后 JSON 动作体 100% 逐字节相同） | `1,300` 对（100% 逐字节相同） | **PASS** |
| **主 SFT 混合集 (`sft_chat.jsonl`) 与 RL 任务清单 (`rlvr_manifest.jsonl`)** | `6,800` 条 SFT / `800` 条 RLVR 任务 | `1,700` 条 SFT / `200` 条 RLVR 任务 | **PASS** |
| **状态转移与反事实对比组 (`world_state_records.jsonl`)** | `3,200` 条（800 个 4 分支对比组） | `800` 条（200 个 4 分支对比组） | **PASS** |
| **全量 `4,000 / 4,000` 新建引擎独立物理回放核验 (`skill` + `ee_delta` + `PREDICT`)** | `3,200 / 3,200` 零偏差 | `800 / 800` 零偏差（实时物理预测器在评估器中达成 **`200 / 200 = 1.0000`** 完整分叉准确率） | **`0` Mismatches (PASS)** |
| **验证集 `200 / 200` 场景 `score_causal_trace` 端到端重放** | — | `free_cot` 均值 **`1.0000`**（200/200 成功）；`sim_cot` 均值 **`0.9663`**（200/200 成功） | **PASS** |
| **图像完整性与跨集防泄漏（SHA-256）** | `8,000` 张独立 `640×360` JPEG 全部通过解码校验 | `2,000` 张独立 `640×360` JPEG；**跨集 SHA-256 碰撞 = `0`**、场景/种子重叠 = `0` | **PASS** |
| **Qwen3.5-9B 真实 Tokenizer 长度预算审计** | 最大 Completion 长度 **`1,498` tokens** | 最大 Completion 长度 **`1,498` tokens**（在 RL `max_completion_length=2048` 下 **截断率 `0.0%`**） | **PASS** |
| **三套 RL 训练配置 (`swift` Direct / `swift` Causal / `AReaL` Causal) Dry-Run** | 全部成功编译（800 train / 200 val）且命令生成 `rc = 0` | — | **PASS** |

---

### 3. 多轮对抗红队审计（Codex `gpt-6.2-astra` `xhigh`）发现与根治闭环
为确保绝不出现“随便跑通但存在奖励作弊（Reward Hacking）或评测捷径（Shortcut）”的隐患，我们对物理引擎、双后端奖励插件与评估器进行了 6 轮高强度白盒对抗测试，所有漏洞均已从物理机制与密码学洗牌层面彻底封堵，并获 Codex 第 6 轮独立复测 `PASS`（详见 [experiments/step1_codex_astra_xhigh_final_pass.md](../experiments/step1_codex_astra_xhigh_final_pass.md)）：

| 编号 | 对抗攻击向量 / 潜在隐患 | 根治机制与代码落点 | Codex `gpt-6.2-astra` (`xhigh`) 独立实测结果 |
| --- | --- | --- | --- |
| **P0-A** | 悬空无接触夹取、单指擦边零力吸附、双臂外拉 `12 cm` 撕裂横梁刷过程分 | 移除手指正 `margin/gap`；[engine.py](../../../wmllm/env/bimanual_code/engine.py) 强制要求**左右相对双指同时产生真实挤压接触力**（`con.dist <= 1e-5` 且间距 `≥ 10 mm`）；双臂间距失配 `> 2.8 cm` 立即脱手坠落并清零 `approach_progress` | **PASS**：`+1.2 cm` 捕获漏斗内四指实测真实夹持力 **`6.86 ~ 18.75 N`** 并举升成功；`+1.8 cm` 单指接触拒绝夹持；`+5.05 cm` 悬空零接触；`12 cm` 外拉脱手落回 `1.7 cm`，奖励 **`0.0000`** |
| **P0-B** | 空中松爪瞬移贴地、在已被占用的插槽上方叠放木棒混取成功奖励 | [engine.py](../../../wmllm/env/bimanual_code/engine.py) 松爪零瞬移、零人工角速度注入，完全交由重力沉降；`has_socket_floor_contact` 校验插槽底面真实窄相接触并排除垫底障碍物 | **PASS**：`25.03 cm` 空中松爪瞬时位移与角速度均为 **`0`**；叠放于障碍物上 500 步后为 `8` 个障碍物接触、`0` 个槽底接触，判定失败；正常放置 `8` 个槽底接触判定成功 |
| **P0-C** | 不看图像与坐标的盲模板、状态机 `% 4` 计数器、乃至白盒反推固定随机种子的评测捷径 | 场景生成器加入半跨度均匀空间诱饵；[state_predict.py](../../../wmllm/eval/state_predict.py) 使用 **`random.SystemRandom().shuffle`**（`os.urandom` 每次评测密码学乱序投喂请求，再按原索引还原聚合对比组） | **PASS**：白盒计数器策略连续 3 次评测均为 **`0 / 200`**；`blind_template` 与 `stateful_mod4` 均为 **`0 / 200`**；盲首动作回放 `blind_first_action` 仅 **`36 / 200 = 0.180` (`≤ 0.20`)**；物理真值 `oracle` 保持 **`200 / 200 = 1.000`** |
| **P1-1** | 合法动作后拼接越界/IK 失败脏尾巴骗取已达成进度分；`fast` 模式混入 `<think>` | [worker.py](../../../wmllm/env/bimanual_code/worker.py) 与 [state_predict.py](../../../wmllm/eval/state_predict.py) 对任何 `execution_error` 强制 `task_success=False, progress=0.0` 并罚 **`-0.20`**；`fast` 模式严格拒绝 `<think>` | **PASS**：7 步拉抽屉末尾拼 IK 越界在 Swift 与 AReaL 双后端均得 **`-0.20`**，基准成功率 `0.0`；`oracle_free` 在 `fast` 下解析率 **`0 / 20`** |
| **P1-2** | 仅写 1 步 `<sim>` 探针刷满世界模型过程分、或探针预测失败却提交 `commit` + `0.01 mm` 微夹爪投机 | [causal_trace.py](../../../wmllm/reward/causal_trace.py) 按场景真实 `nominal_horizon` 归一化深度，且将对失败探针执行 `commit` 记为因果幻觉（清零 `R_world` + `R_bridge` 要求有效位移/开合） | **PASS**：单步探针与单步旧版 `CausalTrace` 在双后端完全同分（`r_world=0.0525, r_bridge=0.0, total=0.473625`）；失败探针 `commit` + 微夹爪得 **`0.0`** |
| **P1-3** | `ms-swift` GRPO ORM 插件与 `AReaL` 异步环境驱动奖励不一致、毫米浮点舍入放行越界夹爪 | [orm_plugin.py](../../../wmllm/trainer/backends/swift/orm_plugin.py) 与 [driver.py](../../../wmllm/workflow/driver.py) 统一调用同一物理评分核；在 `round(..., 2)` 前校验原始毫米行程 `[0, 44]` | **PASS**：4 场景 12 例跨后端逐位一致（`1.0 == 1.0`）；`-36.00005 mm` 双后端一致罚 **`-0.20`**，`-36.0000005 mm` 合法放行 |
| **P1-4** | 数据集落盘记录与最新物理引擎实时回放存在漂移 | 重新全量合成 `val` 与 `train`，修复集合格式化哈希顺序不确定性，并对 **全部 `4,000` 条** 状态转移与预测样本做独立新建引擎回放校验 | **PASS**：**`3,200` 训练 + `800` 验证共 `4,000 / 4,000` 条记录 `0` 偏差**，实时物理预测器达成 **`200 / 200`** 完整分叉组命中 |
| **P1-6** | 子进程写满 64KB 管道导致超时失灵或 `close()` 卡死、`fork()` 继承父进程锁与管道句柄 | [client.py](../../../wmllm/env/rpc/client.py) 三管道全设为 `os.set_blocking(..., False)` + 截止时间先杀后收；[causal_trace.py](../../../wmllm/reward/causal_trace.py) 注册 `os.register_at_fork` 重建子进程锁与独立 worker | **PASS**：`65,536 bytes` 满管道下 `0.25 s` 超时在 **`0.254 s`** 准时触发，`close()` 在 **`0.504 s`** 回收完毕；持锁 `fork` 子进程自动获得新锁与新 worker |

---

### 4. 四把尺子单目录端到端评测与盲策略负向对照（[experiments/step1_b2_eval_4rulers_audit.json](../experiments/step1_b2_eval_4rulers_audit.json)）
按照 [parallel_ab_execution_guide.md](parallel_ab_execution_guide.md) §4 规范，将四把尺子（`fineart-offline`、`state-predict --bimanual-benchmark`、`sim-closed-loop --env bimanual_code`、`vqa-guard`）输出至同一 `--out-dir`，并通过 `python -m wmllm.eval compare` 生成完整 7 列对比表（[experiments/step1_four_ruler_comparison.md](../experiments/step1_four_ruler_comparison.md)），同时完成本地 OpenAI SSE 流式 `/v1/chat/completions`（4 图 + `enable_thinking=true` + `max_tokens=2048`）真实 HTTP 联调测试：

| 评测对象 / 策略 | FineART ADE (mm) ↓ | FineART Rot (deg) ↓ | FineART Grip F1 ↑ | Contrastive Fork Acc (200 组) ↑ | Bimanual 1-Shot SR (200 景) ↑ | Closed-Loop SR (`bimanual_code`) ↑ | VQA Guard Acc ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Blind-Baseline**（盲模板 + 首动作盲回放 + `all_wait`） | `1.94` | `1.14` | `0.3111` | **`0.0000`** | **`0.1800`** (`≤ 0.20`) | `0.0000` | `0.0000` |
| **Oracle-Sim**（物理真值上界 + `all_wait` 闭环对照） | **`0.0000`** (`-1.9420`) | **`0.0000`** (`-1.1387`) | **`1.0000`** (`+0.6889`) | **`1.0000`** (`+1.0000`) | **`1.0000`** (`+0.8200`) | `0.0000` | **`1.0000`** (`+1.0000`) |

> [!TIP]
> **下一步窗口角色选择**：
> Step 1（共用无头物理仿真底座、真机 6-DoF 对齐、配对数据集 `bimanual_causal_v1`、防作弊双后端奖励与四把尺子评测体系）现已全部验收签收完毕，未启动任何 GPU 训练。
> 接下来可指定当前窗口执行：
> - **窗口 A（Direct RL 组）**：在 `sft_free_cot.jsonl` + `rlvr_manifest.jsonl` 上运行自由思维链 SFT 与 `WmBimanualDirectExecORM` 在线物理 GRPO；或
> - **窗口 B（Causal `<sim>` World-Model RLVR 组）**：在 `sft_sim_cot.jsonl` + `rlvr_manifest.jsonl` 上运行 `<sim>` 因果探针 SFT 与 `WmCausalTraceORM` (`R_world + R_task + R_bridge`) 在线物理 RLVR。
