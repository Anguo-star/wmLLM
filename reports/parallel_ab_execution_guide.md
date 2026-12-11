# wmLLM 双窗口并行实操手册：方案 A（直接 RL 线）× 方案 B（无头仿真与反事实线）

> **用途**：本文件供**两个独立终端窗口 / Agent 会话**并行推进实战实验时直接读取。  
> **前置状态**：`Phase 0 ~ Phase 6` 顶层架构、统一协议、无头双臂物理引擎、双 RL 后端、造数编译器与四维客观评测代码已 100% 就位并通过单测（详见 [`eval_and_sim_execution_plan.md`](eval_and_sim_execution_plan.md)）。本手册聚焦**从代码骨架走向真实规模化训练与对照实验**的具体切入口、必查坑点与防冲突边界。

---

## 1. 双窗口分工总览与防冲突边界

两条线天然**一个用 GPU 训策略、一个用纯 CPU 造数与校准物理引擎**，可零抢卡同步推进：

| 维度 | 窗口 A：方案 A（直接 RL 路线 · GPU 侧） | 窗口 B：方案 B（共享物理仿真底座建设、反事实造数与因果内化线 · CPU 优先） |
| --- | --- | --- |
| **对应技术路线** | **路线一**：零慢思考 SFT 造数前置，在**真实物理仿真环境**中靠 Prompt 约定 + 纯物理任务完成度奖励直接跑 GRPO / 异步闭环 RL | **共享仿真底座 + 路线三（兼衔接路线二）**：同构 Trossen 双臂物理仿真引擎校准与场景扩充、成对反事实造数与 `<sim>` 过程防瞎编 RLVR |
| **算力资源** | 训练 GPU（可直接用原生 `Qwen3.5-9B` 基座跑通链路，后续无缝切换 FineART SFT checkpoint 热启动） | **前期 100% 纯 CPU**（`$WM_RUNTIME/envs/fineart-mujoco-py310`），仅最后对照微调/RL 时用卡 |
| **核心验证问题** | 不造任何慢思考监督数据、不抄任何专家动作 GT，只靠物理仿真环境交互与任务成败奖励，模型能涌现出多高的任务成功率与多长的前瞻规划链？ | 在**同一套双臂物理仿真环境**上，加上同图成败反事实分支与 `<sim>` 过程保真惩罚后，能否攻克纯结果直接 RL 难以探索出来的换手、扶稳防滑与长程协同？ |
| **允许修改的代码范围**<br>*(防双窗口 Git 冲突)* | • `configs/training/rl/{bimanual_direct_*,robotwin_*}`<br>• `wmllm/trainer/backends/{swift,areal}/*`<br>• `wmllm/reward/causal_trace.py`（仅 `outcome_only` 物理进度塑形分支） | • `wmllm/env/bimanual_code/*`（**两条 RL 线共用的物理仿真底座**）<br>• `tools/data/{synthesize_bimanual_causal_traces,annotate_fineart_world_states,compile_slow_sft_jsonl}.py`<br>• `configs/training/rl/bimanual_causal_*`<br>• `wmllm/eval/state_predict.py` |
| **只读冻结契约**<br>*(双方均勿单边破坏)* | `wmllm/api/{types.py, protocol.py, causal.py}`、`configs/protocols/state/world_state_v1/schema.json`（如需扩字段，仅向后兼容追加可选键） | 同左；产出的共享仿真任务清单与配对数据集统一写入 `${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/`（不入 Git，供窗口 A 直接只读消费） |

> **铁律**：真机离线数据（`offline_fineart`）**仅作为第 4 节的离线几何评测标尺**，严禁拿离线专家动作 GT 算距离伪装成 RL 训练；所有 RL 训练必须接入真实物理仿真环境（`bimanual_code` 或 `RoboTwin 2.0`）以物理任务达成为目标。

---

## 2. 窗口 A 执行清单：直接 RL 路线（Direct RLVR）

### 2.1 开跑前必查的 3 个实战暗礁（务必先核对）
1. **模型起点与后续 Megatron SFT 权重转 HF**：前期可直接用原生 HuggingFace 格式的 `${MODELS_DIR}/Qwen/Qwen3.5-9B` 基座跑通仿真 RL 全链路（注意基座未背过动作语法，需在 `protocol.robot_prompt_file` 传入完整坐标与带正负号命令规范）；待主力 SFT（`TRAIN_BACKEND: megatron`）产出理想步数后，先导出为标准 HuggingFace `safetensors` 目录再喂给 `ms-swift` / `AReaL` / `SGLang`。
2. **量纲严格保持 `position_unit: cm`**：主力 SFT 与无头双臂仿真引擎已统一采用 `position_unit: cm`（末端坐标与 `move` 为 `cm`，`rotate` 为 `deg`，`grip` 为 `0..44 mm`）。RL YAML 中 `protocol.position_unit` 必须保持 `cm`（现有 `bimanual_direct_free_cot_grpo_smoke.yaml` 与 `robotwin_smoke.yaml` 均已对齐为 `cm`）。
3. **Qwen3.5 `thinking` 前缀开关与截断长度**：
   - 主力 FAST SFT 配方设置了 `enable_thinking: false` + `add_non_thinking_prefix: true`（即习惯直出空 `<think>\n\n</think>`），而原生 `Qwen3.5-9B` 基座默认开启思考。
   - 若跑 **`FAST` 仿真闭环 RL**：保持 `context.think_mode: fast` 并显式关闭模板 `enable_thinking`，`max_completion_length: 384`。
   - 若跑 **`SLOW_FREE` 自然语言慢思考直接 RL**：必须设 `context.think_mode: slow_free`，确保推理模板开启思考（**不预填闭合的空 `<think></think>`**），并将 `max_completion_length` 设为 **`1024 ~ 1536`**（防止 `<think>` 写太长把后面的动作 JSON 截断拿 `-0.5` 格式罚分）。

### 2.2 分步执行路线（纯物理仿真交互，零动作 GT 依赖）

#### 步骤 A1：无头同构双臂物理仿真“纯任务结果奖励”直接 RL（与路线三共用物理引擎、同台对照基线）
- **起点配置**：[`configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml`](../configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml)（使用 `wmllm_bimanual_exec`，即 `reward_style="outcome_only"`：`<think>` 完全自由自然语言，没有任何专家动作 GT，只把模型输出的 `1..24` 步 `ee_delta` 丢进同构 Trossen MuJoCo 双臂引擎真跑接触物理看任务成败；正式训练将 `max_steps` 扩至 `300 ~ 1000`、`num_generations: 8`）。
- **共享环境与任务清单**：与路线三共用 `wmllm/env/bimanual_code` 物理引擎，直接读取 `${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/train/rlvr_manifest.jsonl`（全量生成完前可先用 `synthesize_bimanual_causal_traces.py` 合成 40 条任务清单快速开跑）。
- **启动命令**：
  ```bash
  bash scripts/train/run_rl.sh \
    --RL_CONFIG=configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml \
    --MODEL_DIR=${MODELS_DIR}/Qwen/Qwen3.5-9B \
    --WM_TASK_MANIFEST=${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/train/rlvr_manifest.jsonl
  ```
- **重点观察与整改点（冷启动稀疏奖励坍缩处理）**：
  - 盯紧组内奖励标准差（`reward_std`）、物理任务成功率（`task_success`）与格式截断率。
  - 4 步短链场景（`hold_and_pull`、`simultaneous_lift`）通常较快采样出正物理进度样本；但 11 步跨阶段长链（`handover_reorient`、`obstacle_deconfliction`）若初期 8 次采样全 0 分（`reward_std == 0`），需在 [`wmllm/reward/causal_trace.py`](../wmllm/reward/causal_trace.py) 的 `outcome_only` 分支打开**基于物理状态的密集进度塑形分**（如“末端靠近待操作物物理距离缩减分 + 成功抓起/推开中间物理里程碑分”，严禁引入专家轨迹模仿项）。

#### 步骤 A2：RoboTwin 2.0 多轮视觉闭环物理交互 RL
- **起点配置**：[`configs/training/rl/robotwin_smoke.yaml`](../configs/training/rl/robotwin_smoke.yaml)（`AReaL-v2` + `SGLang` + SAPIEN/PhysX 多相机实时渲染，默认 `terminal_binary` 纯物理终局 `0/1` 成败奖励），验证多轮视觉闭环下的“首轮抓偏 → 看见新渲染画面/护栏报错 → 次轮慢思考修正直到任务达成”。

---

## 3. 窗口 B 执行清单：无头双臂仿真、反事实造数与因果内化路线

### 3.1 分步执行路线（前期纯 CPU 运行，零显卡占用）

#### 步骤 B1：无头引擎与真机 FineART 数据的 4 项分布对齐体检（第一优先级！）
在混训或对比前，先在 `$WM_RUNTIME/envs/fineart-mujoco-py310` 下核对并校准无头引擎与真机 FineART SFT 数据的同构度：
1. **Prompt 与量纲逐字符核对**：确认 [`synthesize_bimanual_causal_traces.py`](../tools/data/synthesize_bimanual_causal_traces.py) 输出样本的 User Prompt 与 `FineARTFastDataset(..., position_unit="cm")`（[`wmllm/dataset/`](../wmllm/README.md)）在相机占位符 `<IMAGE_1>..<IMAGE_4>`、机器人状态单位（`cm / deg / mm`）及 `move / rotate / grip` 小数位上 100% 一致（注意检查脚本默认 `position_unit` 参数，合成正式数据时务必显式对齐 `cm`！）。
2. **首帧四相机画风与分辨率对齐**：抽检 `cam_high / cam_low / cam_left_wrist / cam_right_wrist` 四张渲染图（对齐 FineART `640×360` 比例、视野覆盖范围及域随机化光照/桌面纹理），确保双臂夹爪与桌面刚体在四视角中清晰可辨、无穿模或视野裁切。
3. **单步 `ee_delta` 幅度与物理步进标定**：统计无头引擎生成的 `4..11` 步动作链单步位移/夹爪变化分布，与真机 `fineart_fast` 轨迹分布比对；必要时微调 [`wmllm/api/causal.py`](../wmllm/api/causal.py)（`compile_skill_chain_to_ee_delta` 分段步数）与 [`wmllm/env/bimanual_code/engine.py`](../wmllm/env/bimanual_code/engine.py)（阻尼接触参数），让无头环境学出的步幅可直接平滑迁移真机。
4. **高并发 RPC Worker 压测**：写一个 16~32 并发进程压测脚本连续跑 1000 次 `score_causal_trace`，确保 [`wmllm/env/bimanual_code/worker.py`](../wmllm/env/bimanual_code/worker.py) 遇到极端畸形 `ee_delta` 时不卡死、内存不增长、超时可干净自愈。

#### 步骤 B2：在共享盘批量合成第一版正式配对数据集 `bimanual_causal_v1`
- 将训练集与验证集按随机种子段严格隔离落盘到 `${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/`（同时供窗口 A 与窗口 B 使用）：
  ```bash
  # 合成训练集（例如 4 场景 × 200 组随机初始位姿，同时产出 free_cot 与 sim_cot 同源配对数据 + RLVR 清单）
  python3 tools/data/synthesize_bimanual_causal_traces.py \
    --out-dir ${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/train \
    --episodes-per-scenario 200 --seed 42 --cot-style both

  # 合成独立盲测/验证集（全新种子 10000，严禁与训练集重叠）
  python3 tools/data/synthesize_bimanual_causal_traces.py \
    --out-dir ${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/val \
    --episodes-per-scenario 50 --seed 10000 --cot-style both
  ```

#### 步骤 B3（衔接路线二）：真机状态补标与“真机 + 无头反事实”双流合流编译
- 用 [`tools/data/annotate_fineart_world_states.py`](../tools/data/annotate_fineart_world_states.py) 对真机 FineART 采样证据做状态/原语打标与静止伪切点清洗，再用 [`tools/data/compile_slow_sft_jsonl.py`](../tools/data/compile_slow_sft_jsonl.py) 与 `bimanual_causal_v1` 合流编译，得到兼顾“真机真实视觉锚定”与“无头反事实动力学”的混合慢思考 SFT 数据集（兼容 `chat_files` 数据源直接混入 `honey_vqa` 训练）。

#### 步骤 B4：跑通核心 `2 × 2` 消融实验并扩充双臂场景资产
- **最小硬核对照矩阵**（回答“到底要不要构造反事实数据、到底要不要 `<sim>` 结构化探针与过程保真奖励”）：
  1. **窗口 A 基线**：`SFT 热启动 + bimanual_direct_free_cot_grpo`（纯结果奖励 `wmllm_bimanual_exec`，自由自然语言思考）；
  2. **窗口 B 实验组 1**：`free_cot 反事实 SFT 冷启动 + 纯结果 RL`；
  3. **窗口 B 实验组 2**：`sim_cot (<sim> 探针) 反事实 SFT 冷启动 + 过程防瞎编 & 结果双奖励 RL`（[`configs/training/rl/bimanual_causal_swift_grpo_smoke.yaml`](../configs/training/rl/bimanual_causal_swift_grpo_smoke.yaml)，`wmllm_causal_trace` = `0.45·R_world + 0.45·R_task + 0.10·R_bridge`）。
- **后续场景扩充点**：4 场景 MVP 跑出显著差距后，在 [`wmllm/env/bimanual_code/scenarios.py`](../wmllm/env/bimanual_code/scenarios.py) 中按同样模块化接口扩充更多双臂刚体/铰接体任务（如翻盖盒一手掀盖一手取物、双臂接力避高耸隔板、插销拔除防带出等）。

---

## 4. 双窗口统一客观验收与同台PK命令

两个窗口跑出的任何 Checkpoint，统一用以下四把零主观权重的标尺评测，并一键汇成一页对比报告：

```bash
# 尺子 1：FineART 真机留出集离线几何精度（位移 mm / SO(3) 角度 / 夹爪 F1）
bash scripts/eval/run_eval.sh \
  --MODEL_DIR=/path/to/ckpt --MANIFEST=/path/to/fineart_val_192.jsonl \
  --THINK_MODE=slow_free --OUT_DIR=/tmp/eval_ckpt

# 尺子 2：同图好坏动作反事实识破率 + 4 大双臂场景只看首帧图的一次长链达成率
python3 -m wmllm.eval state-predict \
  --dataset ${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/val/sft_chat.jsonl \
  --bimanual-benchmark --episodes-per-scenario 50 --seed-offset 10000 \
  --base-url http://127.0.0.1:30000/v1 --model-name Qwen3.5-9B \
  --think-mode slow_free --out-dir /tmp/eval_ckpt

# 尺子 3（按需）：RoboTwin 2.0 3D 物理仿真多轮闭环成功率与自救率
python3 -m wmllm.eval sim-closed-loop \
  --env robotwin --tasks click_bell --base-url http://127.0.0.1:30000/v1 \
  --model-name Qwen3.5-9B --think-mode slow_free --out-dir /tmp/eval_ckpt

# 尺子 4：通用/空间问答防遗忘抽测
python3 -m wmllm.eval vqa-guard \
  --dataset /path/to/vqa_guard_val.jsonl \
  --base-url http://127.0.0.1:30000/v1 --model-name Qwen3.5-9B \
  --out-dir /tmp/eval_ckpt

# 一键生成跨窗口同台对比报告（comparison.json / comparison.md / comparison.html）
python3 -m wmllm.eval compare \
  --baseline "SFT-Base=/tmp/eval_sft_base" \
  --run "PlanA-DirectRL=/tmp/eval_plan_a" \
  --run "PlanB-CausalRLVR=/tmp/eval_plan_b" \
  --out-dir /tmp/eval_ab_comparison
```
