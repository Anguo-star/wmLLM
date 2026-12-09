# wmLLM 双窗口并行实操手册：方案 A（直接 RL 线）× 方案 B（无头仿真与反事实线）

> **用途**：本文件供**两个独立终端窗口 / Agent 会话**并行推进实战实验时直接读取。  
> **前置状态**：`Phase 0 ~ Phase 6` 顶层架构、统一协议、无头双臂物理引擎、双 RL 后端、造数编译器与四维客观评测代码已 100% 就位并通过单测（详见 [`eval_and_sim_execution_plan.md`](eval_and_sim_execution_plan.md)）。本手册聚焦**从代码骨架走向真实规模化训练与对照实验**的具体切入口、必查坑点与防冲突边界。

---

## 1. 双窗口分工总览与防冲突边界

两条线天然**一个用 GPU 训策略、一个用纯 CPU 造数与校准物理引擎**，可零抢卡同步推进：

| 维度 | 窗口 A：方案 A（直接 RL 路线 · GPU 侧） | 窗口 B：方案 B（无头仿真与反事实路线 · CPU 优先） |
| --- | --- | --- |
| **对应技术路线** | **路线一**：零慢思考 SFT 造数前置，靠 Prompt 约定 + 纯结果/几何奖励直接跑 GRPO / 异步 RL | **路线三（兼衔接路线二合流）**：无头 Trossen 双臂物理引擎对齐校准、成对反事实造数与过程防瞎编 RLVR |
| **算力资源** | 训练 GPU（复用正在训的 FineART SFT checkpoint 热启动） | **前期 100% 纯 CPU**（`$WM_RUNTIME/envs/fineart-mujoco-py310`），仅最后对照微调/RL 时用卡 |
| **核心验证问题** | 不造任何慢思考监督数据，只靠 Prompt 规矩 + 结果奖励，模型能涌现出多准的动作与多长的前瞻链？ | 加上同图成败反事实分支与 `<sim>` 过程保真惩罚后，能否攻克直接 RL 学不出来的换手、扶稳防滑与多步前瞻？ |
| **允许修改的代码范围**<br>*(防双窗口 Git 冲突)* | • `configs/training/rl/{fineart_*,bimanual_direct_*,robotwin_*}`<br>• `wmllm/trainer/backends/{swift,areal}/*`<br>• `wmllm/reward/fineart.py`<br>• `wmllm/reward/causal_trace.py`（仅 `outcome_only` 进度塑形分支） | • `wmllm/env/bimanual_code/*`<br>• `tools/data/{synthesize_bimanual_causal_traces,annotate_fineart_world_states,compile_slow_sft_jsonl}.py`<br>• `configs/training/rl/bimanual_causal_*`<br>• `wmllm/eval/state_predict.py` |
| **只读冻结契约**<br>*(双方均勿单边破坏)* | `wmllm/api/{types.py, protocol.py, causal.py}`、`configs/protocols/state/world_state_v1/schema.json`（如需扩字段，仅向后兼容追加可选键） | 同左；产出的共享数据集统一写入 `${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/`（不入 Git，供窗口 A 直接只读消费） |

---

## 2. 窗口 A 执行清单：直接 RL 路线（Direct RLVR）

### 2.1 开跑前必查的 3 个实战暗礁（务必先核对）
1. **Megatron SFT 权重转 HF 格式**：当前主力 SFT（如 `configs/training/sft/qwen3_5_9b_fp8_fineart_honey_vqa.yaml`）使用 `TRAIN_BACKEND: megatron` 训练；在喂给 `ms-swift rlhf (GRPO)`、`AReaL` 或 `SGLang` 评测前，需先将该步 checkpoint 导出为标准 HuggingFace `safetensors` 目录。
2. **量纲严格保持 `position_unit: cm`**：主力 SFT 配方已统一采用 `position_unit: cm`（末端坐标与 `move` 为 `cm`，`rotate` 为 `deg`，`grip` 为 `0..44 mm`）。RL YAML 中 `protocol.position_unit` 必须保持 `cm`（现有 `fineart_swift_grpo_smoke.yaml` 与 `bimanual_direct_free_cot_grpo_smoke.yaml` 已对齐为 `cm`）。
3. **Qwen3.5 `thinking` 前缀开关与截断长度**：
   - 主力 FAST SFT 配方设置了 `enable_thinking: false` + `add_non_thinking_prefix: true`（即习惯直出空 `<think>\n\n</think>`）。
   - 若在窗口 A 跑 **`FAST` 直接 RL**（只精调动作数值）：保持 `context.think_mode: fast`，`max_completion_length: 384`。
   - 若在窗口 A 跑 **`SLOW_FREE` 自然语言慢思考直接 RL**：必须设 `context.think_mode: slow_free`，确保推理模板**不预填闭合的空 `<think></think>`**，并将 `max_completion_length` 设为 **`1024 ~ 1536`**（防止 `<think>` 写太长把后面的动作 JSON 截断拿 `-0.5` 格式罚分）。

### 2.2 分步执行路线

#### 步骤 A1：真机离线五档几何 GRPO（0 仿真依赖，最快跑通 RL 闭环）
- **起点配置**：[`configs/training/rl/fineart_swift_grpo_smoke.yaml`](../configs/training/rl/fineart_swift_grpo_smoke.yaml)（复制派生正式实验 YAML，如 `fineart_direct_grpo.yaml`，将 `max_steps` 扩至 `300 ~ 1000`、`num_generations: 8`）。
- **启动命令**：
  ```bash
  bash scripts/train/run_rl.sh \
    --RL_CONFIG=configs/training/rl/fineart_swift_grpo_smoke.yaml \
    --MODEL_DIR=/path/to/exported_hf_sft_ckpt \
    --WM_TASK_MANIFEST=/path/to/fineart_rl_train.jsonl
  ```
- **重点观察与整改点**：
  - 盯紧训练日志中的奖励均值、组内标准差（`reward_std`）与格式非法率：若 `SLOW_FREE` 下模型思考过长导致 JSON 截断，在奖励中加轻度思考超长惩罚或收紧 System Prompt 字数建议（如“思考不超过 4 句话”）。
  - 每 200 步跑一次 [`scripts/eval/run_eval.sh`](../scripts/eval/run_eval.sh)（`--THINK_MODE=fast` / `slow_free`）与 `vqa-guard`，确认 `Chunk ADE`、旋转测地角、夹爪开合宏 F1 相比纯 SFT 改善且通用 VQA 不退化。

#### 步骤 A2：无头物理引擎“纯结果奖励”直接 RL（与窗口 B 同台对照基线）
- **起点配置**：[`configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml`](../configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml)（使用 `wmllm_bimanual_exec`，即 `reward_style="outcome_only"`：`<think>` 完全自由自然语言，只把输出的 `1..24` 步 `ee_delta` 丢进无头双臂引擎真跑看成败）。
- **数据源**：直接读取窗口 B 生成好的 `${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/rlvr_train.jsonl`（窗口 B 未生成完前可先合成 40 条小集合冒烟）。
- **启动命令**：
  ```bash
  bash scripts/train/run_rl.sh \
    --RL_CONFIG=configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml \
    --MODEL_DIR=/path/to/exported_hf_sft_ckpt \
    --WM_TASK_MANIFEST=${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/rlvr_train.jsonl
  ```
- **重点观察与整改点（冷启动稀疏奖励坍缩处理）**：
  - 4 步短链场景（`hold_and_pull`、`simultaneous_lift`）通常较快采样出正样本；但 11 步跨阶段长链（`handover_reorient`、`obstacle_deconfliction`）若初期 8 次采样全 0 分（`reward_std == 0`），需在 [`wmllm/reward/causal_trace.py`](../wmllm/reward/causal_trace.py) 的 `outcome_only` 分支打开**分段密集进度塑形分**（如“末端靠近待操作物距离缩减分 + 成功抓起/推开中间里程碑分”）。

#### 步骤 A3（进阶）：RoboTwin 2.0 多轮闭环交互 RL
- **起点配置**：[`configs/training/rl/robotwin_smoke.yaml`](../configs/training/rl/robotwin_smoke.yaml)（`AReaL-v2` + `SGLang` 多轮视觉/报错反馈闭环），验证“首轮抓偏 → 看见新画面/报错 → 次轮慢思考修正”。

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
  --dataset ${DATA_DIR}/processed/llm_wm/bimanual_causal_v1/val/val_sft.jsonl \
  --bimanual-benchmark \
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
