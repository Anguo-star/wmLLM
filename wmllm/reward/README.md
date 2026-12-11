# `wmllm/reward/` · RL 奖励打分模块

一句话定位：**`wmLLM` 的纯函数可验证物理仿真 RL 奖励层**——在模型输出动作后通过真实物理仿真环境（`bimanual_code` 无头双臂 MuJoCo 或 `RoboTwin 2.0` 3D 物理闭环）计算任务完成奖励（Reward）与 GRPO 组内相对优势（Advantage），同时服务 `ms-swift` GRPO 与 `AReaL-v2` 闭环 RL，并与客观评测模块 [`wmllm/eval/`](../eval/README.md) 严格分离。

```text
模型输出动作 ──┬─► 多轮视觉物理闭环 (RoboTwin / 真机) ──► 物理终局 0/1 校验 (TerminalBinary) 或无刷分净电势差 (StagedProgress)
              └─► 同构双臂无头刚体仿真 (bimanual_code) ─┬─► [outcome_only] 自由自然 <think> + 纯 ee_delta 1..24 步长动作链物理达成奖励
                                                       └─► [world_and_outcome] <sim> 探针快照校验 (0.45·R_world) + 物理达成 (0.45·R_task) + 快慢对齐 (0.10·R_bridge)
```

| 文件 | 一句话职责 |
| --- | --- |
| [`verifier.py`](verifier.py) | **物理特权状态校验器**：含仿真终局 `0/1` 校验、分段物理净进度校验与双臂因果轨迹校验（`BimanualCausalTraceVerifier`）。 |
| [`reward.py`](reward.py) | **奖励合成与组过滤**：组合格式/越界罚分（`RewardComposer`）并过滤全对/全错的零方差 GRPO 采样组。 |
| [`causal_trace.py`](causal_trace.py) | **双臂无头物理执行与因果内化奖励**：提供 `score_causal_trace` 与 `score_causal_trace_group`，通过无头 MuJoCo 毫秒级校验纯物理任务达成（`outcome_only`）或 `<sim>` 过程+终局双奖励（`world_and_outcome`）。 |

## 1. 怎么调用

- **`AReaL-v2` 在线 RL**：由 `scripts/train/run_rl.sh` 自动通过 `WmVlmRolloutWorkflow` 调用，无需手写代码。
- **`ms-swift` / 自定义脚本推理后单独打分**：

```python
from wmllm.reward.causal_trace import score_causal_trace, score_causal_trace_group

# 1) 单条回复物理仿真打分（reward_style="outcome_only" 为纯物理任务结果，零动作 GT）
res = score_causal_trace(task_spec, model_output_str, reward_style="outcome_only")
reward = res["reward"]

# 2) GRPO 采样组打分（一次算出一组采样的 rewards、归一化 advantages，以及是否有组内方差）
group = score_causal_trace_group(task_spec, [resp_1, resp_2, resp_3, resp_4], reward_style="outcome_only")
if group["informative"]:          # 过滤全对/全错的零方差组
    advantages = group["advantages"]
```

## 2. 打分规则说明

### 多轮视觉仿真闭环 RL（`RoboTwin 2.0` / 远程闭环）
- **默认 `terminal_binary`**：仿真器物理判定任务成功给 **`1.0`**，未完成给 **`0.0`**（最稳、零过程刷分、零动作 GT）。
- **长程任务可选 `staged_pick_place`**：按“物理接近 → 物理夹住 → 抬起 → 放入”净电势差计分，来回晃动正负抵消为 `0`。

### 同构双臂无头刚体仿真 RL（[`bimanual_code`](../env/bimanual_code/README.md)，路线一与路线三共用底座）
模型仅看首帧四图 $I_0$ 与目标 $G$，在单轮内输出 `<think>...</think>{1..24 步 ee_delta}`，由 `score_causal_trace` 按 `reward_style` 支持两种正交路线（`ms-swift` 与 `AReaL` 字节级一致）：
- **格式或限位越界**：语法非法或开启 `require_reasoning` 但空 `<think>` 给 `[-0.50, -0.25]`，夹爪超出 `[0, 44] mm` 给 `-0.20`；
- **模式 1 · `outcome_only`（路线一自由自然 CoT 直接 RL，`wmllm_bimanual_exec`）**：不约束 `<think>` 内部格式，直接在无头 Trossen MuJoCo 中执行完整 `1..24` 步 `ee_delta` 动作链，按真实物理达成度、效率与无碰撞安全给 `[0.0, 1.0]`；
- **模式 2 · `world_and_outcome`（路线三 `<sim>` 探针 + 结果双奖励，`wmllm_causal_trace` / `BimanualCausalTraceVerifier`）**：`0.45 * R_world + 0.45 * R_task + 0.10 * R_bridge ∈ [0.0, 1.0]`：
  - **`R_world`（世界推演保真度）**：通过无头快照分叉逐条校验 `<think>` 中内嵌的 `<sim>{"skill": ..., "pred": ..., "verdict": "reject|commit"}</sim>` 探针（同时兼容旧版 JSON `CausalTrace`）：既奖励诚实预判并拒绝（`"verdict": "reject"`）反事实死胡同，又核验 `"commit"` 步的预测状态锚点；若物理实际失败而模型脑补 `"progressed"`，该步保真度乘 `0.15` 重罚；
  - **`R_task`（纯 `ee_delta` 物理达成与安全效率）**：直接执行模型输出的 `ee_delta` 长动作链，考核真实物理完成度、步数效率与双臂碰撞惩罚；
  - **`R_bridge`（言行一致性）**：校验 `<think>` 中首个 `"commit"` 技能与实际输出的 `ee_delta` 起始运动臂及位移方向是否一致。
