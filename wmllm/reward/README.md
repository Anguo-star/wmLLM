# `wmllm/reward/` · RL 奖励打分模块

一句话定位：**`wmLLM` 的纯函数可验证 RL 奖励层**——在模型输出动作后计算 RL 训练奖励（Reward）与 GRPO 组内相对优势（Advantage），纯 CPU 运行（`~0.05 ms/条`，零 PyTorch 依赖），同时服务 `ms-swift` GRPO 与 `AReaL-v2` 闭环 RL，并与客观评测模块 [`wmllm/eval/`](../eval/README.md) 严格分离。

```text
模型输出动作 ──► 轨道 A (真机离线 RLVR) ──► 五档硬门控防作弊打分 (语法 → 限位 → 意图 → 归一化误差下降 × 静止轴稳定)
             └─► 轨道 B (仿真/真机闭环) ──► 物理终局 0/1 校验 (TerminalBinary) 或无刷分净电势差 (StagedProgress)
```

| 文件 | 一句话职责 |
| --- | --- |
| [`verifier.py`](verifier.py) | **特权状态校验器**：含仿真终局 `0/1` 校验、分段净进度校验与真机离线几何校验。 |
| [`reward.py`](reward.py) | **奖励合成与组过滤**：组合格式/越界罚分（`RewardComposer`）并过滤全对/全错的零方差 GRPO 采样组。 |
| [`fineart.py`](fineart.py) | **即插即用打分函数**：提供无状态的 `score_fineart_response` 与 `score_fineart_group` 供任意 RL 框架直接调用。 |

## 1. 怎么调用

- **`AReaL-v2` 在线 RL**：由 `scripts/train/run_rl.sh` 自动通过 `WmVlmRolloutWorkflow` 调用，无需手写代码。
- **`ms-swift` / `verl` / 自定义脚本推理后单独打分**：

```python
from wmllm.reward import score_fineart_group, score_fineart_response

# 1) 单条回复打分（task_or_row 可传 TaskSpec 或原始 FineART JSONL 行 dict）
res = score_fineart_response(task_or_row, model_output_str)
reward = res["reward"]

# 2) GRPO 采样组打分（一次算出一组采样的 rewards、归一化 advantages，以及是否有组内方差）
group = score_fineart_group(task_or_row, [resp_1, resp_2, resp_3, resp_4])
if group["informative"]:          # 过滤全对/全错的零方差组
    advantages = group["advantages"]
```

## 2. 打分规则说明

### 仿真闭环 RL（轨道 B）
- **默认 `terminal_binary`**：仿真器物理判定成功给 **`1.0`**，未完成给 **`0.0`**（最稳、零过程刷分）。
- **长程任务可选 `staged_pick_place`**：按“接近 → 夹住 → 抬起 → 放入”净进度差计分，来回晃动正负抵消为 `0`。

### 真机离线动作 RL（轨道 A，`offline_fineart`）
按**五档严格分层门控**打分（低层错误一票否决，绝不能靠位置接近蹭高分，也不设人为 `sigma` 权重）：

| 分数区间 | 对应情况 | 设计目的 |
| --- | --- | --- |
| **`[-0.50, -0.25]`** | JSON 或动作命令语法解析失败 | 逼模型先输出合法协议，严格低于一切合法输出 |
| **`-0.20`** | 夹爪行程超出 `[0, 44] mm` 机械限位 | 硬件安全一票否决，越界绝不得正分 |
| **`0.00` 或 `0.025`** | 动错左右手、偷懒全 `wait`、或夹爪“开/合”反了 | 杜绝“原地不动刷分”和“该抓时松手掉物” |
| **`[0.05, 1.00)`** | 工作臂和夹爪方向全对，按**相对原地不动的轨迹误差下降比例**给分 | 大跨度移动（`10 cm`）与精细对准（`0.5 cm`）尺度公平；伪微颤（`+0.01 cm`）或乱扭静止轴均只得 `~0.05` 低分 |
| **`1.00`** | 步数与全自由度轨迹跟专家完全重合 | 满分锚点 |
