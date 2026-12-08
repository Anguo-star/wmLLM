# `wmllm/reward/` · RL 奖励打分模块

在模型推理生成动作后，为其计算 **RL 训练奖励（Reward）与 GRPO 组内相对优势（Advantage）**。纯 CPU 运行（`~0.05 ms/条`，零 PyTorch 依赖），与客观评测模块 [`wmllm/eval/`](../eval/README.md) 独立解耦。

| 文件 | 作用 |
| --- | --- |
| [`verifier.py`](verifier.py) | 仿真闭环校验器（`TerminalBinaryVerifier`、`StagedProgressVerifier`）与真机离线校验器（`OfflineFineARTVerifier`） |
| [`reward.py`](reward.py) | 统一罚分/奖励合成（`RewardComposer`）与零方差采样组过滤（`is_group_informative`） |
| [`fineart.py`](fineart.py) | 供外部或 RL 框架直接调用的单条/成组打分接口（`FineARTRLRewardScorer`） |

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
