# `wmllm/` · 核心 Python 包

`wmllm` 是仓库唯一核心 Python 包，把 **训练（SFT/RL）、客观评测、仿真与真机任务执行** 收敛在同一套轻量协议上。除 `loss/` 与 `trainer/backends/` 外，其余子包**零 PyTorch / 零 ROS / 零仿真器重依赖**，可在纯 CPU 或隔离进程中直接导入。

## 1. 一张图看懂各子包怎么配合

```text
                ┌──► trainer/ (ms-swift SFT & GRPO | AReaL-v2 异步闭环 RL) ◄── loss/ + reward/
                │
dataset/ + api/ ┼──► agent/   (快直出 | 慢纠偏 | 显式未来预演 | 双向策略服务)
  (统一协议契约) │       │
                │       ▼
                └──► workflow/ + env/ (离线真机回放 | RoboTwin 仿真 | 远程真机) ──► eval/ (纯客观物理评测)
```

## 2. 子包速查（每个子包只负责一块）

| 子包 | 一句话说明它干嘛 | 详细文档 |
| --- | --- | --- |
| `wmllm/api/` | **统一语言与契约**：定义观测 `Observation`、通用动作块 `ActionChunk`、带 4 维几何锚点的 `WorldState`、接地双臂原语与 `<sim>` 探针及弹性 `1..24` 步动作协议编解码 | — |
| `wmllm/dataset/` | **单源数据渲染**：管理数据源注册与 FineART Prompt 渲染，保证训练、评测、执行输入 100% 一致 | — |
| `wmllm/loss/` | **数值加权损失**：SFT 阶段对动作数字 token 加权的损失插件（`num_loss_*`） | — |
| `wmllm/agent/` | **具身决策主脑**：支持快直出、慢纠偏、显式未来预演（VLM / 视觉 WM / 影子仿真），兼容外部 `LaWAM/OpenPI` 并可反向暴露为标准策略服务 | [agent/README.md](agent/README.md) |
| `wmllm/env/` | **环境适配与通信**：含安全护栏 `EnvGuard`、离线几何评估 `offline_fineart`、无头双臂刚体因果引擎 `bimanual_code/`、`robotwin/`、`stdio/WebSocket` 隔离桥及 `remote.py` | [env/README.md](env/README.md) · [env/bimanual_code/README.md](env/bimanual_code/README.md) |
| `wmllm/workflow/` | **闭环回合调度**：管理多轮历史窗口 `ContextWindow`、同步/异步回合执行器与轨迹落盘 `TrajectorySink` | — |
| `wmllm/reward/` | **可验证 RL 奖励**：独立于评测之外的 5 层防作弊动作奖励、仿真进度校验、无头刚体双模（纯结果 / `<sim>` 探针+结果）奖励与 GRPO 组过滤 | [reward/README.md](reward/README.md) |
| `wmllm/eval/` | **纯客观四维评测**：覆盖真机离线动作、世界状态与反事实推演、仿真/真机闭环、通用 VQA 防遗忘及多模型对比 `comparison.html` | [eval/README.md](eval/README.md) |
| `wmllm/trainer/` | **可切换训练入口**：统一封装 `sft.py` / `rl.py`，按配置切换 `ms-swift`、`AReaL-v2`、`verl` 后端 | [trainer/README.md](trainer/README.md) |

## 3. 我该看哪份文档？

- **离线建模、换资产参数、从当前观测恢复环境** 👉 [Real2Sim 使用示例](../examples/real2sim/README.md)

- **用 Agent 跑任务、开未来预演或挂标准策略服务** 👉 [agent/README.md](agent/README.md)
- **接入 RoboTwin 2.0 仿真或远程真机环境** 👉 [env/README.md](env/README.md)
- **跑 SFT / RL 训练** 👉 [trainer/README.md](trainer/README.md)
- **跑模型客观物理评测与看 Badcase** 👉 [eval/README.md](eval/README.md)
- **单独给模型输出算 RL Reward / GRPO Advantage** 👉 [reward/README.md](reward/README.md)
