# `wmllm/` · 核心 Python 包

`wmllm` 是仓库唯一核心 Python 包，按“协议契约 → 数据/损失 → 环境/奖励/闭环流 → 训练与评测”分层。除 `loss/` 与 `trainer/backends/` 外，其余子包**零 PyTorch / 零训练框架依赖**，可在纯 CPU 或隔离仿真进程中直接导入。

## 子包速查

| 子包 | 做什么 | 详细文档 |
| --- | --- | --- |
| `wmllm/api/` | 数据结构（`TaskSpec`, `Observation`, `ActionBatch`）与动作协议解析（`FineARTEeDeltaProtocol`） | — |
| `wmllm/dataset/` | 统一 `datasets` 数据源注册表（`fineart_fast`、`honey_vqa`、`chat_files`）与训练/推理共用的单源 Prompt 渲染 | — |
| `wmllm/loss/` | SFT 阶段数字 token 加权损失插件（`num_loss_*`） | — |
| `wmllm/env/` | 交互环境后端：`mock`、`offline_fineart`（离线物理误差测量）、`rpc/` 隔离桥与 `robotwin/`、`libero/` | [environments/sim/README.md](../environments/sim/README.md) |
| `wmllm/reward/` | RL 奖励与 GRPO 组优势打分（仿真终局/分段校验器 + 离线五档门控打分器） | [reward/README.md](reward/README.md) |
| `wmllm/workflow/` | 多轮闭环上下文窗口（`ContextWindow`）、同步/异步执行器（`EpisodeRunner` / `AsyncEpisodeDriver`）与轨迹落盘 | — |
| `wmllm/trainer/` | SFT / RL 训练入口（`sft.py`, `rl.py`）与外部框架适配（`backends/{swift, areal, verl}`） | [trainer/README.md](trainer/README.md) |
| `wmllm/eval/` | 模型客观定量评测客户端、离线动作评测与可视化报告（`badcases.html`） | [eval/README.md](eval/README.md) |

## 快速指引

- **跑训练（SFT / RL）**：见 [trainer/README.md](trainer/README.md)
- **跑模型评测（命令行或 Python 模块）**：见 [eval/README.md](eval/README.md)
- **推理后单独计算 RL Reward / GRPO Advantage**：见 [reward/README.md](reward/README.md)
