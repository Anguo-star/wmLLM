# `wmllm/` · 核心 Python 包

`wmllm` 是仓库唯一核心 Python 包（对标 `AReaL-v2/areal`），将契约、数据集、损失、交互环境、校验与奖励、多轮闭环流、训练与评测清晰分层。除 `loss/` 与 `trainer/backends/` 外，其余核心子包（`api / dataset / env / reward / workflow / eval`）**零 PyTorch / 零训练框架依赖**，可在纯 CPU 与隔离仿真进程中安全导入。

## 子包速查

| 子包 | 职责 |
| --- | --- |
| `wmllm/api/` | 不可变契约与抽象协议：`types.py`（`TaskSpec`, `Observation`, `ActionBatch`, `EpisodeRecord`, `EnvBackend`）与 `protocol.py`（`FineARTEeDeltaProtocol`，复用 `wmllm.dataset.fineart_fast`） |
| `wmllm/dataset/` | 跨阶段共享数据集与单源 Prompt 渲染（`FineARTFastDataset`, `render_fast_system`, `render_fast_user`） |
| `wmllm/loss/` | 自定义数字损失插件（`num_loss_targets.py`, `num_loss_sft.py`, `num_loss_megatron.py`） |
| `wmllm/env/` | 交互与仿真环境注册表（`registry.py`）、`mock.py`、`offline_fineart.py`（轨道 A 离线确定性 RLVR）、`rpc/`（进程隔离 JSON-RPC 桥）、`robotwin/`、`libero/` |
| `wmllm/reward/` | 特权校验器（`TerminalBinaryVerifier`, `StagedProgressVerifier`, `OfflineFineARTVerifier`）与 RL 奖励组合（`RewardComposer`, `is_group_informative`） |
| `wmllm/workflow/` | 框架无关多轮闭环执行流：`ContextBudget` / `ContextWindow`、同步 `EpisodeRunner`、异步 `AsyncEpisodeDriver` 与 `TrajectorySink` 轨迹落盘 |
| `wmllm/trainer/` | 阶段训练入口（`sft.py`, `rl.py`）与外部训练框架适配子目录 `backends/{swift, areal, verl}`（详见 [trainer/README.md](trainer/README.md)） |
| `wmllm/eval/` | 解耦式统一评测套件：`client.py`（vLLM/SGLang OpenAI-compatible 推理客户端、`StaticWaitPolicyClient`、`MockPolicyClient`）、`fineart_offline.py`（FineART 离线定量动作评测 + 离线 Badcase HTML），及后续闭环/状态预测/防遗忘评测 |

## 最小使用示例（纯 CPU）

```python
from wmllm.api import FineARTEeDeltaProtocol, TaskSpec
from wmllm.env import create_env
from wmllm.reward import create_verifier
from wmllm.workflow import ContextBudget, EpisodeRunner, TrajectorySink

runner = EpisodeRunner(
    backend=create_env("mock"),
    protocol=FineARTEeDeltaProtocol(position_unit="cm"),
    verifier=create_verifier("staged_pick_place"),
    budget=ContextBudget(max_turns=6, max_history_turns=2, keep_images_for_last_k_turns=1),
    sink=TrajectorySink("/tmp/wm_rollouts.jsonl"),
)
record = runner.run_episode(
    TaskSpec(task_id="demo_0", instruction="Pick block and place into bin."),
    policy_fn=my_policy,  # (messages, frames, turn_idx) -> str
)
```

## 双轨统一支持（轨道 A 离线 RLVR + 轨道 B 物理仿真）

- **轨道 A（离线可验证 RLVR）**：使用 `env_backend="offline_fineart"`、`verifier="offline_fineart"`、`max_turns=1`，直接消费 FineART 真机四视角与动作真值，零仿真器依赖即可在纯 CPU 或 `AReaL-v2` 8×H800 上跑通确定性奖励与 GRPO 训练。
- **轨道 B（可执行物理仿真）**：在 `wmllm/env/<sim>/` 成对提供 `env.py`（继承 `SubprocessRpcEnvBackend`）与隔离进程 `worker.py`（详见 [environments/sim/README.md](../environments/sim/README.md)），注册后即可与轨道 A 无缝混合训练。

## 离线定量动作评测（`wmllm.eval.fineart_offline`）

```bash
# 1. 导出 episode-disjoint (group-6) 任务均衡验证清单（记录 manifest_sha256）
python tools/data/export_fineart_rlvr_manifest.py \
  --out-dir /tmp/fineart_val_manifest \
  --train-samples 0 --val-samples 192 --stride 250 --balance-by-task

# 2. 对本地 vLLM / SGLang 推理服务执行离线定量评测并输出 predictions.jsonl / summary.json / badcases.html
python -m wmllm.eval.fineart_offline \
  --manifest /tmp/fineart_val_manifest/val.jsonl \
  --out-dir /tmp/fineart_eval_out \
  --base-url http://127.0.0.1:30000/v1 \
  --model Qwen3.5-9B --think-mode fast --position-unit cm --concurrency 8
```
