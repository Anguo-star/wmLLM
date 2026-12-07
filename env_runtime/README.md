# `env_runtime/` · 跨阶段共享的具身闭环运行时

`env_runtime` 是 SFT 离线闭环评测、在线 RL rollout 与多轮纠错轨迹采集的共用底座。**零 PyTorch / 零训练框架依赖**，可在纯 CPU 环境下跑通完整测试与数据采集。

## 文件速查

| 文件 | 职责 |
| --- | --- |
| [types.py](types.py) | 不可变契约：`TaskSpec`, `CameraFrame`, `ArmState`, `Observation`, `ActionBatch`, `StepOutcome`, `VerifyResult`, `TurnRecord`, `EpisodeRecord` |
| [protocol.py](protocol.py) | `FineARTEeDeltaProtocol`：复用 [dataset/fineart_fast.py](../dataset/fineart_fast.py) 渲染，执行 `ee_delta_mm_deg_v3` 解析、单位换算、安全限幅与 `FAST`/`SLOW_SHORT` 校验 |
| [context.py](context.py) | `ContextBudget` + `ContextWindow`：控制最大轮数、历史轮数窗与最近 `k` 轮图像保留 |
| [verifier.py](verifier.py) | 策略不可见的特权校验：`TerminalBinaryVerifier`（0/1 终局）与 `StagedProgressVerifier`（4 阶段进度差分，防来回晃动刷分） |
| [reward.py](reward.py) | `RewardComposer`（`terminal_binary` / `progress_delta` / `hybrid`）与 GRPO 组方差过滤 `is_group_informative` |
| [runner.py](runner.py) | 同步多轮状态机 `EpisodeRunner`（解析失败自动生成可读反馈继续下一轮） |
| [driver.py](driver.py) | 异步多轮驱动 `AsyncEpisodeDriver`（供 `AReaL` / `verl` / `swift` 等任意异步生成回调复用） |
| [sink.py](sink.py) | 线程安全 JSONL 轨迹落盘 `TrajectorySink`，直连数据飞轮 |
| [backends/](backends/) | `EnvBackend` 注册表、`subprocess_rpc.py`（独立 `SIM_PYTHON` 超时隔离桥）、`mock.py`（零依赖双臂状态机）、`robotwin.py`、`libero.py` |

## 最小使用示例（纯 CPU）

```python
from env_runtime import (
    ContextBudget, EpisodeRunner, FineARTEeDeltaProtocol,
    TaskSpec, TrajectorySink, create_verifier,
)
from env_runtime.backends import create_env_backend

runner = EpisodeRunner(
    backend=create_env_backend("mock"),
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

## 接入新仿真器（2 步）

1. 在仿真器独立 Python 环境中提供 stdio JSON-RPC worker，响应 `reset`、`step`、`close` 并返回 `observation` 与 `privileged_state`（详见 [environments/sim/README.md](../environments/sim/README.md)）。
2. 在 `env_runtime/backends/` 继承 `SubprocessRpcEnvBackend` 并调用 `register_env_backend("my_sim", ...)` 即可直接被评测和所有训练后端复用。
