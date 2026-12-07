# 外部仿真器进程隔离契约

物理仿真器（RoboTwin / SAPIEN、LIBERO / MuJoCo、RoboDojo / Isaac Sim）依赖特定渲染与物理引擎版本，**严禁**装入 `swift-*` 或 `areal-py312` 训练环境。

`env_runtime/backends/subprocess_rpc.py` 统一通过子进程 stdio 换行分隔 JSON-RPC 与仿真器通信：

| 后端 | 环境变量 | 说明 |
| --- | --- | --- |
| `mock` | 无需配置 | 零依赖双臂抓放状态机，用于 CPU 单测与全链路干跑 |
| `robotwin` | `ROBOTWIN_PY_EXECUTABLE`, `ROBOTWIN_ROOT` | 指向独立 RoboTwin Python 环境与仓库根目录 |
| `libero` | `LIBERO_PY_EXECUTABLE` | 预留扩展，指向独立 LIBERO Python 环境 |

每次 RPC 调用均受独立超时保护并在挂死时按进程组强杀，防止单个渲染/物理卡顿拖垮并发 RL rollout。
