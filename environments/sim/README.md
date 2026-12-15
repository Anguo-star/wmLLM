# 外部仿真与无头物理引擎隔离契约（统一收拢于 `$WM_RUNTIME`）

物理仿真器与无头刚体引擎依赖独立渲染/物理内核，**严禁**装入 `swift-*` 或 `areal-py312` 训练环境，也**不依赖任何同级外部源码目录**。所有环境包、离线归档与 3D 资产统一安装在共享盘 `$WM_RUNTIME` 下，通过 `wmllm/env/rpc/` 子进程 `stdio` JSON-RPC 或远程 `WebSocket` 隔离通信：

| 后端 | 统一共享盘路径（`$WM_RUNTIME/...`） | 一键构建 / 校验入口 | 说明 |
| --- | --- | --- | --- |
| `mock` | 进程内纯标准库 | 无需安装 | 零依赖纯 Python 双臂抓放状态机，用于 CPU 单测与流水线干跑 |
| `bimanual_code` | `envs/fineart-mujoco-py310`（锁文件 [requirements-mujoco.lock](requirements-mujoco.lock)） | `bash scripts/env/setup_mujoco_env.sh` | 无头 Trossen 双臂刚体因果引擎（`mujoco==3.3.7`，仅关键帧渲染 + 亚毫秒物理推演） |
| `inspatio_mujoco` | `envs/inspatio-py312` · `simulators/inspatio-r2s2r` · `assets/inspatio/piper_public` | [安装脚本](../../scripts/env/setup_inspatio_env.sh) · [四布局实测](../../docs/simulation.html#inspatio) |
| `robotwin` | • 离线包：`offline/robotwin/`<br>• 3D 资产：`assets/robotwin/`<br>• 基准代码：`simulators/robotwin/`<br>• 启动器：`envs/robotwin/bin/sim_python.sh`（锁文件 [requirements-robotwin.lock](requirements-robotwin.lock)） | `bash scripts/env/setup_robotwin_env.sh` | `RoboTwin 2.0` 物理仿真基准（SAPIEN 3.0 + `mplib` + `curobo`，首次运行自动在节点本地 NVMe 解包修复并做 SHA256 校验，容器重启自愈） |
| `libero` | 预留 `envs/libero` | `LIBERO_PY_EXECUTABLE` | 单臂公开基准隔离环境扩展槽位 |

每次 RPC 调用均受独立超时保护并在挂死时按进程组强杀，防止单个渲染/物理卡顿拖垮并发 RL rollout。
