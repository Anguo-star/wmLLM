# `wmllm/env/` · 仿真与真机环境适配层

一句话定位：**`wmLLM` 的身体与环境连接层**——用统一的 `reset / step / close` 接口和外层安全护栏 `EnvGuard`，把离线真机回放、`RoboTwin 2.0` 物理仿真以及远程真机（如 Trossen / `LeRobot`）隔离开来，保证主脑与训练框架**零 ROS / 零渲染库 / 零物理引擎重依赖**。

---

## 1. 一张图看懂环境隔离通信与安全护栏

```text
  Agent / RL / Eval (主进程，零仿真/ROS依赖)
         │
         ▼  ActionChunk (支持 ee_delta 文本位移 | ee_pose 末端位姿 | joint_pos 关节角)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ EnvGuard (guard.py 薄安全护栏)                                       │
  │ • 预拦截工作空间越界、夹爪超限、NaN/Inf 异常值                         │
  │ • 底层控制器报错自动转成模型能读懂的自然语言 feedback                  │
  │ • 透传真机手柄人工接管信号 (intervened=True) 供纠错轨迹回收             │
  └──────┬─────────────────────┬───────────────────────┬───────────────────────┐
         │ (进程内纯 Python)   │ (隔离无头物理 JSON-RPC)│ (隔离视觉仿真 JSON-RPC)│ (跨工控机 WebSocket)
         ▼                     ▼                       ▼                       ▼
  offline_fineart / mock   bimanual_code/worker.py  robotwin/worker.py      remote.py ──► 真机边缘端
  (离线真机评估 & 单测)    (Trossen 无头刚体因果引擎，(原生 ee/qpos 物理闭环， (Trossen ROS2 / LeRobot)
                            ~12ms/分支，0 GPU 显存)    支持 PhysX 影子快照回滚)
```

---

## 2. 模块清单（每个文件只干一件事）

| 文件 / 目录 | 一句话职责 |
| --- | --- |
| `registry.py` | **一键环境工厂**：通过 `create_env("mock" \| "offline_fineart" \| "bimanual_code" \| "robotwin" \| "remote")` 统一创建环境。 |
| `guard.py` | **安全护栏 (`EnvGuard`)**：任何环境外面套一层即可获得边界限位保护、控制器报错转自然语言反馈与人工接管标记透传。 |
| `offline_fineart.py` | **真机离线几何引擎**：零仿真回放 FineART 48 任务真机数据，精确计算三维位移、`SO(3)` 旋转与夹爪轨迹误差。 |
| `mock.py` | **纯 CPU 双臂状态机**：1 秒跑完完整“靠近→抓取→抬升→放入”闭环，用于快速单测与流水线干跑。 |
| `rpc/client.py` & `rpc/server.py` | **同机进程隔离桥**：父子进程通过换行 JSON-RPC 通信，自动把仿真器 C++/Python `stdout` 杂日志重定向到 `stderr` 并带超时强杀。 |
| `rpc/ws.py` & `rpc/msgpack_numpy.py` | **内置高速 WebSocket 线**：不装第三方 `websockets` 库也能毫秒级传输多相机图像与动作张量。 |
| `remote.py` | **跨机远程环境桥**：让工控机或远端渲染容器用 `WebsocketEnvServer` 挂起环境，主控端用 `create_env("remote", uri=...)` 直连。 |
| [`bimanual_code/`](bimanual_code/README.md) | **无头 Trossen 双臂刚体因果引擎**：加载真机同款 URDF 与四相机标定，支撑仅首帧/扰动帧稀疏渲染反事实数据合成与毫秒级 `R_world + R_task` 轨迹内化 RLVR。 |
| `robotwin/` | **`RoboTwin 2.0` 仿真适配**：`env.py`（主控端启动器）+ `worker.py`（在隔离 RoboTwin 环境里直接调用原生 `take_action('ee'\|'qpos')`）。 |
| `libero/` | **扩展槽位**：预留单臂公开榜单隔离环境适配。 |

---

## 3. 典型场景怎么跑

### 场景 A：一行命令在 `RoboTwin 2.0` 跑闭环任务

```bash
# 1) 本地冒烟验证（用 all_wait 基线测环境连通性）
CUDA_VISIBLE_DEVICES=0 bash scripts/run/run_task.sh --ENV=robotwin --TASKS=click_bell --AGENT=all_wait --MAX_TURNS=3

# 2) 传入本地模型/Checkpoint 目录（自动选空闲 GPU 拉起临时 SGLang 并开启 lookahead 未来预演，跑完自动关闭服务）
bash scripts/run/run_task.sh \
  --ENV=robotwin --TASKS=click_bell,beat_block_hammer --EPISODES=5 \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B --MODE=lookahead \
  --OUT_DIR=/tmp/robotwin_eval

# 3) 或直接连接已启动的推理服务（--BASE_URL=...）与外部 LaWAM 服务（--AGENT=lawam --WS_URI=...）
bash scripts/run/run_task.sh \
  --ENV=robotwin --TASKS=click_bell --BASE_URL=http://127.0.0.1:30000/v1 --MODEL_NAME=Qwen3.5-9B --MODE=lookahead
```
> 默认自动从统一共享盘运行时 `$WM_RUNTIME/envs/robotwin/bin/sim_python.sh` 与 `$WM_RUNTIME/simulators/robotwin` 加载（由 `bash scripts/env/setup_robotwin_env.sh` 离线安装校验，不依赖外部同级源码目录）；也可通过 `ROBOTWIN_ROOT` 与 `ROBOTWIN_PY_EXECUTABLE` 自定义覆盖。

### 场景 B：跨机器连接真机边缘端（含开箱即用的 Trossen / `LeRobot` 边缘端模板）

可直接启动 [`examples/real_robot/`](../../examples/real_robot/README.md) 中的边缘端参考服务（支持 `--dry-run` 纯 CPU 回环演练、主从跟踪误差堵转 `[STALL_DETECTED]` 中途截断与 `LeRobot` 主臂人工接管 `intervened=True` 回流）：

```bash
# 边缘工控机（FineART Trossen 双臂或 LeRobot 主从硬件）：
python3 examples/real_robot/trossen_edge_server.py --port 10096 --dry-run
# 或：python3 examples/real_robot/lerobot_edge_server.py --port 10097 --dry-run
```

```python
# 主控 / 训练机（零 ROS / 零硬件驱动依赖）：
from wmllm.env import EnvGuard, create_env
env = EnvGuard(create_env("remote", uri="ws://127.0.0.1:10096"))
obs = env.reset(task)
outcome = env.step(action_chunk)  # 若中途堵转，outcome.feedback 自动携带 [STALL_DETECTED] 唤醒慢思考重规划
```
