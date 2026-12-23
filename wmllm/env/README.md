# `wmllm/env/` · 仿真与真机环境适配层

环境实现 [EnvBackend](../api/types.py)，训练和评测共用 `reset / step / privileged_state / close`。策略只读允许的观测，裁判单独读内部状态。仿真器和真机驱动在各自的运行环境中加载。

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

## 2. 环境与接口

| 文件 / 目录 | 一句话职责 |
| --- | --- |
| [`registry.py`](registry.py) | 用 `list_envs()` 查看注册名，`create_env(name)` 创建环境。注册成功后仍需准备对应依赖与资产。 |
| `guard.py` | **安全护栏 (`EnvGuard`)**：任何环境外面套一层即可获得边界限位保护、控制器报错转自然语言反馈与人工接管标记透传。 |
| `offline_fineart.py` | **真机离线几何引擎**：零仿真回放 FineART 48 任务真机数据，精确计算三维位移、`SO(3)` 旋转与夹爪轨迹误差。 |
| `mock.py` | **纯 CPU 双臂状态机**：1 秒跑完完整“靠近→抓取→抬升→放入”闭环，用于快速单测与流水线干跑。 |
| `rpc/client.py` & `rpc/server.py` | **同机进程隔离桥**：父子进程通过换行 JSON-RPC 通信，自动把仿真器 C++/Python `stdout` 杂日志重定向到 `stderr` 并带超时强杀。 |
| `rpc/ws.py` & `rpc/msgpack_numpy.py` | **内置高速 WebSocket 线**：不装第三方 `websockets` 库也能毫秒级传输多相机图像与动作张量。 |
| `remote.py` | **跨机远程环境桥**：让工控机或远端渲染容器用 `WebsocketEnvServer` 挂起环境，主控端用 `create_env("remote", uri=...)` 直连。 |
| [`bimanual_code/`](bimanual_code/README.md) | `bimanual_code` 提供程序化双臂任务。`fineart_replay` 和 `kinematic_replay` 的选择见 [Real2Sim 使用说明](../../examples/real2sim/README.md)。 |
| `robotwin/` | **`RoboTwin 2.0` 仿真适配**：`env.py`（主控端启动器）+ `worker.py`（在隔离 RoboTwin 环境里直接调用原生 `take_action('ee'\|'qpos')`）。 |
| `libero/` | **扩展槽位**：预留单臂公开榜单隔离环境适配。 |

<details>
<summary><b>InSpatio · PiPER 双臂商品入篮</b></summary>

[图解与调用示例](../../docs/simulation.html#inspatio) · [RL 任务](../../docs/rl.html#inspatio-plan) · [复验脚本](../../examples/real2sim/check_inspatio.py)

- 在仓库根目录运行 `bash scripts/env/setup_inspatio_env.sh`。需 Git、uv、Python 3.12、OSMesa。源码、环境、任务包分别在 `$WM_RUNTIME/{simulators,envs,assets}`，第三方依赖仅在子进程加载。
- `wmllm.env.inspatio.public_tasks()` 从[场景配置](../../configs/real2sim/scenes/inspatio/piper_retail.yaml)和公开布局表生成四个 TaskSpec。可用 `python3 -m wmllm.real2sim tasks --out /tmp/wmllm-piper/tasks.jsonl` 离线导出复用。可选 `views=("front", "left_wrist", "right_wrist")`，传空元组关闭渲染。任务目录包含可执行代码，只加载安装器准备的目录。
- 批量出题使用 `python3 -m wmllm.real2sim prepare --out-dir /tmp/wmllm-piper/batch-01 --workers 4`。请使用新目录。先按相对位置隔离训练与验证，再用官方控制器验收。任一组缺少某件商品或一侧时不会发布清单。见[逐题验收和回放](../../docs/simulation.html#piper-batch)。
- [抓取阶段的标注与复验](../../docs/simulation.html#piper-agent)用同一批任务和参考轨迹。模型决定闭爪和提起方式。训练集导出自然语言与带模拟记录的两种标注，验证集只保存证据。
- 将 `train.jsonl` 和 `validation.jsonl` 分开交给调用方。跨机时把批次目录中的 `<sha256>.json` 放在同版本环境的 `$WM_RUNTIME/assets/inspatio/batches/`。保留原场景 YAML。若希望同时保留不同配置，请新建 YAML 并同步修改 `scene_ref` 中的文件名。资产和物理引擎在工作进程内复用。
- `create_env("inspatio_mujoco")` 返回常驻子进程。用 `reset(task)` 复位，`step(action)` 推进。模型的 `ActionBatch` 使用末端增量，先解逆运动学并限速。纯等待推进一个控制步。
- [全程入篮](../../docs/rl.html#piper-episode)可用 `from wmllm.env.inspatio.skills import skill`，复位后调用 `env.step(skill("left"))`。每次只执行一个技能，依据新观测继续选择。左右手接近、夹紧、搬运、松爪和归位由上游 RGB-D 控制器分段执行。选错手或跳步会终止，单个回合不能混用技能与关节或末端指令。见[单卡训练与复测脚本](../../examples/real2sim/run_inspatio_episode.py)。
- 原生 `ActionChunk.from_vectors` 每行依次为左右臂各自的关节弧度和夹爪开度（毫米）。也可用 `from_arm_targets(..., space=ActionSpace.JOINT_POS)` 按臂指定 `qpos` 和 `carriage_mm`。关节动作一行一个控制步，分块时只返回块末观测。
- 最后一块使用 `metadata={"done": True}`，文本动作使用 `progress="done"`。手动结束可调用 `finalize()`。上游判分继续模拟一秒，批量任务成功时再复核一秒的落稳情况。返回的图像仍是执行结束时的画面。重复读取 `privileged_state()` 只返回缓存。最后调用 `close()`。
- `upstream_success` 保留原判分。`task_success` 另要求抬升、松爪与双臂归位。物理精度与落点差异见[独立复核](../../docs/simulation.html#piper-accuracy)。
</details>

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
