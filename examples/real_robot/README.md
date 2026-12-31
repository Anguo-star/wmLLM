# `examples/real_robot/` · 真机边缘端快慢思考极简接入模板

[Nero 双臂倒米 · 按指令生成、复摆、设备端试验与结果复核](nero.md) 使用本地 CAN 接入，操作台只做离线预演和复核。尚未完成真机验证。

一句话定位：**`wmLLM` 的真机边缘工控机桥接模板**——边缘端只需约 100 行纯 Python 挂起 `WebsocketEnvServer`（**零 PyTorch / 零大模型依赖**），主控推理机即可通过 `EnvGuard(create_env("remote", uri=...))` 驱动真机连续执行长 `ee_delta` 动作链，并在遇到**主从跟踪卡阻（Stall）**或**人工手柄接管（HIL）**时自动截断剩余步、唤醒慢思考 `<think>` 重规划并沉淀数据飞轮。

---

## 1. 一张图看懂“主控快慢思考 VLM ↔ 真机边缘工控机”协同闭环

```text
  [GPU 推理 / 训练主机 (零 ROS / 零硬件驱动)]                 [真机边缘工控机 (零 PyTorch / 零第三方 WS 依赖)]
  EmbodiedAgent (同一个 VLM: FAST 直出 | SLOW <think>)
         │
         ▼  EnvGuard (限位保护 + 异常转自然语言 feedback)
  create_env("remote", uri="ws://<edge_ip>:10096")  ══════►  WebsocketEnvServer (trossen_edge_server.py / lerobot_edge_server.py)
         ▲                                                          │
         │  Observation (四视角 JPEG + 双臂位置/四元数/夹爪)          ├─► 顺风期：连续流式执行 1..24 步长动作链（零中途思考停顿）
         │  + [STALL_DETECTED] 或 [HUMAN_INTERVENED] 反馈           ├─► 卡阻期：|目标 - 实测| >= 18mm 当场截断剩余步，回传 Stall 唤醒慢思考重规划
         └══════════════════════════════════════════════════════════┴─► 接管期：透传手柄接管 intervened=True，直通 curate_rollout_trajectories 回流 SFT
```

---

## 2. 模板清单

| 文件 | 一句话职责 |
| --- | --- |
| [`trossen_edge_server.py`](trossen_edge_server.py) | **FineART Trossen 双臂边缘服务**：替换 `TrossenHardwareDriver` 的 3 个读写钩子即可接入真实 Interbotix/ROS2 驱动，内置主从跟踪误差 Stall 自动截断与反馈回传。 |
| [`lerobot_edge_server.py`](lerobot_edge_server.py) | **HuggingFace `LeRobot` 边缘服务**：适配 `Robot / HILSerlRobotEnv`，原生透传主臂人工接管标记 `intervened=True` 与实际示教动作供 HIL-RL / SFT 数据飞轮回收。 |

---

## 3. 怎么跑通测试与上真机

```bash
# 1) 在边缘工控机（或本机终端 1）启动 Trossen 边缘环境服务（默认内置硬件仿真干跑，也可加 --inject-stall-at-step 2 测试卡阻唤醒重规划）
python3 examples/real_robot/trossen_edge_server.py --host 127.0.0.1 --port 10096

# 2) 在 GPU 主控机（终端 2）直接用统一任务入口连接远程真机执行任务并落盘轨迹
bash scripts/run/run_task.sh \
  --ENV=remote --REMOTE_URI=ws://127.0.0.1:10096 \
  --TASKS=real_bimanual_handover --MAX_TURNS=4 \
  --BASE_URL=http://127.0.0.1:30000/v1 --MODEL_NAME=Qwen3.5-9B --MODE=predict_replan \
  --OUT_DIR=/tmp/real_trossen_rollouts
```
