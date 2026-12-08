# `wmllm/agent/` · 轻量具身智能体与可插拔策略/世界模型适配

一句话定位：**`wmLLM` 的具身决策主脑层**——管理多轮上下文与世界状态记忆，支持“快直出、慢纠偏、显式未来预演”三种决策模式，对下可任意切换大模型或外部 VLA/WAM，对外可一键暴露为标准策略服务供仿真器与真机调用（零 PyTorch / ROS / 仿真器重依赖）。

---

## 1. 一张图看懂数据流与三种思考模式

```text
                     ┌── 1. direct (快直出) ─────────► 看图 + 本体状态 ──────────────────────► 直接输出动作
                     │
  环境观测 (图+本体) ─┼── 2. predict_replan (慢纠偏) ─► 先估当前世界状态 & 报错原因 ───────────► 再生成修正动作
  + 上步反馈/报错     │
                     └── 3. lookahead (显式未来预演) ─► 先提候选动作 ─► 调未来模拟器预演结果 ─► 安全则下发 / 有风险当场重采
                                                                         ├─ VLM 语言预测 (VlmFutureSimulator)
                                                                         ├─ 外部视觉 WM 生成未来图 (WsWorldModelSimulator)
                                                                         └─ 影子物理仿真试演 (ShadowSimFutureSimulator)
                                     │
                                     ▼
                         统一输出 ActionChunk (兼容语言位移指令 & 连续轨迹矩阵)
                           /                                \
              (作为客户端调用外部后端)                (作为服务端对外提供 serve.py)
                        ▼                                        ▼
         ┌─────────────────────────────┐          ┌─────────────────────────────────────┐
         │ • SGLang / vLLM / 云端 API  │          │ 标准 WebSocket 策略服务 (端口 10093) │
         │ • LaWAM / starVLA / OpenPI  │          │ • 兼容 OpenPI / LaWAM 客户端协议     │
         └─────────────────────────────┘          │ • 兼容 RoboTwin 2.0 (XPolicyLab)    │
                                                  └─────────────────────────────────────┘
```

---

## 2. 模块清单（每个文件只干一件事）

| 文件 | 一句话职责 |
| --- | --- |
| `agent.py` | **具身主脑 (`EmbodiedAgent`)**：管理多轮窗口、`WorldState` 记忆、三种模式切换，以及模型偶发 JSON 格式错误时的单次自修复。 |
| `world_model.py` | **显式未来预演器 (`FutureSimulator`)**：把“候选动作”送进 VLM、外部视觉世界模型（如 `ContextWorld` 生成未来帧）或影子仿真器试跑并评判好坏。 |
| `backends/openai_api.py` | **大模型连接器**：连接 `SGLang / vLLM / 云端 API`，负责多视角图编码、流式首字延迟（TTFT）统计与重试。 |
| `backends/ws_policy.py` | **外部 VLA/WAM 连接器**：通过 `WebSocket + msgpack_numpy` 直连外部部署好的 `LaWAM / OpenPI` 策略服务。 |
| `registry.py` | **一键工厂 (`create_agent`)**：改一个名字即可在 `"sglang"`、`"vllm"`、`"lawam"`、`"openpi"` 之间切换。 |
| `serve.py` | **对外策略服务台**：把任意 `wmLLM` Agent 挂成标准 WebSocket 服务，自动把相对位移指令积分成三维末端目标位姿返回给仿真器或真机。 |

---

## 3. 典型场景怎么跑

### 场景 A：Python 中切换大脑后端与未来预演模式

```python
from wmllm.agent import create_agent

# 1) 快直出模式（响应最快）
agent = create_agent("sglang", base_url="http://127.0.0.1:30000/v1", model_name="Qwen3.5-9B", mode="direct")

# 2) 显式未来预演模式（接外部视觉世界模型服务生成未来画面，预判会撞/抓空则自动重采动作）
agent = create_agent(
    "sglang",
    base_url="http://127.0.0.1:30000/v1",
    model_name="Qwen3.5-9B",
    mode="lookahead",
    wm_uri="ws://127.0.0.1:10095",   # 不传 wm_uri 时默认用 VLM 自身做语言未来推演；也可注入 ShadowSimFutureSimulator
    wm_use_vlm_critic=True,
)

# 3) 直接切换为外部 LaWAM / OpenPI 服务做同台对照（下方执行代码零改动）
agent = create_agent("lawam", uri="ws://127.0.0.1:10093")

agent.reset(task)
chunk = agent.act(task, obs, feedback=last_feedback)
```

### 场景 B：一键挂起标准策略服务（供 `RoboTwin 2.0` / 真机零改动直连）

```bash
python3 -m wmllm.agent.serve \
  --backend vlm \
  --base-url http://127.0.0.1:30000/v1 \
  --model-name Qwen3.5-9B \
  --mode lookahead \
  --port 10093
```

---

## 4. 输出结构说明

- `agent.act(...)` 统一返回 `ActionChunk`：
  - 自有 VLM 返回 `space="ee_delta"`（保留无损文本协议 `ActionBatch`；在 `lookahead` 模式下，`chunk.metadata["future_prediction"]` 会附带未来预演结果、生成的未来帧元信息与审阅意见）；
  - 外部连续 VLA/WAM 返回 `space="joint_pos"` 或 `"ee_pose"`（内含 `(H, D)` 动作矩阵 `vectors` 或分臂字典 `arm_targets`）。
