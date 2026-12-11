# `environments/` · 按技术栈隔离的持久化运行时与版本锁

按底层技术栈维护独立虚拟环境。**所有具备 Python 包结构的开源第三方后端（`areal`、`ms-swift`、`sglang`、`pin`、`mujoco` 等）一律锁定精确版本号或 Commit SHA，以非 editable 实体包安装进对应 venv 的 `site-packages` 中直接调用**，运行时不依赖本地同级源码目录：

| 目录 | 对应阶段 / 用途 | 持久化 venv / 隔离方式 |
| --- | --- | --- |
| [swift/](swift/) | **SFT / CPT & 轻量单轮 GRPO**（锁定 `ms-swift` & `Megatron-SWIFT`） | `wm_runtime/envs/swift-py311`、`swift-fp8-py312` |
| [areal/](areal/) | **异步多轮闭环 RL**（锁定 `areal==2.1.2` + `sglang==0.5.10.post1`） | `wm_runtime/envs/areal-py312` |
| [vqa_eval/](vqa_eval/) | SFT 与独立 VQA 评测的 CPU 评分端、可选 vLLM 推理后端 | `wm_runtime/envs/vqa-eval-py312`、`wm_runtime/envs/vllm-py312` |
| [geometry/](geometry/) | 离线数据 FK / URDF 几何转换与校验（锁定 `pin==4.1.0`） | `wm_runtime/envs/geometry-py311` |
| [sim/](sim/) | 无头物理引擎（`mujoco==3.3.7`）与外部资产型仿真器（`RoboTwin 2.0`） | 独立子进程 `stdio` JSON-RPC / WebSocket 隔离，禁止装入训练 venv |
