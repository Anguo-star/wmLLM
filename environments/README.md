# `environments/` · 按技术栈隔离的持久化运行时

按底层技术栈（而非重复按阶段复制）维护独立环境，各阶段对应关系一目了然：

| 目录 | 对应阶段 / 用途 | 持久化 venv / 隔离方式 |
| --- | --- | --- |
| [swift/](swift/) | **SFT / CPT**（`ms-swift` & `Megatron-SWIFT`） | `wm_runtime/envs/swift-py311`、`swift-fp8-py312` |
| [areal/](areal/) | **RL**（外接最新版 `AReaL-v2` + SGLang） | `wm_runtime/envs/areal-py312` |
| [geometry/](geometry/) | 离线数据 FK / URDF 几何转换与校验 | `wm_runtime/envs/geometry-py311` |
| [sim/](sim/) | 物理仿真器（RoboTwin / LIBERO / RoboDojo） | 独立 `SIM_PYTHON` 子进程 JSON-RPC 隔离，禁止装入训练 venv |
