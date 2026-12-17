# 用训练配置安装环境

从 GitHub 克隆后，在仓库根目录运行。新机器需要 Linux x86_64、[uv](https://docs.astral.sh/uv/)、Git、Bash、curl、tar、patch 和 dpkg-deb。Swift 的 Hopper 环境还需要 CUDA 12 开发工具链（含 nvcc）与 C++ 编译器。GPU 运行依赖宿主机的 NVIDIA 驱动。

```bash
export TRAIN_CONFIG=configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml
uv run scripts/env/setup.py --plan
uv run scripts/env/setup.py
uv run scripts/env/setup.py --check
```

安装只需要中间一条命令。脚本按配置下载 Python 和依赖，校验锁定版本，试导入关键模块。可以一次传多个 YAML，重复项只处理一次。安装和自检不加载模型、不访问训练数据、不登录 SwanLab。

- 默认安装到仓库的 `.wm_runtime/`，已加入 Git 忽略列表。可在安装和启动时统一设置 `WM_RUNTIME`。共用文件系统只需安装一次，各节点使用同一挂载路径。旧离线环境继续走原来的启动流程。
- 用 `bash scripts/train/run_sft.sh` 启动已准备好资源的 SFT。切换推理后端时，先 `export EVAL_BACKEND=vllm` 再运行安装命令，启动器沿用同一设置。RL 用 `RL_CONFIG` 和 `bash scripts/train/run_rl.sh`。
- 多机与单机共用安装命令。LiteLLM 路由和 lmms-eval 共用 CPU 环境，OpenAI 客户端锁定为两者兼容的 2.33.0。Qwen4 多机评测无需额外安装 AReaL。关闭生成评测只安装训练环境。
- 已安装的环境按锁文件复用，不需要手动 `source`。不要在作业运行中更新共用环境。只检查已有环境可用 `--check`。网络隔离集群应提前准备并验证环境。

常用配置也可以一次备齐。下面的命令覆盖 V8 的 9B 和 35B 训练、默认 SGLang 及两个可选 vLLM 后端。后续只需换 YAML 或设置 `EVAL_BACKEND`，原启动脚本会选择对应的解释器。

```bash
uv run scripts/env/setup.py configs/training/sft/fast_action/v8_*.yaml vllm vllm-qwen4
```

安装器通过 YAML 的 `model` 路径识别 Qwen4。如果用无模型名的自定义目录，可直接指定 `uv run scripts/env/setup.py fp8 vqa sglang-qwen4`。实际启动时按模型的 `config.json` 选择推理环境。

## 版本与用途

V8 的 9B 与 35B 共用 Swift 训练环境，训练算子按 PyTorch 2.8.0 构建。当前 SGLang 依赖分别锁定 2.9.1（9B）和 2.15.0（35B），35B 的 vLLM 依赖 2.14.0。同一个 Python 环境无法同时满足这些版本。启动脚本按阶段选择解释器，单个任务只安装选定的推理后端。

| 目录 | 对应阶段 / 用途 | 持久化 venv / 隔离方式 |
| --- | --- | --- |
| [swift/](swift/) | **SFT / CPT & 轻量单轮 GRPO**（锁定 `ms-swift` & `Megatron-SWIFT`） | `wm_runtime/envs/swift-py311`、`swift-fp8-py312` |
| [areal/](areal/) | **异步多轮闭环 RL**（锁定 `areal==2.1.2` + `sglang==0.5.10.post1`） | `wm_runtime/envs/areal-py312` |
| [vqa_eval/](vqa_eval/) | SFT 与独立 VQA 评测的 CPU 评分端、可选 vLLM 推理后端 | `wm_runtime/envs/vqa-eval-py312`、`wm_runtime/envs/vllm-py312` |
| [vqa_eval/](vqa_eval/) | Qwen4 MoE 推理，按模型与评测后端自动选择 | `envs/{sglang,vllm}-qwen4-py312`，云侧也支持预打包的 `overlays/*.tar` |
| [geometry/](geometry/) | 离线数据 FK / URDF 几何转换与校验（锁定 `pin==4.1.0`） | `wm_runtime/envs/geometry-py311` |
| [sim/](sim/) | 无头物理引擎（`mujoco==3.3.7`）与外部资产型仿真器（`RoboTwin 2.0`） | 独立子进程 `stdio` JSON-RPC / WebSocket 隔离，禁止装入训练 venv |

Swift 的 `fp8` 是含 Transformer Engine 的环境名，实际训练精度由 YAML 控制。安装器从固定提交构建 ms-swift 和 mcore-bridge，应用流式数据补丁。在线安装在 [extensions.lock](swift/extensions.lock) 和 [sources.lock](vqa_eval/sources.lock) 中指定与离线 wheel 对应的公开来源。

AReaL 上游显式覆盖了部分包的版本约束，包括 torchao、cuDNN 和 Transformers。这里按其部署锁核对包版本并试导入，单独运行 `uv pip check` 会报告上游覆盖导致的冲突。其他环境同时执行 `uv pip check`。

## Qwen4 MoE 离线评测

V8 的 FSDP2 和 Megatron 共用推理环境。默认 SGLang，传 `EVAL_BACKEND=vllm` 可切换。每节点首次启动时从共享盘解包到 `WM_LOCAL_ENV_ROOT`（默认在临时目录下），预留 25 GiB。缓存按后端和版本复用。设置 `WM_EVAL_SERVER_PYTHON` 可显式指定独立环境。

| 离线包 | 上游提交 | PyTorch | Transformers |
| --- | --- | --- | --- |
| `sglang-qwen4-py312` | [e1eea10b](https://github.com/sgl-project/sglang/commit/e1eea10b07ce58c9be4e2c8ec719e744d481de9b) | 2.15.0 | 5.19.0 |
| `vllm-qwen4-py312` | [28197184](https://github.com/vllm-project/vllm/commit/28197184769bbabedfc1502ec9f0c7b792de83c3) | 2.14.0 | 5.27.0 |

迁移时一起复制对应的 `.tar` 和 `.stamp`，在 `overlays/` 中执行 `sha256sum -c 文件名.stamp` 即可核对完整性。
