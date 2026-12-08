# WM / FineART 的持久化 Swift 环境

本环境支持[Language-Native World Model 方案](../../reports/nanoastra_fineart_semantic_world_model_roadmap.html)的近期路线：
先合成 FAST 数据，用 **Qwen3.5-9B + FineART** 建立快思考 SFT 基线，再逐项做动作表示对照与动作条件未来预测。
模型规模可配置；CPT 保留为后续对照。先做 FAST 数据，快慢共用 manifest 并保留未来证据；
FAST 样例审核后再少量试制慢数据，不同时批量合成两套标签，也不以收齐 nanoAstra 原始数据为前置。
通用 Predictor 的多源混合比例保留为另一条规划，首轮不直接混入本实验。

## 持久化位置与版本

默认挂载根目录为 `/opt/huawei/explorer-env/dataset`：

| 内容 | 位置 / 版本 |
| --- | --- |
| 独立 Python | `ag_data/wm_runtime/python/`，CPython 3.11.14，含标准库 |
| 虚拟环境 | `ag_data/wm_runtime/envs/swift-py311/` |
| uv 可执行文件 | `ag_data/wm_runtime/bin/uv` |
| 模型缓存、训练输出、处理后数据 | `ag_data/wm_runtime/{cache,outputs,data/processed}/` |
| 原始数据 | `wm_share/data/lerobot/FineART`、`nvidia/Cosmos3-DROID`、`nvidia/BridgeData2_LeRobot_v3` |
| PyTorch / torchvision | `2.8.0+cu126` / `0.23.0+cu126` |
| Transformers / PEFT / TRL | `5.12.1` / `0.18.1` / `0.29.1` |
| DeepSpeed | `0.19.3`，不预编译 CUDA 扩展 |
| Swift | 同级 `code/ms-swift` 本地源码，editable 注册 |

本次核对的 Swift 为 `4.7.0.dev0`，commit `7bbbe488b19f303c92ae62f60777e1d02eb893bd`。
后续修改/升级源码如增加依赖，需要同步维护本环境的 requirements 与 lock。

本轮已实际完成验证，摘要见 [verification.json](verification.json)：

- 最终安装脚本重跑成功，180 个已安装包全部通过 `uv pip check`。
- 8 张 H800 均通过 BF16 反向传播与 NCCL all-reduce。
- 环境验证使用现有 Qwen3.5-0.8B、合成图文样例，在两卡上完成 2 步
  LoRA + ZeRO-2 + 梯度检查点训练；恒定学习率 `1e-4`，训练进程退出码 0。
- FineART episode 0/1/2 的 Parquet 行数一致，四路相机起始帧均可解码。
- 原始日志位于 `wm_runtime/logs/`：`setup-verified.log`、`environment-gpu-check.log`、
  `nccl-8gpu-check.log`、`final-launcher-smoke.log`、`fineart-local-probe.json`。

以上是环境与接口烟测，不是 FineART 的训练效果或全量下载校验。
尚未运行 Qwen3.5-9B 正式实验，也没有生成 R0–R3 训练集。

`requirements.in` 表达直接依赖，`requirements.lock` 固定完整解析结果，针对 Linux x86_64 / Python 3.11。
安装支持 PyArrow、PyAV、Decord、HDF5、OpenCV、Qwen 图像工具和 imageio-ffmpeg。
当前不依赖 LeRobot policy SDK：直接读取 v3 的 Parquet + MP4，避免把机器人控制依赖引入 SFT 环境。
Decord 0.6.0 的官方 wheel 文件名为 `py3-none`，但内部 WHEEL 错写为 `cp36-cp36m`，
见[上游问题](https://github.com/dmlc/decord/issues/366)。安装脚本先实际编解码两帧 H.264，
通过后仅归一化此标签并更新 RECORD 哈希；不修改 Decord 代码，也不忽略 `uv pip check` 的其他错误。
需要官方 LeRobot recipe、仿真或 AReaL RL 时，另建/使用独立环境，跨环境通过 manifest、JSONL、checkpoint 和执行接口交接。
当前环境没有安装或验证 LIBERO / RoboCasa、RoboTwin / SAPIEN、Isaac Sim 或 AReaL。
H800 的 CPU/OSMesa 小规模评测及 RTX 仿真 worker 是后续验证安排，不属于已完成的环境检查。

当前共享盘实测不支持硬链接，uv 原子锁也受影响，因此 uv 下载/构建缓存放 `/tmp/wm-uv-cache-$UID`，
并用 `--link-mode copy` 安装。Python 先下载到 `/tmp` 再完整复制到持久化目录。
这部分临时缓存随容器销毁可以丢弃，已安装的环境不依赖它。
Python 字节码、Triton / torch 扩展缓存也默认使用容器本地目录，减少共享盘小文件写入，
并避免跨硬件复用编译产物。

## 首次安装 / 显式重建

在 `code/wmLLM` 中执行：

```bash
bash scripts/env/setup_swift_env.sh
# 只有需要重新解析版本时才使用；会改写 lock
bash scripts/env/setup_swift_env.sh --relock
```

训练直接使用 `wm_runtime` 下已安装的环境。需要从空目录离线重建时，运行对应的安装命令：

```bash
bash scripts/env/setup_swift_env.sh --offline         # 基础 BF16 环境
bash scripts/env/setup_swift_env.sh --offline --qwen4 # Qwen4 的 BF16 专用依赖
bash scripts/env/setup_swift_env.sh --offline --fp8   # 独立 Megatron-SWIFT 环境
```

脚本使用共享盘的 `wm_runtime/bin/uv`、`wm_runtime/python` 和 `wm_runtime/offline`。
它会把依赖缓存解到节点本地临时目录，再用 uv 的断网模式安装。两套环境的 SwanLab 依赖由
`wm_runtime/offline/wheels` 提供。FP8 的 `wheels` 目录
包含预编译的 Transformer Engine、mcore-bridge 和 FlashAttention。可用 `WM_OFFLINE_DIR` 指向共享的
`wm_runtime/offline`，并用 `WM_RUNTIME` 把重建结果写入另一目录。
重复运行 setup 会按 lock 同步环境并重新登记 editable 源码，因此只在构建/修复环境时运行。
不要在多个训练任务使用同一环境期间运行 setup 或更新依赖。

## 新容器挂载后

云任务统一入口的环境变量和多机配置见 [CLOUD_STARTUP.md](CLOUD_STARTUP.md)。

需要 Linux x86_64、兼容的 glibc 和 NVIDIA 驱动，以及可见的 GPU。
云挂载路径变化导致 venv 的 Python 链接失效时，`run_sft.sh` 会使用共享盘上的
Python 和已安装包，在节点临时目录恢复可运行的环境。此步骤无需联网。

```bash
cd /opt/huawei/explorer-env/dataset/ag_data/code/wmLLM
source scripts/env/wm_env.sh
python scripts/env/check_swift_env.py --gpu
cd "$SWIFT_DIR"
swift sft --help
```

激活本身是本地操作，不需要联网；可以直接使用 `python` / `swift`。
`run_sft.sh` 会自行选择此环境。
想经 uv 执行任意脚本时，用 `uv run --no-project --python "$WM_VENV/bin/python" python script.py`，
不要在这个 pip-style 环境上误用 `uv sync` 创建另一套项目环境。

`ms-swift` 不从 PyPI 安装发行版。`uv pip install --no-deps --no-build-isolation -e "$SWIFT_DIR"`
仅将本地工作树登记到环境，生成 `swift` 命令和包元数据；修改源码即时生效。
单纯 `cd ms-swift` 不能安装其依赖或登记元数据，所以保留 editable 注册。
启动器显式运行 `python -m swift.cli.main`，并将本地仓库置于 `PYTHONPATH` 首位；
检查脚本验证实际导入路径。

## 训练入口

训练入口从训练 YAML 的 `datasets` 段读取各数据集类名（`name`）与路径（`path`），交给通用 Swift 桥接层加载。
对于 `fineart_fast`，读取时按 `FineARTFastDataset` 动态渲染消息；若已有对话 JSONL/Parquet 文件或目录，可在 `datasets` 中配置 `name: chat_files` 并填入对应路径。

```bash
cd /opt/huawei/explorer-env/dataset/ag_data/code/wmLLM
export MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen3-VL-2B-Instruct

bash scripts/train/run_sft.sh --dry-run
# 单卡小样本验证
CUDA_VISIBLE_DEVICES=0 bash scripts/train/run_sft.sh \
  --DATASET_SAMPLES.train=8 --DATASET_SAMPLES.val=2 \
  --MAX_STEPS=1 --GRADIENT_ACCUMULATION_STEPS=1 --EVAL_INTERVAL=1 --SAVE_INTERVAL=1
```

默认 BF16 LoRA、冻结视觉主干和 projector、SDPA、非思考模式、长度 4096、每卡 batch=1、梯度累积 8。
有效 batch = 每卡 batch × 梯度累积 × world size；不同卡数做公平对照时需重新对齐。
训练参数可用 Swift 的命令行选项覆盖。完整云侧入口和参数示例见 [CLOUD_STARTUP.md](CLOUD_STARTUP.md)。
当前入口是 FAST SFT 基线；CPT 目标与 loss mask、FAST/SLOW 混合样本的模板仍须另行设计验证。
当前不安装 bitsandbytes / FlashAttention / flash-linear-attention / causal-conv1d / vLLM / Megatron。
Qwen3.5 的线性注意力先使用 Transformers 的 PyTorch fallback；正式扩规模前需测吞吐与显存，
再单独验证加速内核。SDPA 只控制普通注意力，不等于已加速所有 Gated DeltaNet 层。
首版支持 LoRA；若改做 QLoRA，需额外安装并验证 bitsandbytes。

当前节点是 8×H800、驱动 535.161.08，`nvidia-smi` 显示 CUDA 12.3；
这表示驱动接口版本，不等于必须安装 cu123 wheel。选用官方 cu126 wheel，
运行时兼容性需以实际 GPU 验证为准；未来新增 JIT/PTX 扩展可能要求更新驱动或匹配的 CUDA toolkit。

## 已下载数据的处理计划

1. **先审计完成的 episode**：读取 `meta/info.json`、`tasks.parquet`、`meta/episodes`，
   根据 episode 中的 data/video chunk、file、from/to timestamp 找到素材。
   下载仍在进行，只有文件完整且可读、视频覆盖到 episode 末尾的 episode 才进入候选池。
   本次 probe 是有界抽样，不把元数据中的 40,543 条声明当作本地已下载完成量。
2. **固定实验 manifest**：从完整候选池按任务/长尾类型选择 200–500 episodes，
   固定 seed；先按 episode 划 train/val/test，再抽窗口，另设 held-out tasks。
   同一 episode 的四路相机、不同窗口都在同一 split；保存源版本、文件大小/校验和、
   episode ID、时间范围、相机和转换配置。DROID 与 Bridge 后续再做跨域扩展。
3. **统一时间轴**：首轮使用 cam_high + 一路腕部视角；视频解码时间使用
   `videos/<camera>/from_timestamp + episode 内 timestamp`，不可把 frame_index 当文件内全局帧号。
   原始 timestamp 与 30 FPS 名义时间存在偏差，需核对实际同步误差。
   `language_persistent` 保存整条时间轴，当前标签仅取 `timestamp <= t` 的 active subtask，
   绝不把整条未来子任务列表塞进 policy 输入；首个标注前的帧允许无 progress。
4. **R0 / R1**：R0 固定时间窗，将 14D joint action chunk 串行化；
   R1 使用子任务切换、夹爪变化、停顿/转向定义事件段，输出 joint-relative 段动作和 progress。
   先核对 state/action 的时间滞后、数值单位、关节名与控制器含义，不能只凭字段名断言它是可执行目标。
   本地初检 episode 0/1/2 中（排除最后一帧），`action[t]` 与 `state[t+1]` 的绝对差均值均为 0；
   这提示必须核实发布方的 action 构造方式，不能直接将这些数值解释为原始控制器命令。
   此结论只覆盖上述三条 episode，不能外推整个数据集。
   保存原始浮点值与归一化统计，避免在评测中丢失数值精度。
5. **R2 / R3 门槛**：R2 必须拿到正确 URDF、FK/IK、夹爪标定和坐标系，
   与 R1 使用同一批决策点做对照；缺失时停留在 joint-relative 表示。
   R3 的结构化 prompt、VQA 混合和数值 token loss 逐项接入和消融。
6. **保留慢数据证据，FAST 审核后少量试制**：共用 manifest，保留真实后续观测的索引，
   之后另行构造可核验的 D2 标签，不同时启动完整慢思考标签生产。FineART 的已发生轨迹不提供未执行动作的反事实真值，
   D3 需在支持同状态恢复与结果核验的目标仿真中执行分支，D4 需有执行后观测及纠错证据。
   不用教师模型猜测填补这些真值，具体阶段见[数据合成顺序](../../reports/nanoastra_fineart_semantic_world_model_roadmap.html#data-plan)。

转换后的训练文件使用 Swift `messages` + `images` 格式，image 路径建议写为挂载盘绝对路径：

```json
{"messages":[{"role":"user","content":"<image> Task: ... Current joint state: ..."},{"role":"assistant","content":"{\"action_chunk\": [[...]]}"}],"images":["/mounted/path/to/frame.jpg"]}
```

这是结构示意，省略号不能直接当训练数据。原始数值、episode、时间和 split 记录在 sidecar manifest，
action/progress 输出采用统一 schema；future frame 仅用于构造标签，不进入当前 policy 的输入。

本地只读抽检：

```bash
source scripts/env/wm_env.sh
python tools/data/inspect_lerobot_local.py \
  --root "$WM_AG_DATA/../wm_share/data/lerobot/FineART" --sample-episodes 3 --decode \
  --output "$WM_RUNTIME/logs/fineart-local-probe.json"
# 可选：新节点短测所有 GPU 的 NCCL all-reduce
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  scripts/env/check_swift_env.py --distributed
```

参考：[uv 持久化目录](https://docs.astral.sh/uv/reference/storage/)、
[PyTorch 官方版本配套](https://pytorch.org/get-started/previous-versions/)、
[NVIDIA CUDA 次版本兼容](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)、
[Qwen3.5-9B 模型说明](https://huggingface.co/Qwen/Qwen3.5-9B)。
