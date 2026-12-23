# wmLLM

用同一个视觉语言模型观察现场、推演后果、输出动作，再根据执行反馈调整计划。

**[项目总览](docs/index.html)**　·　[仿真环境](docs/simulation.html)　·　[CoT 数据](docs/cot.html)　·　[SFT 训练](docs/sft.html)　·　[RL 训练](docs/rl.html)　·　[评测基准](docs/benchmark.html)　·　[实验记录](docs/experiments.html)

用浏览器打开 `docs/index.html`，七页手册都能离线浏览。以下命令在仓库根目录运行。

## PiPER 仿真操作台

首次使用需要 Git 和 [uv](https://docs.astral.sh/uv/)，Linux 还需要 OSMesa。首次启动会联网准备 Python 3.12、锁定依赖、InSpatio 和两个公开物体，可能需要几分钟。后续更新代码后再次启动即可。

- Windows 双击根目录的 `console.cmd`，或在 PowerShell 运行 `.\console.cmd`。
- Linux 在仓库根目录运行 `./console.sh`。无桌面时使用 `./console.sh --no-browser`，在本机运行 `ssh -N -L 8768:127.0.0.1:8768 user@host`，浏览器访问 [本地操作台](http://127.0.0.1:8768/)。
- 查看状态、重启、停止分别加 `status`、`restart`、`stop`，例如 `.\console.cmd restart` 或 `./console.sh stop`。自定义端口时每次都带上相同的 `--port 8769`。关闭浏览器后服务继续运行。
- 环境位置优先使用 `WM_RUNTIME`，其次为 `WM_AG_DATA/wm_runtime`。未指定时优先复用仓库旁已有的 `wm_runtime/envs/inspatio-py312`，否则沿用安装脚本默认位置。日志位于运行目录的 `cache/console/<端口>.log`。可通过 `UV` 指定 uv 可执行文件。

启动器只管理同一代码目录的本地服务。重复启动会复用相同版本，操作台代码或锁文件更新后会在原端口重启并同步依赖。运行、暂停、标定或登录期间不会强制重启，请结束任务后重试。旧版服务需先保存回放再手动关闭。停止或升级时，最近一局已结束任务的画面和记录会暂存在运行目录，供下次启动恢复。

参考演示无需模型账号。选择云模型运行时会发送任务、画面和动作记录，并消耗相应额度。

## 首次配置训练环境

在 Linux x86_64 上安装 [uv](https://docs.astral.sh/uv/) 后，在仓库根目录指定训练配置。

```bash
export TRAIN_CONFIG=configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml
uv run scripts/env/setup.py
```

同一份 YAML 同时选择训练、评分和推理环境。首次使用新配置时再运行一次，只安装缺少或已更新的环境。已装好的配置直接切换 YAML，无需手动激活。加 `--plan` 查看安装清单，加 `--check` 核对已安装版本。驱动、编译工具和多机部署见[运行环境](environments/README.md)。

<details>
<summary>开发与文档维护</summary>

- [核心模块](wmllm/README.md) · [运行环境](environments/README.md) · [配置](configs/README.md) · [命令](scripts/README.md) · [数据工具](tools/data/README.md)
- [场景实操原文](examples/real2sim/README.md) · [Fast Action 实验总表、SwanLab 日志与 RoboTwin 对照](docs/assets/experiments/fast_action.md)

实操步骤和实验记录各自只改对应的 Markdown 原文。七页导航和公共样式统一维护在 `docs/index.html`。专页样式放在公共样式块外。`docs/sft.html` 仅同步导航，正文与样式在该页维护，样本按[复现命令](docs/sft.html#reproduce)更新。改完运行下列命令，同步并核对各页。需要 Python 3.10+、`markdown-it-py` 和 `beautifulsoup4`，与训练环境无关。

```bash
python3 scripts/reports/update_handbook.py
python3 scripts/reports/update_handbook.py --check
```

`reports/` 保存历史方案和复验证据。下方命令供开发时查阅。

## 常用入口

```bash
# 1. FineART FAST 离线数据批处理（见 tools/data/README.md）
bash scripts/data/build_fineart_fast_batch.sh --group 0

# 2. SFT 训练（torchrun / ms-swift & Megatron-SWIFT，云启动见 environments/swift/CLOUD_STARTUP.md）
bash scripts/train/run_sft.sh --startup-check
bash scripts/train/run_sft.sh

# 3. RL 训练（同一入口支持 ms-swift 轻量单轮 GRPO 与 AReaL-v2 异步 RL；涵盖真机离线、自由 CoT 直接 RL、无头因果内化与 RoboTwin 闭环）
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/fineart_swift_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B --WM_TASK_MANIFEST=/path/to/val.jsonl
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/robotwin_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B

# 4. 四维客观定量评测（真机离线动作 | 状态与反事实推演 | 仿真/真机闭环 | VQA 防遗忘 → 横向对比总表）
bash scripts/eval/run_eval.sh \
  --MODEL_DIR=/path/to/Qwen3.5-9B \
  --MANIFEST=/path/to/val.jsonl --OUT_DIR=/tmp/eval_out
python3 -m wmllm.eval state-predict --bimanual-benchmark --policy oracle --out-dir /tmp/eval_bimanual
python3 -m wmllm.eval compare --run "Base=/tmp/eval_base" --run "Candidate=/tmp/eval_out" --out-dir /tmp/eval_cmp

# 5. 仿真/远程闭环任务执行与标准 WebSocket 策略服务（支持 direct / predict_replan / lookahead，直连 RoboTwin 2.0 或真机）
bash scripts/run/run_task.sh --ENV=robotwin --TASKS=click_bell --MODEL_DIR=/path/to/Qwen3.5-9B --MODE=lookahead
bash scripts/run/serve_agent.sh --BACKEND=vlm --BASE_URL=http://127.0.0.1:30000/v1 --MODEL_NAME=Qwen3.5-9B --MODE=lookahead --PORT=10093
```

### 统一数据源与 FineART FAST Dataset

在 [训练配方](environments/swift/CLOUD_STARTUP.md#混合训练数据) 的 `datasets` 中用 `name` 标识数据集、`type` 指定读取器、`path` 指定路径。省略 `type` 时使用 `name` 查找读取器。Python 侧也可直接复用单源渲染器。

```python
from wmllm.dataset import FineARTFastDataset

dataset = FineARTFastDataset.from_indexes(
    "/批次目录/fast/index.json",
    position_unit="cm",
    allow_null_progress=True,
)
training_row = dataset[0]
inference_row = dataset.inference_input(0)
```

默认 `allow_null_progress=True`（保留 `progress: null` 的起步帧样本；设为 `False` 时丢弃 `null` 样本并要求输出非空子任务文本）；`position_unit="cm"` 在读取时统一换算末端/基座坐标与 `move` 标签（夹爪保持 mm，旋转保持 deg）。`render_fast_user` 同时被 `wmllm/api/protocol.py` 复用，确保 SFT、离线闭环评测与在线 RL 渲染口径一致。

</details>
