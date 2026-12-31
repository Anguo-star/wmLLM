# wmLLM

用真机和仿真数据训练同一个视觉语言模型，让机器人看懂现场、预测动作后果，再根据执行反馈调整下一步。

[采集轨迹](#打开操作台) → [构造 CoT 数据](#构造-cot-数据) → [监督微调、强化学习与评测](#训练与评测)

**[项目总览](docs/index.html)**　·　[仿真环境](docs/simulation.html)　·　[CoT 数据](docs/cot.html)　·　[SFT 训练](docs/sft.html)　·　[RL 训练](docs/rl.html)　·　[评测基准](docs/benchmark.html)　·　[实验记录](docs/experiments.html)

用浏览器打开 `docs/index.html`，七页手册都能离线浏览。以下命令在仓库根目录运行。

## 打开操作台

| 使用环境 | 启动方式 |
| --- | --- |
| 云端 Jupyter | 打开 [操作台.ipynb](操作台.ipynb)，选中代码按 **Shift + Enter** |
| Windows | 双击 [console.cmd](console.cmd)，或在 PowerShell 运行 `.\console.cmd` |
| Linux | 运行 `./console.sh` |

初次体验可选配套任务，点「运行已有策略代码」跑一局，无需模型账号。选用云模型会发送任务、画面和动作记录，并消耗相应额度。

<details>
<summary>本地安装、远程访问与服务管理</summary>

[console.py](console.py) 是两个本地启动脚本的共同入口。启动需要 Git 和 [uv](https://docs.astral.sh/uv/)，Linux 还需要 OSMesa。首次启动会联网准备 Python 3.12、锁定依赖、InSpatio 和两个公开物体，可能需要几分钟。

- **远程访问**　在服务器运行 `./console.sh --no-browser`，本机运行 `ssh -N -L 8768:127.0.0.1:8768 user@host`，再打开[本地操作台](http://127.0.0.1:8768/)。
- **管理服务**　关闭浏览器后服务继续运行。启动命令加 `status`、`restart`、`stop` 查看状态、重启或停止，例如 `./console.sh stop`。自定义端口时每次带上相同的 `--port 8769`。
- **更新代码**　重新启动即可。启动器只管理同一代码目录的服务，版本相同则复用，操作台代码或锁文件更新后会在原端口重启并同步依赖。运行、暂停、标定或登录时，请先结束当前任务。旧版服务需先保存回放再手动关闭。停止或升级会暂存最近一局已结束任务的画面和记录，供下次启动恢复。
- **查找环境**　依次检查 `WM_RUNTIME`、`WM_AG_DATA/wm_runtime`、仓库旁已有的 `wm_runtime/envs/inspatio-py312`，否则使用安装脚本默认位置。日志在运行目录的 `cache/console/<端口>.log`。可用 `UV` 指定 uv 可执行文件。

</details>

## 构造 CoT 数据

真机轨迹可先用 GPT 对整集做语义切分，再按动作生成 CoT。见[全局切分与断点恢复](docs/cot-global-planning.md)和[FineART 十集验证配方](configs/data/cot/recipes/fineart_global10.yaml)。

第一次使用，打开「题库与数据 → 数据分布」，找到双箱分拣，点「补采」。把起点数改为 1，点「开始采集」。[看图走一遍](docs/cot.html#steps)。

已有数据或其他目标可直接打开「采集与筛选」。

| 你想做什么 | 在操作台里选 |
| --- | --- |
| 不用模型，批量记录动作和画面 | 在线采集 → 按参考策略采集 |
| 看模型怎样预判、操作和调整 | 在线采集 → 模型操作全过程 |
| 把给定动作放进仿真，采集前后画面 | 在线采集 → 按动作序列执行 |
| 给真机或仿真记录补标 | 导入已有轨迹 |
| 从失败现场继续尝试 | 失败历史纠偏，可用原模型或换模型 |
| 只改一个量，比较动作后果 | 按动作序列执行 → 同起点实测对比 |
| 检查固定成败的旧样例 | 预设对照 · 回归测试 |

每次模型操作只选一个模型。原始轨迹和纠偏结果分开保存。已有轨迹放在 `$WM_RUNTIME/trajectories/批次名/trajectory.jsonl`，或用 `WM_TRAJECTORIES` 指定批次父目录。真机由现场控制器执行，平台接收记录。详见[轨迹格式和采集接口](docs/cot.html#import-data)。

缺标和异常片段可以保存为候选清单。事后标注单独运行，操作台可查看已发布的结果。

<details>
<summary>用命令行生成一批候选，或接入真机场景</summary>

在仿真环境中运行[示例配方](configs/data/cot/recipes/capture.yaml)。每次换一个新输出目录。

```bash
python -m tools.data.native_pipeline --recipe configs/data/cot/recipes/capture.yaml --out demo
```

示例执行双箱分拣，查看 `demo/source/trajectory.jsonl` 和 `demo/candidates/candidates.jsonl`。将 `--out demo` 换成 `--preview` 可以只检查步骤。操作台只统计 `$WM_RUNTIME/outputs/native/` 下的批次，按[采集计划](configs/data/cot/distributions/pilot.yaml)计算布局缺口。默认不调用模型，也不提交标注。在线采集或模型标注需要在配方中指定模型，并在命令中加 `--allow-models`。

[Real2Sim 实操](examples/real2sim/README.md)介绍如何用[场景配置](configs/real2sim/)和观测生成初态。仅回放关节轨迹无法验证接触和抓放，使用辅助搬运的示例不能用于真机策略排名。

**Nero 双臂倒米**　「题库与数据 → Real2Sim」与 CLI 共用后端。[倒米物理仿真](examples/real2sim/README.md#nero-倒米物理仿真)使用 `python -m wmllm.real2sim pour`，支持实录指令、关节策略、夹爪目标及逆解与伺服四种对照。[多示教建模与冻结验证](examples/real2sim/README.md#nero-多示教建模与冻结验证)使用 `python -m wmllm.real2sim nero`，可下载模型、RUA 代码和误差报告。[逐条示教回放](examples/real2sim/README.md#nero-双臂倒米与-rua-示教策略)使用 `python -m wmllm.real2sim rua`。

</details>

## 训练与评测

### SPAR 增量动作

V4、V5 和 V6 均只训练 SPAR 机器人对话。V4 保留原推理和带围栏的稀疏 JSON。V5 使用 `eef_delta_cm_rad_v2`，训练与评测统一关闭思考，直接输出紧凑 JSON。V6 在 V5 基础上仅增加同阶段两步动作与实测结果推演。先[还原对话](docs/sft.html#restore)，再按版本建索引。

[V5 六份真实样本](docs/sft.html#v5-samples)展示了两种控制指令。单步增量写入 `action`，四步规划写入固定长度的 `actions` 数组。68.85% 的控制对话有可靠阶段，每轮在 `action` 前写 `subtask`。其余控制对话和辅助任务省略阶段。LIBERO 和 RoboTwin 默认要求两个字段，历史保留完整 JSON。全库 2,684,938 份对话、9,897,959 轮回答共计 667,206,958 个监督 token，比 V4 少 20.38%。

[V6 与 V5 的单变量对照](docs/sft.html#v6-samples)沿用全部 2,684,938 个 RoboDesk 窗口、相同基座、16K 装包和训练超参。只有部分控制对话的末轮改为[两步动作与实测变化](docs/sft.html#v6-measurements)，四步规划、逆动力学和定位不变。

```bash
python -m tools.data.build_spar_v4 --data "${DATA_DIR}/SPAR-SFT-RoboDesk"
python -m tools.data.build_spar_v5 --data "${DATA_DIR}/SPAR-SFT-RoboDesk"
python -m tools.data.build_spar_v6 --data "${DATA_DIR}/SPAR-SFT-RoboDesk"
```

| 纯 SPAR 配置 | Qwen3.5-9B | Qwen3.8-27B |
|---|---|---|
| V4 · 原始推理 | [9B 训练](configs/training/sft/spar/v4_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) · [评测](configs/eval/sft/spar/v4_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) | [27B 训练](configs/training/sft/spar/v4_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) · [评测](configs/eval/sft/spar/v4_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) |
| V5 · 紧凑单步 | [9B 训练](configs/training/sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) · [评测](configs/eval/sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) | [27B 训练](configs/training/sft/spar/v5_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) · [评测](configs/eval/sft/spar/v5_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) |
| V6 · 同阶段两步推演 | [9B 训练](configs/training/sft/spar/v6_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) · [评测](configs/eval/sft/spar/v6_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) | [27B 训练](configs/training/sft/spar/v6_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) · [评测](configs/eval/sft/spar/v6_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) |

[V6 训练与评测](docs/sft.html#v6-prepare)对至少三轮的控制窗口按 30% 抽样。已知阶段切换或失效时整窗保留单步。每 400 步保存断点，[导出权重](configs/eval/README.md#spar-权重与评测协议)后用同名配置独立评测。三版共用 [LIBERO 法兰与夹爪校准](docs/assets/experiments/spar_v4_eval_alignment_rca.md)，默认每次只执行一步。

### 其他训练与评测入口

在 Linux x86_64 上安装 [uv](https://docs.astral.sh/uv/)，选择[训练配方](configs/training/)。下面以 Qwen4-35B-A3B 监督微调为例，先核对模型与数据路径。

```bash
export TRAIN_CONFIG=configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml
uv run scripts/env/setup.py
bash scripts/train/run_sft.sh --startup-check
```

检查通过后运行 `bash scripts/train/run_sft.sh` 开始训练。驱动与编译工具见[运行环境](environments/README.md)，多机部署见[云端启动](environments/swift/CLOUD_STARTUP.md)。

<details>
<summary>切换训练环境、准备 FineART 数据</summary>

同一份 YAML 选择训练、评分和推理环境。首次使用新配方时再运行一次 `uv run scripts/env/setup.py`，只安装缺少或已更新的环境。加 `--plan` 查看安装清单，加 `--check` 核对版本。已装好的配方直接切换 YAML，无需手动激活。

```bash
bash scripts/data/build_fineart_fast_batch.sh --group 0
```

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

默认 `allow_null_progress=True`，保留 `progress: null` 的起步帧样本。设为 `False` 时丢弃这类样本，并要求输出非空子任务文本。`position_unit="cm"` 在读取时统一换算末端/基座坐标与 `move` 标签（夹爪保持 mm，旋转保持 deg）。`render_fast_user` 同时被 `wmllm/api/protocol.py` 复用，确保 SFT、离线闭环评测与在线 RL 渲染口径一致。

</details>

<details>
<summary>强化学习 · 预览四种训练配置</summary>

支持 ms-swift 单轮 GRPO 和 AReaL 异步强化学习。先将下方示例路径替换为实际路径。`--dry-run` 只打印启动计划。四条命令分别对应真机离线、自由 CoT、因果内化和 RoboTwin 闭环。详见[训练说明](wmllm/trainer/README.md)。

```bash
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/fineart_swift_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B --WM_TASK_MANIFEST=/path/to/val.jsonl
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/bimanual_direct_free_cot_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/bimanual_causal_swift_grpo_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B --WM_TASK_MANIFEST=/path/to/rlvr_manifest.jsonl
bash scripts/train/run_rl.sh --dry-run \
  --RL_CONFIG=configs/training/rl/robotwin_smoke.yaml --MODEL_DIR=/path/to/Qwen3.5-9B
```

</details>

<details>
<summary>评测基准（三大收录组 · 多节点 DP · Native / RUA 分轨）</summary>

操作台有「按平台」「按数据分布」「评测基准」三个页签。原「正式评测」「待验题」「已停用」已并入 **评测基准 → 自有评测集**。可用 `python -m apps.console.server --benchmark-only` 单独打开评测基准。

操作台与命令行共用三层目录，按 **共享环境资产 → 评测协议与固定清单 → 三大收录组** 组织。**10 项公开基准（22 个协议）与轨道 B（4 个协议）** 共用 13 套共享环境资产，合计注册 11 项基准、26 个协议。同一环境资产在后端仅维护一份配置，状态与结果自动同步。

- **开源评测集（简化版）**（`open-lite`）：RoboTwin `full500`（50 任务 × 10 轮，500 局）、LIBERO 原版四套件（2,000 局）、LIBERO-Plus `sampled56`（56 局抽样，待验证）、ERQA / CV-Bench / MMMU 全量（3,938 题），及待接入的 2D Pointing / Ora ABC。
- **开源评测集（完整版）**（`open-full`）：RoboTwin `full500`（500 局）、LIBERO 原版（2,000 局）、LIBERO-Plus 全量（10,030）、全量 VQA（3,938 题），并折叠收录 **其他开源扩展**（`open-extensions`，11 项，需显式调用）。
- **自有评测集**（`own-suite`，`suite` 展开 8 项 = 2 项 InSpatio + 6 项轨道 B，跳过本地题库与规划项）：本地题库、InSpatio 工位与 **[轨道 B · 统一语言空间](docs/benchmark.html#track-b)**（`track-b`）。轨道 B 已接入 B1 的 `next_state`（400 对）、`counterfactual`（100 组）、`language_idm`（400 对）和 B2 `postgrasp`（44 适用抓持任务 88 局含 20 任务 40 局锚定切片，含 `offline1` / `offline3` / `closed_loop` 三配置与 `standard45` / `full_budget` 预算）。首份 v1 真实物理冻结包待生成与标定，缺包时默认不可用并阻止运行。
- **多节点评测**　[配置指南](configs/eval/README.md)列出共用原始模型 `base/` 及对应训练阶段的 `cpt/`、`sft/`、`rl/`。一份 YAML 可组合多个评测集、配置推理服务和断点续跑。`suite lite` 和 `suite full` 分别为简化版和完整版加上 `track-b`，各 15 项。
- **统计表和过程记录**　独立 YAML 评测的进度、成绩和结果链接见 `<output_dir>/<name>/<iter>/summary.md`，同目录的 `summary.json` 保留完整统计。可用 `--NAME` 和 `--ITER` 指定实验名和步数。默认保存仿真轨迹和日志，视频可用 `--SAVE_VIDEOS=true` 开启。三个开关都可在 `recording` 中单独设置。
- **统一资产下载根目录与安装器**：跨平台（Linux / macOS / Windows）统一由下载根目录推导数据与仿真环境路径；操作台「下载设置」支持查看或（在受信任根目录下）浏览文件夹切换路径，`python -m wmllm.eval benchmark setup` 与 `scripts/env/setup_benchmarks.py` 共用声明式资产清单（`configs/eval/assets.json`）按 SHA256 校验下载与安装。
- **Native 与 RUA 分轨**：操作任务按协议选择 `--execution-mode native | rua-clean | rua-sim`，在 `rua-sim` 下可用 `--tool-profile no-simulate` 关闭试算作对照。结果按基准、协议和执行模式分别归档。

```bash
# 查看/配置统一下载根目录与数据准备计划（Linux / Windows 通用）
python -m wmllm.eval benchmark paths
python -m wmllm.eval benchmark paths --set-download-dir /path/to/ag_data
python -m wmllm.eval benchmark setup --group open-lite --plan

# 查看三大收录组与环境状态
python -m wmllm.eval benchmark collections
python -m wmllm.eval benchmark list --expand
python -m wmllm.eval benchmark check robotwin --protocol nanoastra --level smoke

# 单独预览模型服务
python -m wmllm.serving --MODEL_DIR=/path/to/checkpoint --TP=4 --dry-run

# 干跑检查声明式评测 YAML（单机/6 机云端拓扑与训练一致）
bash scripts/eval/run_eval.sh --startup-check
bash scripts/eval/run_eval.sh --EVAL_CONFIG=configs/eval/base/qwen3_8_27b.yaml --dry-run
bash scripts/eval/run_eval.sh --EVAL_CONFIG=configs/eval/sft/fast_action/v9_qwen3_8_27b_sft3000.yaml --dry-run

# 干跑检查轨道 B 的输入目录与记录数（b1 核对 100/400/100；freeze 核对全部 100/400/100/88）
python -m tools.sim.prepare_track_b --version v1 --stage freeze --dry-run

# 预览可选的 RoboTwin 抽样清单（50 任务 × 2 轮 = 100 局）
python -m wmllm.eval benchmark plan robotwin --protocol nanoastra --manifest sampled100 --config paused --purpose experiment

# 运行 RoboTwin 2.0 下的 nanoAstra 协议（paused / blocking / streaming）
python -m wmllm.eval benchmark run robotwin --protocol nanoastra --config paused --task place_empty_cup --episodes 10

# 在 LIBERO 原版上运行 RUA 对照
python -m wmllm.eval benchmark run libero --protocol libero_spatial --task libero_spatial:0 --execution-mode rua-clean

# 将两个运行 ID 填入环境变量后比较 ΔSR，可追加 --distilled "$DISTILLED_RUN_ID" 计算蒸馏保留度
python -m wmllm.eval benchmark compare "$NATIVE_RUN_ID" "$RUA_RUN_ID"

# 安装独立隔离仿真环境（落入 $WM_RUNTIME，互不干扰）
MUJOCO_GL=osmesa bash scripts/env/setup_libero_env.sh --target original --smoke
MUJOCO_GL=osmesa bash scripts/env/setup_libero_env.sh --target plus --smoke
bash scripts/env/setup_simpler_env.sh --smoke
```

</details>

<details>
<summary>评测与闭环执行 · 离线比较、RoboTwin 和策略服务</summary>

[评测说明](wmllm/eval/README.md) · [策略接口](wmllm/agent/README.md)。比较模型时需先分别生成两次评测结果。

```bash
bash scripts/eval/run_eval.sh \
  --MODEL_DIR=/path/to/Qwen3.5-9B \
  --MANIFEST=/path/to/val.jsonl --OUT_DIR=/tmp/eval_out
python3 -m wmllm.eval state-predict --bimanual-benchmark --policy oracle --out-dir /tmp/eval_bimanual
python3 -m wmllm.eval compare --run "Base=/tmp/eval_base" --run "Candidate=/tmp/eval_out" --out-dir /tmp/eval_cmp

# 闭环执行和策略服务支持 direct、predict_replan、lookahead
bash scripts/run/run_task.sh --ENV=robotwin --TASKS=click_bell --MODEL_DIR=/path/to/Qwen3.5-9B --MODE=lookahead
bash scripts/run/serve_agent.sh --BACKEND=vlm --BASE_URL=http://127.0.0.1:30000/v1 --MODEL_NAME=Qwen3.5-9B --MODE=lookahead --PORT=10093
```

</details>

<details>
<summary>开发与文档维护</summary>

| 要改什么 | 代码与配置 |
| --- | --- |
| 操作台 | [界面、HTTP 和 Notebook 桥接](apps/console/) · [模型接入](wmllm/agent/backends/) |
| 评测基准与 RUA | [共享评测后端与适配器](wmllm/eval/benchmarks/) · [RUA 工具契约与副本隔离](wmllm/agent/rua/) · [独立环境安装](scripts/env/) |
| 任务与场景 | [执行与题库](wmllm/workflow/native/) · [默认题库](configs/data/cot/tasks/default.yaml) · [场景](configs/real2sim/) |
| CoT 数据 | [采集与标注](wmllm/dataset/cot/) · [造数配方](configs/data/cot/recipes/) |
| 训练 | [监督微调](configs/training/sft/) · [强化学习](configs/training/rl/) |

- [核心模块](wmllm/README.md) · [运行环境](environments/README.md) · [配置](configs/README.md) · [命令](scripts/README.md) · [数据工具](tools/data/README.md)
- [场景实操原文](examples/real2sim/README.md) · [Fast Action 实验总表、SwanLab 日志与 RoboTwin 对照](docs/assets/experiments/fast_action.md)

实操步骤和实验记录各自只改对应的 Markdown 原文。七页导航和公共样式统一维护在 `docs/index.html`。专页样式放在公共样式块外。`docs/sft.html` 仅同步导航，正文与样式在该页维护，样本按[复现命令](docs/sft.html#reproduce)更新。改完运行下列命令，同步并核对各页。需要 Python 3.10+、`markdown-it-py` 和 `beautifulsoup4`，与训练环境无关。

```bash
python3 scripts/reports/update_handbook.py
python3 scripts/reports/update_handbook.py --check
```

`docs/assets/` 保存生成文档用的实验记录、插图和历史资料。

</details>
