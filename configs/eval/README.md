# 用 YAML 配置评测

## 云侧与命令行统一启动入口（无需 cd、无需手动导出 HF）

云侧设置 `work_dir=/opt/huawei/dataset/ag_data/code/wmLLM`。平台只用以下两个 `run_shell_script` 入口，按作业类型选择一行。

| 作业 | `run_shell_script` | 配置参数示例 |
|---|---|---|
| 训练 | `scripts/train/run_sft.sh` | `TRAIN_CONFIG=configs/training/sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml` |
| 独立评测 | `scripts/eval/run_eval.sh` | `EVAL_CONFIG=configs/eval/sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml` |

命令行可从任意目录调用同一脚本。下面的评测示例只预览，正式运行时去掉 `--dry-run`。

```bash
work_dir=/opt/huawei/dataset/ag_data/code/wmLLM
bash "$work_dir/scripts/train/run_sft.sh" --TRAIN_CONFIG=configs/training/sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml
bash "$work_dir/scripts/eval/run_eval.sh" --EVAL_CONFIG=configs/eval/sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml --ITERS=800,2000 --dry-run
```

SPAR V5、V6 默认依次评测 400、800、1200、1600、2000 步。wmLLM-Fast V1 还评测 2400、2800、3200 步。可追加 `--ITER=2000` 选一步，或用 `--ITERS=800,2000`（环境变量 `ITERS=800,2000`）覆盖列表。正式评测前，节点 0 用 CPU 将选中的完整 Swift FSDP2 断点自动导出到 `checkpoint-N/hf`。其他节点等待导出完成，已有完整权重直接复用。预览只读，不导出权重。

## 选择配置

原始模型放在 `base/`，供持续预训练、监督微调和强化学习共用。训练后的模型沿用 `configs/training/` 下的目录结构，把路径中的 `training` 换成 `eval`。例如快速动作微调的评测配置放在 `sft/fast_action/`，持续预训练和强化学习分别使用 `cpt/` 和 `rl/`。新配置可复制 [template.yaml](template.yaml)。

| 配置 | 权重 | 默认部署（8 卡 H800） | 评测标识 `run_key` |
|---|---|---|---|
| [Qwen3.5-9B 原始模型](base/qwen3_5_9b.yaml) | `Qwen/Qwen3.5-9B`（19 GiB） | `tp_pool`，`tp=1`（8 副本/节点） | `qwen3.5-9b-base` |
| [Qwen3.8-27B 原始模型](base/qwen3_8_27b.yaml) | `Qwen/Qwen3.8-27B`（52 GiB） | `tp_pool`，`tp=4`（2 副本/节点；可改 `tp=2` 起 4 副本） | `qwen3.8-27b-base` |
| [Qwen4-35B-A3B 原始模型](base/qwen4_35b_a3b.yaml) | `Qwen/Qwen4-35B-A3B`（106 GiB，含 38 GiB PLE） | `tp_pool`，`tp=4`（2 副本/节点；内含 `ep_size` 与 `tp=2 + PLE 卸载` 提速注释） | `qwen4-35b-a3b-base` |
| [Qwen3.8-27B V9 微调第 3000 步](sft/fast_action/v9_qwen3_8_27b_sft3000.yaml) | `v0-20261222-182054/checkpoint-3000/hf` | `tp_pool`，`tp=4`（2 副本/节点） | `v9-qwen3.8-27b-sft3000` |

四份配置使用完全相同的 **2,500 局仿真和 3,938 道问答题**。各评测集按表中顺序运行，每项单独计分。

| 评测集 | 选取方式 | 数量 |
|---|---|---:|
| RoboTwin 2.0（nanoAstra） | `protocol: nanoastra`、`config: paused`、`all: true`、`episodes: 10`（50 任务 × 10 局，可调 1–20，与论文同批固定种子） | 500 局 |
| LIBERO 原版四套件（Spatial / Object / Goal / 10） | 4 个套件 × 10 个任务 × 全部 50 个固定初始状态 | 2,000 局 |
| ERQA | 官方题集 | 400 题 |
| CV-Bench | 全部测试题 | 2,638 题 |
| MMMU | 全部验证题 | 900 题 |

在仓库根目录预览。以下命令只检查配置和本地资源，打印路径、题量、服务命令和客户端命令。缺少运行条件时会标记 `unavailable`。

```bash
bash scripts/eval/run_eval.sh --EVAL_CONFIG=configs/eval/base/qwen3_8_27b.yaml --dry-run
bash scripts/eval/run_eval.sh --EVAL_CONFIG=configs/eval/sft/fast_action/v9_qwen3_8_27b_sft3000.yaml --dry-run
```

评测统一使用 `scripts/eval/run_eval.sh`。只需启动推理服务时用 `python -m wmllm.serving --MODEL_DIR=/checkpoint --TP=4`。离线预演未指定显卡数量时按一组 TP 展示，传入 `--MA_NUM_GPUS=8` 可预览八卡部署。

可用 `--startup-check` 单独检查启动环境。确认权重、数据、仿真环境和显卡均已就绪后，去掉 `--dry-run` 分别提交两个作业。查看数据准备计划用 `python -m wmllm.eval benchmark setup --group open-lite --plan`。安装工具要求显式选择 `--group` 或 `--asset`。

### wmLLM-Fast 与 SPAR 权重及评测协议

[wmLLM-Fast V1](../training/sft/wm_fast/) 与 [SPAR SFT V4–V6](../training/sft/spar/) 各自使用同名的训练和独立评测配置。将训练路径中的 `configs/training/` 换成 `configs/eval/` 即可。

训练内的 `evaluation.tasks` 和独立 YAML 的 `tasks` 使用相同规则。`protocol: nanoastra` 选择 RoboTwin 的固定任务、种子和判分。`model_protocol` 选择模型使用的系统提示、实测状态、动作格式和单位。四个 LIBERO 套件复用对应的单臂模型接口。三个问答任务沿用各自的答题格式。

| 训练版本 | 五项机器人任务的 `model_protocol` | 独立评测 YAML |
|---|---|---|
| wmLLM-Fast V1（真机 92.0%、校准仿真 6.7%、去污染问答 1.3%） | `eef_delta_cm_rad_v4` 统一 cm/rad，按事件输出单步 `action` 或 1–4 步 `actions`，可选执行反馈 `feedback`，闭合到零时吸附至预紧位置 | [9B · TP 1](sft/wm_fast/v1_qwen3_5_9b_fsdp2_bf16_multisource.yaml) · [27B · TP 4](sft/wm_fast/v1_qwen3_8_27b_fsdp2_bf16_multisource.yaml) |
| V6 纯 SPAR（同阶段两步推演） | `eef_delta_cm_rad_v3` 默认单步 Fast，输出 `subtask` 和 `action` | [9B · TP 1](sft/spar/v6_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) · [27B · TP 4](sft/spar/v6_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) |
| V5 纯 SPAR | `eef_delta_cm_rad_v2` 无围栏的紧凑 JSON，先写 `subtask`，再将非零增量写入 `action` | [9B](sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) · [27B](sft/spar/v5_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) |
| V4 纯 SPAR | `eef_delta_cm_rad_v1` 每轮一个稀疏增量目标，厘米和弧度 | [9B](sft/spar/v4_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) · [27B](sft/spar/v4_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) |
| V3 | `spar_actions_v3` 当前阶段的 `subtask` 和 `actions` | 见训练配置中的 `evaluation` |
| V1、V2 | `spar_steps_v1` 单步 `progress` 和 `steps` | 见训练配置中的 `evaluation` |

#### wmLLM-Fast V1 独立评测

[云侧命令与数据准备](../../docs/sft.html#wm-fast-v1-prepare) · [八路分布和分层](../../docs/assets/data/wm_fast_v1.html#distribution) · [评测隔离](../../docs/assets/data/wm_fast_v1.html#wm-fast-v1-isolation)

两款模型均用 BF16 全参训练、FSDP2 和 `flash_ce`，关闭思考。每 400 步保存，最多保留 9 份断点。训练内关闭评测，独立作业依次评测第 400、800、1,200、1,600、2,000、2,400、2,800、3,200 步。比较 RoboTwin 和 LIBERO 四套任务的成功率、延迟与非法输出率，同时核对 ERQA、CV-Bench 和 MMMU 得分。

9B 用 TP 1，27B 用 TP 4。训练和评测均定位到 `${RUNTIME_DIR}/outputs/wm_fast_v1_qwen3_5_9b_fsdp2_bf16_multisource` 或 `${RUNTIME_DIR}/outputs/wm_fast_v1_qwen3_8_27b_fsdp2_bf16_multisource`。仅评末步可追加 `--ITER=3200`。

全量扫描得到 **6,342,509 个真机窗口**和 **151,015 个校准仿真上下文**，另加去污染的 HoneyDataV2。三路真机保留全部合格窗口，按本体和技能调整重复次数。 预计机器人占 98.7% 的包和 92.37% 的监督 token，其中真机贡献 87.61%、仿真贡献 4.76% 的监督 token。问答预计占 7.63%，软阈值为 9%，硬上限为 10%。

| 来源 | 窗口或对话 | 包占比 | 包数 | 总 token | 平均遍数 | 决策轮 | 物理步 | 监督 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SPAR RoboDesk | 2,684,938 | 40.5% | 1,679,618 | 40.64% | 4.04 | 51.11% | 31.27% | 32.02% |
| FineART | 1,721,492 | 29.0% | 1,202,688 | 28.91% | 4.73 | 16.36% | 32.45% | 29.26% |
| HY-UMI | 1,936,079 | 22.5% | 933,120 | 22.67% | 4.86 | 18.89% | 28.35% | 26.32% |
| CALVIN | 7,216 | 0.1% | 4,147 | 0.10% | 5.25 | 0.42% | 0.23% | 0.14% |
| RoboCasa | 60,637 | 2.0% | 82,942 | 2.00% | 7.80 | 5.53% | 3.33% | 2.17% |
| LIBERO-90 | 17,564 | 0.5% | 20,737 | 0.50% | 7.91 | 1.61% | 0.93% | 0.60% |
| RoboDojo | 65,598 | 4.1% | 170,036 | 3.85% | 7.90 | 6.08% | 3.44% | 1.85% |
| HoneyDataV2 | 44,295,078 | 1.3% | 53,912 | 1.33% | 0.0164 | 0.00% | 0.00% | 7.63% |

包数为运行时重分配前的确定性调度结果。总 token 占比沿用第一阶段估计，遍数和监督占比按各源实测装包密度推算。决策轮和物理步采用全量扫描后的更新估计。HoneyDataV2 的对话数和遍数以去污染前目录为分母。合计先求和再四舍五入，训练后的实际占比需按日志复核。

33,633 条仿真记录中排除 LIBERO 四套评测的 1,946 条、RoboTwin2 的 9,677 条和 RoboDojo 回放失败的 326 条。接纳 21,684 条成功记录，去重后为 21,580 个回合，共 1,826,286 张内嵌图。LIBERO 只读 `libero/libero_90/*`，跳过 `robotwin2_clean` 和 `robotwin2_rand`。RoboTwin2 与 LIBERO 评测示范混入率均为 0%。

#### SPAR SFT V4 至 V6

[V6 对照实验](../../docs/sft.html#v6-prepare)与同规模 V5 从相同原始权重启动，只训练 RoboDesk。至少三轮的控制窗口按 30% 抽样，已知阶段切换或失效时整窗保留单步。两步推演只替换入选对话的末轮。

两系列复用 [LIBERO 的法兰和全开校准](../../docs/assets/experiments/spar_v4_eval_alignment_rca.md)，各自使用表中对应协议。V4 原权重按原命令重启，保留 `distributed.resume: true`。仅 LIBERO 指纹变化时，失效的 LIBERO 分片自动重跑，校验通过的 RoboTwin 和问答分片直接复用，无需删目录。

V6 两种模型均关闭思考。机器人默认每轮用 V6 系统提示请求一个动作。单独诊断时可在 Python 中使用 `RolloutDeltaPolicy(mode="rollout")`，两步都必须有合法的 `action` 和 `outcome`。只执行第一步，将历史中的问题与回答还原成单步格式，再用新观测决策。正式评测保持默认 Fast，避免将推演延迟混入主对照。

[V5 训练配置](../training/sft/spar) 使用 `v5_*_spar_only.yaml`，训练前用 `python -m tools.data.build_spar_v5 --data "${DATA_DIR}/SPAR-SFT-RoboDesk"` 建索引。V5 机器人与视觉问答统一设置 `enable_thinking: false`。V4 保留上游推理，机器人请求需要思考前缀，`{}` 表示保持。两版均使用厘米、欧拉角弧度增量。

V5 在 LIBERO 和 RoboTwin 每轮都使用 `Reply with compact JSON only, containing "subtask" and "action".`。例如 `{"subtask":"Reach the cup","action":{"arm":{"x":2}}}` 表示沿 x 轴增加 2 cm，`{"subtask":"Reach the cup","action":{}}` 表示保持。缺少任一字段、阶段为空、非空推理和代码围栏均判为非法。控制器仅执行动作，最近三轮历史保留阶段和动作。9B 显式补历史空思考前缀，27B 由模板补齐。

`FastDeltaPolicy(include_subtask=False)` 使用[纯动作指令](../../docs/sft.html#v5-control-direct)，只接受 `action`，保持时回答 `{"action":{}}`。LIBERO 和 RoboTwin 沿用默认的 `include_subtask=True`。训练中的四步规划用 `actions` 数组。V5 全库监督共 667,206,958 个 token，比 V4 少 20.38%，[统计含每轮结束符](../../docs/sft.html#v5-mask)。

SPAR V4、V5、V6 的 9B 和 27B 配置每 400 步保存一次原生断点，最多保留最近 5 份。独立评测时保留训练版本目录的 `wm_launch.json`，启动器用它校验动作协议和模型规模。挂载路径变化时，用 `--DOWNLOAD_DIR` 指定本地数据根目录，或用 `--MODELS_DIR` 指定基础模型目录。导出保留原始精度和续训断点，不加载优化器。清理旧断点时，其中的 HF 权重也会被移除。

启用训后评测的配置自动使用本次最终权重。独立评测省略 `run_key` 时，启动器按实验名、步数和权重实际路径生成稳定标识。同一轮所有节点需使用同一挂载路径。

### 一个作业依次评测多个断点

[V4 9B 云侧配置](sft/spar/v4_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) 使用原训练实验的权重。云侧工作目录为 `/opt/huawei/dataset/ag_data/code/wmLLM`，启动脚本为 `scripts/eval/run_eval.sh`。单机八卡和多机使用相同的启动参数。

```text
--EVAL_CONFIG=configs/eval/sft/spar/v4_qwen3_5_9b_fsdp2_bf16_spar_only.yaml
```

V4 9B 使用下列三个断点，V5、V6 的四份配置均已填写实验目录和五个断点。V4 27B 保留单断点模板，可用 `--MODEL_DIR` 指定实验根目录或 Swift 版本目录并追加 `--ITERS=400,800,2000`。提交整批前请清除上一次单步评测遗留的 `MODEL_DIR`、`MODEL`、`RUN_KEY` 和外部端点变量。

```yaml
name: null
model: ${RUNTIME_DIR}/outputs/v4_qwen3_5_9b_fsdp2_bf16_spar_only
iters: [400, 800, 2000]
```

启动器先检查全部断点的 HF 权重、续训关系和已有输出目录。第 400、800 步来自 `v0-20261225-173340`，第 2000 步来自接续训练的 `v1-20261226-155851`。同一步有多个候选时，请指定唯一版本。缺少 HF 导出时，预览会列出需要导出的目录。已有导出不完整时，启动器报错并保留原文件。

| 启动参数 | 评测范围 |
|---|---|
| 只传 `--EVAL_CONFIG` | 按 YAML 中的 `iters` 顺序执行。加 `--dry-run` 可预演。 |
| 追加 `--ITER=800` | 只跑列表中的第 800 步。若同时指定权重，步数必须一致。 |
| 追加 `--ITERS=iter-800,iter-2000` | 按指定顺序运行，等价于 `--ITERS=800,2000`。Python 客户端用 `--iters`。 |
| 追加 `--MODEL_DIR=/path/to/checkpoint-600` | 只跑这个断点，并在需要时自动导出 HF 权重。 |
| 追加 `--MODEL_DIR=/path/to/checkpoint-600/hf`，省略 `--ITER` | 只跑这份含 `config.json` 的 HF 权重，即使第 600 步不在列表中。传入实验根目录或版本目录时仍使用列表。 |

各节点使用相同的共享挂载路径、输出目录和主节点地址。启动器先核对整批计划，每轮结束后回收各节点的服务并汇总退出码，任一节点失败就停止。中断后可重新提交原列表，或移除已完成的步数。保留在列表中的断点仍会启服并逐片验证缓存。

多步评测由启动器切换权重，请省略固定的 `run_key`、`RUN_ID`、`distributed.attempt_id` 和外部服务地址。Python 客户端支持用 `--dry-run --json` 查看整批计划，执行时用 `--iter` 选定单步。训后评测只使用最终权重，请继续引用单步配置。

## 查看统计表和过程记录

独立 YAML 默认使用 `layout: named`。打开 `<output_dir>/<name>/<iter>/summary.md` 查看进度，例如 `qwen3_5_9b/base/summary.md` 或 `spar_only/iter-400/summary.md`。主节点在预检前建表，按样本数更新进度。失败或取消时，表中保留已完成的成绩和中断原因。预览和启动检查不会创建结果或日志。

| 文件 | 内容 |
|---|---|
| `summary.md` | 每个评测集一行，列出协议、状态、主指标、成绩、分项、完成数、耗时和结果链接。CV-Bench 分列 2D 和 3D 成绩，各评测集独立计分。 |
| `summary.json` | 同一时刻的完整数据，含模型、权重、服务配置、记录开关和各项原始统计，可用于后续分析。 |
| `logs/node-*.log` | 各节点本次启动的控制台输出。重启会生成新文件。 |
| `logs/node-*-sglang-*.log` | 开启 `recording.save_logs` 时，每个 SGLang 实例单独保存原生日志。每个节点仅将 0 号实例的启动输出同步到控制台。 |

`01-robotwin-nanoastra-paused/`、`02-libero_spatial/` 等相对链接按任务顺序指向 `<output_dir>/benchmarks/<benchmark>/<run_id>/`。`summary.json` 中的 `artifacts` 相对于摘要目录，`run_id` 可用于查询和对比。始终保留配置、状态、事件、逐样本结果和评分。以下三个开关相互独立，按需节省磁盘空间。

| YAML 字段 | 默认值 | 开启后额外保存 |
|---|---|---|
| `recording.save_trajectories` | `true` | nanoAstra 的提示、回合图片和 `trace.json`。LIBERO 和 InSpatio 的 `upstream/trajectories/*.jsonl` 记录每次真实执行动作前的状态、指令、动作、适用的模型回复及最终判定。RUA 另存决策和工具调用，关闭后仍保留审计。 |
| `recording.save_videos` | `false` | nanoAstra 每局目录内的 `video.mp4`、LIBERO 主视角和 InSpatio 正面相机的 `upstream/videos/*.mp4`。需要可用的视频编码器，缺少视频或文件为空时该项失败。 |
| `recording.save_logs` | `true` | 节点控制台、推理服务原生日志、成功进程的 `worker.log` 和 ERQA、CV-Bench、MMMU 的 `upstream/response-*.json`。关闭后仍保留失败分片的日志。 |

例如只保存视频，先预览生效的设置。

```bash
bash scripts/eval/run_eval.sh --EVAL_CONFIG=configs/eval/base/qwen3_8_27b.yaml \
  --SAVE_TRAJECTORIES=false --SAVE_VIDEOS=true --SAVE_LOGS=false --dry-run
```

Python 命令对应 `--save-trajectories=false --save-videos=true --save-logs=false`。环境变量分别为 `WM_BENCHMARK_SAVE_TRAJECTORIES`、`WM_BENCHMARK_SAVE_VIDEOS`、`WM_BENCHMARK_SAVE_LOGS`。YAML 中只在顶层 `recording` 填写布尔值 `true` 或 `false`，不要把开关放入 `ENV`。所有节点的有效开关必须一致。

## 华为云多节点启动

每个节点运行一次 `scripts/eval/run_eval.sh`，所有节点使用同一份 YAML。平台启动参数可填 `--EVAL_CONFIG=configs/eval/base/qwen3_8_27b.yaml`。也支持空格分隔的 `--EVAL_CONFIG 文件名` 或环境变量 `EVAL_CONFIG`。这些方式与 `--COLLECTION`、`-- run`、`-- suite` 互斥。

- 6 个节点、每节点 8 卡时，平台提供 `MA_NUM_HOSTS=6`、`MA_NUM_GPUS=8`。每个节点的 `VC_TASK_INDEX` 分别为 0 至 5，`VC_WORKER_HOSTS` 包含 6 个主机名。也可显式传入 `NNODES`、`NODE_RANK`、`NPROC_PER_NODE`、`MASTER_ADDR`。多节点必须指定节点编号。
- 每节点启动两个服务，分别使用显卡 `0,1,2,3` 和 `4,5,6,7`。评测进程依次使用 `0,4,1,5,2,6,3,7`，前两个进程就能用到两个服务。6 个节点合计 12 个服务，最多 48 个评测进程。
- 平台注入的 `--OUTPUT_DIR`、`--LOG_DIR` 不改变评测结果位置。所有节点必须能读写同一 `output_dir`。每个节点只访问本机的模型服务，节点间通过共享目录协调。

以下命令模拟第 6 个节点，仅用于核对启动参数。

```bash
VC_TASK_INDEX=5 VC_WORKER_HOSTS=n0,n1,n2,n3,n4,n5 \
bash scripts/eval/run_eval.sh --dry-run \
  --work_dir="$PWD" --run_shell_script=scripts/eval/run_eval.sh \
  --MA_NUM_HOSTS=6 --MA_NUM_GPUS=8 --np=48 \
  --EVAL_CONFIG=configs/eval/sft/fast_action/v9_qwen3_8_27b_sft3000.yaml
```

## 用 tasks 选择评测集

独立评测在顶层写 `tasks`，训练时写在 `evaluation.tasks`。两者使用同一套选择规则。每项用 `task` 指定评测集，用 `subtask` 选择其中一个子任务。旧版独立配置请把 `benchmarks` 改为 `tasks`，把原来的 `benchmark` 改为 `task`，原来的单任务字段 `task` 改为 `subtask`。

```yaml
tasks:
  - task: robotwin
  - task: libero
  - task: erqa
  - task: cv-bench
  - task: mmmu
```

| 评测集 | 默认协议 | 省略范围时的选择 |
|---|---|---|
| `robotwin` | `nanoastra` | 固定清单 `full500`，共 500 局。指定 `config` 或 `episodes` 时覆盖全部 50 个任务。每任务可选 1–20 局，`paused` 默认 10 局，`blocking` 和 `streaming` 默认 5 局。 |
| `robotwin` 并指定 `protocol: official` | `official` | 每种环境 50 个任务，每任务默认 100 局，共 5,000 局。 |
| `libero` | `libero_spatial` | 全部 10 个任务，各 50 局（共 500 局，与学术界标准对齐）。换成 `libero_object`、`libero_goal` 或 `libero_10` 时同样各 50 局；训练中可用 `episodes: 10` 等缩小规模。 |
| `libero` 并指定 `protocol: libero_plus` | `libero_plus` | 固定清单 `sampled56`，共 56 局。指定 `episodes` 或 `seed` 时改为全部 10,030 局，每任务限 1 局。 |
| `erqa` | `official` | 全部 400 题 |
| `cv-bench` | `test` | 全部 2,638 题，报告 2D、3D 和加权成绩 |
| `mmmu` | `validation` | 全部 900 题 |
| `inspatio` | `public-mujoco` | 全部 4 个布局 |
| `simpler` | `visual_matching` | 5 个任务的全部变体和初始状态，局数由本机安装的评测矩阵决定 |
| `track-b` | `next_state` | 全部 400 对样本 |
| 其他评测集 | 注册表中的第一个协议 | `all: true`，可用性以预检结果为准 |

原版 LIBERO 和 RoboTwin `official` 显式填写 `all: true` 时沿用全量默认局数。指定 `subtask` 时默认 1 局，指定 `episodes` 时按填写值执行。操作台的 nanoAstra 条目默认使用冻结清单，切换「场景模式」到「自定义局数」即可查看预计总局数。

显式填写 `all`（包括 `false`）、`manifest`、`subtask`、`case`、`question_id`、`question_type`、`event` 或 `pairs` 后，保留所选范围。`--dry-run` 会展开协议、范围、数量和状态。依赖本机数据才能确定的数量，缺少数据时显示 `?`。指定协议仍须满足其运行条件，例如 RoboTwin 的 `official` 需要 XPolicyLab 策略服务，不能用普通对话模型服务替代。

### 缩小范围或组合选取

复制 [template.yaml](template.yaml)。以下示例保留简化版中的原版 LIBERO 和问答题，再加入 50 局 RoboTwin。

```yaml
tasks:
  - collection: open-lite
    exclude: [full500, libero/libero_plus]
    overrides: {timeout: 7200}
  - task: robotwin
    manifest: sampled50
    on_unavailable: skip
```

- 用 `python -m wmllm.eval benchmark collections` 查看收录组、协议和清单。`exclude` 可写清单名或 `评测集/协议`。`overrides` 可覆盖组内的用途、超时、执行方式、预算和工具设置。无匹配的排除项、重复评测请求、重复的 YAML 键和未知字段都会报错。
- 单测一个任务时，用 `subtask: click_bell` 替换上面的 `manifest`，再按需添加 `episodes: 2`。固定清单不能和子任务、局数、种子或 `all: true` 同时使用。
- RoboTwin 的 `sampled50`、`sampled100`、`full500` 分别为每个任务 1、2、10 轮。LIBERO-Plus 的 `sampled56`、`sampled140` 分别抽取 56、140 局，清单已固定，运行结果待验证。

### 训练期间与训练结束后

```yaml
evaluation:
  before_train: false
  interval: 1000
  after_train: true
  tasks:
    - task: erqa
    - task: cv-bench
      interval: 2000
    - task: robotwin
      when: after_train
```

| 训练设置 | 执行时机 |
|---|---|
| `before_train` | 默认 `false`。设为 `true` 在首次更新前评测当前权重。 |
| `interval` | 默认 `0` 关闭周期评测。正整数 N 表示每 N 步评测一次，包含恰好命中的最终步。单项可指定自己的周期。 |
| `after_train` | 默认 `true`。训练成功结束后对最终权重评测一次。 |

每个任务分别取训前、周期和训后的目标步并集，同一步只评测一次。命中最终步的任务统一在训练成功退出后执行。SPAR V4～V6 和 wmLLM-Fast V1 默认三项全关。只传 `--evaluation_interval=400`，训练 2,000 步时会评测第 400、800、1,200、1,600、2,000 步。再加 `--evaluation_after_train=true`，第 2,000 步仍只测一次。`--evaluation_enabled=false` 强制关闭全部基准评测。

命令行参数为 `--evaluation_before_train`、`--evaluation_interval`、`--evaluation_after_train`。单项的 `when: after_train` 将该项限定为训后执行，与单项 `interval` 互斥。也可以用 `evaluation.after_train_options.config` 引用独立 YAML 替换训后任务，此时请移除单项的 `when: after_train`。训练期间仿真和推理共用显卡，建议将推理显存比例调到 0.60 或更低，或把耗时仿真安排到训后。评测结果从 `<训练版本目录>/benchmarks/step-<步数>/periodic` 或 `after_train` 查看。详见[训练配置说明](../../wmllm/trainer/README.md)。

## 配置字段与覆盖顺序

**命令行参数 > 已设置的环境变量 > YAML > 默认值**。例如在原始模型命令后追加 `--TP=2 --WORKERS_PER_NODE=4 --RUN_KEY=base-tp2`，即可预览另一套部署。环境变量使用相应的大写参数名。例外是 `name` 和 `iter`，启动器只接受显式的 `--NAME` 和 `--ITER`，忽略系统环境中的 `NAME`、`ITER`。直接运行 Python 客户端时使用 `--name` 和 `--iter`。

| 字段 | 用法 |
|---|---|
| `name` | 实验名。省略、`null` 或 `auto` 时，依次从训练记录 `wm_launch.json` 的 `run_name`、`save_dir` 目录名、训练配置文件名、断点上方的实验目录、显式服务名称、评测 YAML 文件名推导。 |
| `iter` | `400` 和 `iter-400` 均写入 `iter-400/`，数字步数必须与断点一致。`base`、`sft3000` 等标签原样保留。默认或 `--ITER=auto` 从 `checkpoint-N/hf` 推导为 `iter-N`，普通模型使用 `base`。 |
| `model`、`model_name` | 本地 Hugging Face 权重目录和服务名称，分别对应 `--MODEL_DIR`、`--MODEL`。省略名称时从原始路径推导，保留训练版本和步数。已有服务可用 `model: null` 并填写实际服务名称。 |
| `iters` | 非空列表，按声明顺序执行。接受正整数、`"400"` 或 `"iter-400"`，归一化后不能重复。仅支持 `layout: named`，应省略 `iter` 或设为 `auto`。 |
| `run_key`、`purpose` | 多步时按断点自动生成运行标识。单步显式指定 `--RUN_KEY` 时所有节点共用该值。用途可选 `experiment`（默认）、`official`、`smoke`。正式成绩还须满足协议要求。 |
| `download_dir`、`output_dir` | 下载根目录和结果根目录，对应 `WM_DOWNLOAD_DIR`、`WM_EVAL_OUTPUT`。可用 `--DOWNLOAD_DIR` 临时覆盖下载根目录。 |
| `ENV` | 可填写字符串、数字、布尔值，如 `WM_SGLANG_START_TIMEOUT`。节点编号、模型、显卡和路径等已有专用配置的参数不能重复填写。 |
| `on_unavailable` | 默认 `fail`，预检发现任一项不可用即停止。`skip` 只跳过预检不可用的项，单项可覆盖全局设置。各节点可用性不一致会报错。执行中模型服务连续失败仍会终止评测。 |
| `serving.backend`、`serve_mode`、`base_url` | `--BACKEND` 选 `sglang` 或 `vllm`。`--SERVE_MODE=auto` 按任务类型选择部署方式。`tp_pool` 分组，`single` 共用一个服务，`none` 连接已有服务。填写 `base_url` 或 `--BASE_URL` 时使用该地址。 |
| `serving.gpus`、`tp`、`mem_fraction` | `--GPU=0,1,2,3`、`--TP=4`、`--MEM_FRACTION=0.60`。分组时显卡总数必须能被每组卡数整除。 |
| `serving.enable_thinking` | `true` 或 `false` 设置对话模板的思考开关，`null` 沿用模型默认行为。对应 `--ENABLE_THINKING` 或 `WM_BENCHMARK_ENABLE_THINKING`。 |
| `serving.backend_args` | 分别在 `sglang`、`vllm` 下写参数映射或字符串列表。主机、端口、模型名和并行卡数由启动器管理。显存比例与后端原生参数只能选一种写法。 |
| `distributed` | `--WORKERS_PER_NODE` 控制每节点并发，`--STAGGER_SECONDS` 控制启动间隔，`--MIN_FREE_GPU_MB` 设置空闲显存下限。`node_timeout` 和 `poll_interval` 分别控制节点等待超时和检查间隔，单位为秒。 |

路径支持 `${CODE_DIR}`、`${WM_AG_DATA}`、`${DATA_DIR}`、`${MODELS_DIR}`、`${RUNTIME_DIR}` 和 `${WM_RUNTIME}`。用 `python -m wmllm.eval benchmark paths` 核对本机目录。需要机器可读的计划时，运行 `python -m wmllm.eval benchmark recipe configs/eval/template.yaml --dry-run --json`。

## 中断后续跑

保持 `name`、`iter`、`run_key`、评测项顺序、模型和共享输出目录不变，在所有节点重新提交原命令。`distributed.resume: true` 只复用执行配置一致且文件校验通过的分片。切换思考开关后不会复用原分片。默认自动生成本次启动编号，手动指定 `attempt_id` 时每次重启都需换新值，同一次启动的各节点使用相同值。

更改轨迹或视频开关后，受影响的仿真分片会重新执行，问答分片仍可复用。单独更改日志开关不会重跑分片，也无法补录之前关闭的日志。排查失败分片时，查看 `<output_dir>/benchmarks/.distributed/<run_id>/attempts/<attempt_id>/errors/<unit_id>/worker.log`。

用 `python -m wmllm.eval benchmark results` 查看结果。独立对照实验请换用新的 `--NAME` 或 `--ITER`。同一目录的 `.identity.json` 绑定权重真实路径。`hf` 链接改指其他权重时会拒绝写入，原地替换同一路径的文件无法识别。

训练内评测沿用 `layout: legacy`。独立评测要续跑旧分片，可在 YAML 中设置 `layout: legacy` 并保留原来的 `run_key`。已完成的旧评测可用以下命令创建可读目录，复制摘要和日志并链接原归档。新布局的分片与旧布局相互独立。

```bash
python -m wmllm.eval.benchmarks.recipe_layout link-legacy \
  --legacy-dir "$RUNTIME_DIR/outputs/eval/benchmarks/recipes/<旧目录名>" \
  --name spar_only --iter 400
```

## 受控仿真评测

题目状态由 `catalog/` 下的目录决定。首题 `drawer_normal_001` 使用独立布局种子 `51001`，默认留在 `verifying/`。相机、目标、决策预算和判据保存在题目 YAML 内。

### 验题和发布

从仓库根目录运行。验题需要本机的 Trossen 资产、隔离 MuJoCo 环境和原生操控依赖，全程不调用外部模型。

```sh
python -m wmllm.eval catalog verify drawer_normal_001 --json
python -m wmllm.eval catalog show drawer_normal_001 --json
```

验题会检查种子与已知布局、复位状态、首帧、观测内容、原生正负例、重放及重复结算。`checks/hold_and_pull/v1/` 中每个 JSON 文件是一组按时间排序的绝对目标点，单位为毫米和度。验题器按单轮点数上限切分，最后单独提交 `stop`。空数组只提交 `stop`。偏移负例在起点满足两条约束，随后柜体在稳态窗口内滑出范围。

在操作台预览卡点击「开始验题」也能生成相同报告。通过后由审核人选择「移动到 → 正式评测」。修改题面、判据实现、相关运行代码、机器人资产或验题包后，旧指纹的报告会失效。

### 运行

待验题可在操作台试跑。正式运行要求题目已在 `released/` 且报告有效。CLI 支持已登录的 `codex:<型号>`、`agy:<型号>`、环境变量配置的模型和兼容 Chat Completions 的 API。

```sh
python -m wmllm.eval catalog run drawer_normal_001 --model "codex:$MODEL" --effort high --json
python -m wmllm.eval catalog run --all-released --condition normal --model "$MODEL" --endpoint "$ENDPOINT" --json
```

每次决策包括拒执和试算都占一轮。模型须在预算内主动 `stop`。后端保留最后控制目标，从结束时刻开始连续采样 0.5 秒。所有时刻开度须至少为 70 mm，柜体相对本局首次沉降位置的水平偏移须小于 30 mm。超时仍会结算，`physical_goal_met_at_timeout` 单独记录物理达标情况。统计正式成绩时仅使用 `official_eligible=true` 的结果。

### 证据与隔离

| 位置 | 用途 |
|---|---|
| `$WM_RUNTIME/outputs/eval/runs/<run_id>/` | `manifest.json`、`events.jsonl`、`judge.json`、`result.json` |
| `$WM_RUNTIME/outputs/eval/verification/<item_id>/<fingerprint>/` | `report.json`、`resets.jsonl`，报告中的各例通过 `run_id` 关联回放 |

可通过 `WM_EVAL_CATALOG` 和 `WM_EVAL_OUTPUT` 分别指定题目目录与评测输出根目录。也可用 `WM_EVAL_VERIFICATION`、`WM_EVAL_RUNS` 单独指定报告和运行目录。验题与正式运行需使用同一可信报告目录。测试时请同时隔离目录和证据。操作台下载的试跑、验题、正式评测回放均禁止导入原生 CoT 采集。
