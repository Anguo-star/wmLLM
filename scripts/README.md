# `scripts/` · 按职责划分的启动与运维脚本

`scripts/` 提供按配置启动完整流程的入口。单项检查、转换和修复工具放在 `tools/`。训练和预处理共同调用的数据逻辑放在 `wmllm/dataset/`。

启动入口跟**训练阶段**走，建环境与自检跟**技术栈**走，数据与报告脚本各自独立：

| 目录 | 职责 | 文件与常用入口 |
| --- | --- | --- |
| [train/](train/) | 各阶段训练启动入口（SFT/CPT 走 `torchrun`，RL 走 CCE Ray 集群，详见 [`wmllm/trainer/README.md`](../wmllm/trainer/README.md)） | `bash scripts/train/run_sft.sh`、`bash scripts/train/run_rl.sh`（预留 `run_cpt.sh`） |
| [eval/](eval/) | [统一评测入口](../wmllm/eval/README.md)，支持 YAML、多节点、收录组、单机 FineART、VQA 和 CPU 自检 | `bash scripts/eval/run_eval.sh --EVAL_CONFIG=configs/eval/base/qwen3_8_27b.yaml --dry-run` |
| [run/](run/) | 具身任务闭环执行与标准 WebSocket 策略服务启动入口（详见 [`wmllm/agent/README.md`](../wmllm/agent/README.md) 与 [`wmllm/env/README.md`](../wmllm/env/README.md)） | `bash scripts/run/run_task.sh`、`bash scripts/run/serve_agent.sh` |
| [env/](env/) | 共享环境激活、各技术栈版本锁定/离线持久化安装与 GPU/FP8 自检（统一安装至 `$WM_RUNTIME`） | `source scripts/env/wm_env.sh`、`setup_swift_env.sh`、`setup_areal_env.sh`、`setup_mujoco_env.sh`、`setup_robotwin_env.sh`、`check_*.py` |
| [data/](data/) | 按 SFT 配方预处理数据、运行 FineART 批处理、下载数据与模型 | `python scripts/data/prepare_sft.py --TRAIN_CONFIG=<yaml>`、`bash scripts/data/build_fineart_fast_batch.sh`、`bash scripts/data/hf_download.sh` |
| [reports/](reports/) | 旧版技术调研 HTML（`docs/assets/archive/world_model_predictor_survey.html`）的资源与容量同步脚本 | `python scripts/reports/update_capacity_assets.py`、`update_predictor_plan.py` |

单独启动推理服务用 `python -m wmllm.serving --MODEL_DIR=/checkpoint --TP=4`。

## SFT 路径

`CODE_DIR` 是 wmLLM 仓库根目录，云侧使用已有的 `work_dir`，本地默认从脚本位置识别。`DATA_DIR` 是包含 `processed/`、`HoneyDataV2/` 的数据根目录，默认值 `../../data` 相对于代码根目录解析。训练和预处理都支持环境变量或 `--CODE_DIR=/path/to/wmLLM --DATA_DIR=/path/to/data`，命令行优先。

| 路径 | 默认位置或来源 | 云侧覆盖 |
| --- | --- | --- |
| 运行环境根目录 | 相对仓库的 `../../wm_runtime` | `WM_RUNTIME` |
| 基座模型 | YAML 的 `model`，现有配方在 `../../models/` 下选模型 | `MODEL_DIR` 指到具体模型 |
| 训练输出 | 正式配方的 `${WM_RUNTIME}/outputs/<实验名>` | `SAVE_DIR` |
| 共享预处理数据 | `${DATA_DIR}/processed/llm_wm/sft_arrow` | `prepared_data_dir` |
| HF 数据集缓存 | 以所选 YAML 的 `ENV.HF_DATASETS_CACHE` 为准 | `HF_DATASETS_CACHE` |
| Python 环境、Swift 源码 | 环境位于 `${WM_RUNTIME}/envs/`，源码按 profile 在仓库同级选取（标准布局） | `WM_VENV`、`SWIFT_DIR` |

`DATA_DIR`、`WM_RUNTIME` 的相对值以 `CODE_DIR` 为基准。云侧可直接传绝对路径。旧布局也可通过 `WM_AG_DATA` 指定包含 `data/`、`models/`、`wm_runtime/` 的父目录。编译临时缓存默认在节点本地的 `/tmp`。

## 训练间隔

YAML 中的 `logging_interval`、`eval_interval`、`save_interval` 以优化步为单位，分别控制记录指标、验证和保存的频率。Megatron 的 `eval_iters` 表示每次验证运行的全局 batch 数。例如 `eval_interval: 100`、`eval_iters: 5` 表示每训练 100 步验证一次，每次验证 5 个全局 batch。调整全局 batch 或验证样本数后，应相应调整 `eval_iters`。

## 准备 SFT 数据

在仓库根目录用训练环境的 Python 执行。脚本读取同一份训练 YAML，按其中的 train、validation 和采样设置生成 Arrow。每行保存对话 `messages` 和图片路径或字节 `images`。这一步只准备数据。

```bash
python scripts/data/prepare_sft.py --TRAIN_CONFIG=configs/training/sft/fast_action/v1_qwen3_5_9b_fp8_fineart_honey_vqa.yaml
```

| 设置 | 含义 |
| --- | --- |
| `--TRAIN_CONFIG` | 必填。选择 SFT 配方，数据源路径在 YAML 的 `datasets.train` 和 `datasets.validation` 中。 |
| `dataset_num_proc` | 每个全量数据源的构建进程数，可用 `--DATASET_NUM_PROC=8` 覆盖。按输入分片并行，有样本数上限的 split 使用单进程。 |
| `ENV.prepared_data_dir` | 共享产物父目录，默认 `${DATA_DIR}/processed/llm_wm/sft_arrow`。训练和预处理使用同一路径。 |
| `ENV.rebuild_dataset` | 默认 `false`，复用匹配且已完成的快照，缺失时构建。`true` 要求重建。 |

条目省略 `split` 时默认读 `train`，包括 validation 段中的条目。数据集父目录按 train、validation 或 test 子目录或标准分片文件名读取。直接指定某个 split 目录、单文件或未切分目录时，读取其中全部匹配的数据文件。两份 Qwen3.5-9B FineART/Honey 配方从 `fineart_fast/test/validation.jsonl` 读取固定的 1,920 条验证样本。使用 `split: test` 的配方通过 `test/index.json` 读取原有独立测试分片。

每个数据源完成后打印 `Ready: train/<数据集标识>, <行数> rows`。新建快照可以在 `<prepared_data_dir>/<数据源>/<split>/<指纹>/` 下打开，目录包含 Arrow 分片和 `dataset_info.json`。随后用同一配方运行 `bash scripts/train/run_sft.sh --TRAIN_CONFIG=<配方路径>`。

这些 Arrow 保存模型编码前的数据。换模型时可以复用语义和图片格式兼容的快照，训练时使用目标模型的 tokenizer、对话模板和视觉处理器。CPT 的输入组织和监督目标需要由预训练配方定义。

### 接续已生成的 Arrow 分片

如果样本已全部生成，耗时集中在从 `0.0.0.incomplete` 发布到 `0.0.0`，若原任务已退出、构建锁已释放、暂存文件仍在，可以接续。运行中的 HF 构建器退出时可能自动删除暂存目录，请保留正在发布的任务。选择同一个任务的暂存目录，目录中须已有完整的 `dataset_info.json` 和全部分片。

```bash
python scripts/data/prepare_sft.py resume /实际缓存路径/generator/实际指纹/0.0.0.incomplete --workers 8
```

`--workers` 控制同时比对或复制的分片数，默认 4。脚本逐字节比对已有目标分片，补齐缺失或不同的分片，最后发布清单；中途停止后可重跑同一条命令。结果写入同级 `0.0.0/`。暂存目录和已注册的共享快照路径需保留。对于仍在生成样本且尚无完整清单的任务，目前只支持复用已完成的整个数据源。
