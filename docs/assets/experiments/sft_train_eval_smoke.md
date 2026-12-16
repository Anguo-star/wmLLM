# Qwen3.5 SFT 训练与评测验收

## 2026-12-11 FineART 验证 loss 覆盖

普通 loss 与 num_loss 配方每 100 个训练步使用同一份固定验证集。global batch 为 192，eval_iters 为 10，每轮 1,920 条样本来自 690 条轨迹。138 个任务中，126 个各有 14 条，12 个各有 13 条。训练集覆盖全部 145 个任务，训练与验证的轨迹交集为空。

原始数据中有 4 条可独立留出的轨迹，旧导出器因长轨迹的 float32 时间戳舍入而跳过。按 30 FPS 核对并重导出后，每条轨迹各保留 64 个通过动作往返和模板校验的时间窗口。完整的固定验证集在 `$DATA_DIR/processed/llm_wm/fineart_fast/test/validation.jsonl`。逐任务计数和固定样本清单在 `$WM_RUNTIME/eval/sft-smoke/20261211/fineart-validation/`。

9B 正式训练模板已逐条编码全部 1,920 条四视角样本，长度为 1,669 至 3,301 个 token，每条均有监督标签。两份配方的启动入口均传入 eval_iters=10。此次验证覆盖数据读取和编码。

其余 7 个任务在原始数据中各只有一条轨迹，目前都用于训练。要覆盖这 7 个任务的独立验证 loss，每个任务还需一条独立轨迹。

| 缺独立验证轨迹的任务 |
|---|
| Organize cables in duct |
| Pack medical supplies into shirt |
| Sort caps |
| Sort charging adapters and watches |
| Sort game pieces by color |
| Stack caps by color |
| Stack caps on shelf |

## 2026-12-10 FineART 分层采样与固定验证集

两份 9B 配方共用 FineART 的训练和验证加载器。训练在每个任务内无放回打乱样本，再按任务原有频率均匀分散到整轮。验证从同一数据池按完整 episode 留出，固定按任务轮流取样。旧 test 继续独立保留。新的留出轨迹来自旧 train，因此既有 checkpoint 可能见过其中的轨迹。从基座按新配方起训时具备完整的训练与验证隔离。Honey VQA 仍按 dialogue 全局打乱，以 20% 的权重参与训练。

| 全量检查 | 结果 |
|---|---|
| FineART 来源 | 原 train 210 个 JSONL、24,818,017 条，其中 24,142,115 条进入训练，675,902 条属于留出的完整轨迹 |
| 训练覆盖 | seed=42、global batch=192、80/20 混合，按 Swift/HF 的来源顺序回放全部 140,000 步。每个 batch 有 78–103 个 FineART 任务，中位数 89，任意连续 508 步覆盖全部 145 个任务 |
| 固定验证 | 960 条来自 7 个 group、189 个 JSONL 和 525 条轨迹。112 个任务各 7 条，22 个各 8 条。与训练集共享 episode 数为 0 |
| 单轨迹任务 | 11 个任务各只有一条已导出的轨迹，全部保留在训练 |
| 数据准备 | 沿用共享行偏移缓存，新增约 11 MiB 的 episode 索引。最终实现从 210 个 JSONL 冷建约 127 秒，逐分片匹配共享缓存，热缓存加载约 0.05 秒 |

生产配方启用 Swift 的 `strict: true`。FineART 编码错误会报出原始错误并停止，Honey 继续跳过超长对话。整轮 30,176,401 个混合位置中，同一 FineART 任务相邻两次出现的最大间隔是 97,488 个样本。跳过 Honey 只会缩短该间隔，因此在 global batch=192 时，连续 508 步的覆盖上限仍成立。覆盖步数按当前数据版本、配比和全局 batch 计算。配置或数据版本变化时需重新计算。验证样本的源 JSONL、行号、episode 和图像路径收录于 `$WM_RUNTIME/eval/sft-smoke/20261210/task-stratified/validation-samples.tsv`。

分层采样启用后，0.8B 再次完成八卡 PP=2 的 10 步 FP8 实训。短测固定 8 条验证样本，五次 loss 为 1.3220、0.9737、0.9127、0.8909、0.8847。生成评测在 0、2、4、6、8、10 步完成，每次使用五道真实题。五份 HF 和 Megatron 检查点均通过检查，相邻检查点分别有 358、350、341、314 个权重张量发生变化，五次模型和优化器卸载后均完成恢复。

普通 loss 配方另外使用正式数据源、global batch=192、4 个 dataloader worker 和 eval_iters=5 实训一轮。首次遇到一条 14,617 token 的 Honey 对话，超过 8,192 上限使全局严格模式退出。修正后复跑成功，实际训练 batch 包含 153 条 FineART、39 条 Honey，覆盖 86 个 FineART 任务。逐个检查四个 DP rank 的模型输入，合计 960 条验证样本的任务顺序与固定清单完全一致。0.8B 的验证 loss 为 **0.9238894**，五个验证 batch 合计 **293 秒**。进程退出码 0，64 项回归测试全部通过。两份 9B 配方均通过启动参数检查，跨物理节点的 9B 实训留待云作业验证。

## 原始十步基线

2026-12-10，本地 8 张 H800、Qwen3.5-0.8B、FP8 全参数 SFT，TP=1、PP=2、DP=4，global batch=8。使用真实 FineART 与 Honey 样本。每两步保存并执行验证 loss 和生成式评测，训练前另做一次生成式评测。小模型运行显式关闭 MTP，当前 Megatron 对 0.8B 的共享词嵌入与 MTP 组合在 PP=2 保存时触发断言。9B 基座配置为独立输入、输出权重。

| 验收项 | 实际结果 |
|---|---|
| 训练 | 第 1 至 10 步均有有限的训练 loss 和梯度范数，进程退出码 0 |
| 验证 loss | 第 2、4、6、8、10 步分别为 1.6366、1.3137、1.2303、1.1476、1.1866 |
| 生成式评测 | 第 0、2、4、6、8、10 步均有逐题预测及四项准确率。每轮共 5 道真实题，各取 1 道 MMMU、1 道 ERQA，另取 3 道 CV-Bench 题覆盖 ADE20K、COCO、Omni3D |
| 切回训练 | 五次 checkpoint 评测均恢复模型和优化器，其中前四次随后继续更新权重 |
| 检查点 | 五份均含 HF safetensors（473 个张量）、8 个 Megatron 分片和正确的迭代标记。SGLang 逐份加载并完成多模态生成；同一层同一权重张量在五份文件中的 SHA-256 均不同 |
| 恢复 | 从第 8 步恢复模型、优化器与调度器，在同机模拟的两个双卡节点上完成第 9、10 步、保存和评测，两个节点均以 0 退出 |

复载测试使用两套服务和一个评分进程。首轮两副本分别接到 4、1 个图像推理请求。一次双四卡续训在 GPU 4 上分配 NCCL 内存时失败，当时该卡也在运行其他任务。上述两个双卡节点组的复测避开了该卡。云作业需要共享 checkpoint 和评测数据目录，并允许节点间访问推理端口；卡上其他任务的显存占用会影响 NCCL 和推理服务启动。跨物理机网络、9B 模型显存和全量评测耗时需在对应资源上测量。

最终配置还在两个双卡节点组上使用 `--MAX_LENGTH=4096` 复测，SGLang 收到 4096。第 8 步评分结果已落盘后，运行中的启动脚本被修改，Bash 退出报错。固定脚本后从该步检查点成功恢复，完成第 9、10 步与末次评分。八卡主测试从第 0 步连续运行至第 10 步。

vLLM 另从第 6 步 checkpoint 续训至第 10 步。第 7、8、9、10 步逐步核对了训练 loss、验证 loss、HF/Megatron 保存标记、五题预测和四项评分，进程以 0 退出。训练的 `TORCHDYNAMO_DISABLE` 和 Swift 工作目录已与推理子进程隔离，避免干扰 vLLM 的 Triton 分配器和插件发现。共享推理环境固定为 vLLM 0.19.1、Transformers 5.20.0，通过 181 个包的依赖一致性检查。使用云侧共享解释器和正式 YAML 默认配置再次加载第 10 步权重，健康检查在约 212 秒时通过，五道题全部返回并完成计分。

## 早期全局 shuffle 基线

对每个数据源的整个 split 做无放回的种子排列，随后按训练配比混合两个来源。索引仅记录 JSONL 字节偏移或 Parquet 行组、行和对话位置。训练 FineART 的两个外部视角各以 0.5 概率独立丢弃，双腕始终保留。验证保留四视角。测试覆盖四种视角组合和图像占位符对齐。

| 数据源 | 分片数 | 完整索引样本数 | seed=42 的首 960 条覆盖分片 | 热缓存取首 960 个索引 |
|---|---:|---:|---:|---:|
| FineART train | 210 | 24,818,017 | 198 | 0.84 秒 |
| FineART test | 1 | 148,945 | 1 | 0.009 秒 |
| Honey train | 25,727 | 44,295,078 | 901 | 3.30 秒 |

三份索引逐分片检查了位置唯一性，完整排列逐项验证覆盖全部样本。三份共享索引有效数据合计约 698 MiB，位于两份 9B 配方使用的 `HF_DATASETS_CACHE/wm-row-index/`。缓存键使用数据根目录下的相对路径、分片顺序和修改时间，支持云端挂载前缀切换。首次建立索引需要访问来源文件；本机 FineART 首次扫描约 59 秒，Honey 全集元数据索引验证约 12 分钟。后续相同数据版本复用索引，不重写图像或训练数据。

FineART 训练首 960 条覆盖 112 种任务，验证首 960 条仅覆盖 4 种。完整扫描 148,945 条验证记录也只找到这 4 种任务，前两种占 98.92%。增加 `eval_iters` 能减少同一分布内的抽样波动；扩大任务覆盖需要补充验证来源。Honey 热缓存实际读取 16 条图文对话用时 5.50 秒，含一次启动与全局排列；Parquet 行组解压和图像读取仍有开销。表中的索引时间不含图像解码和模型预处理。

在实际数据源入口另测了一次共享存储上的等待时间。FineART 分片发现用时 2.58 秒，首条样本 0.92 秒，接下来 31 条合计 0.54 秒。Honey 分别为 39.83 秒、3.34 秒和 28.56 秒。Honey 在 25,727 个 Parquet 文件间随机读取，同一行组内的图像也需解压，延迟受共享存储缓存影响；这部分在满规模训练中值得单独观察。以上均为生成器输出记录的时间，视觉编码器计算另计。

## 八卡主测试耗时

总墙钟时间 563.4 秒。使用启动、训练日志、保存完成、服务健康检查和退出时间戳划分，卸载与恢复使用同步后的 CUDA 计时。每次生成式评测只有 5 道题。

| 阶段 | 秒 | 占比 |
|---|---:|---:|
| 六次启动推理服务至就绪 | 199.8 | 35.5% |
| 训练步与取数 | 125.5 | 22.3% |
| 启动训练、清理服务及其余等待 | 108.9 | 19.3% |
| 评分端启动、请求与汇总 | 65.0 | 11.5% |
| 五次导出 Megatron 与 HF 权重 | 48.0 | 8.5% |
| 训练状态卸载和恢复 | 8.5 | 1.5% |
| 五次验证 loss | 7.8 | 1.4% |

另在两个双卡节点组对原生 Swift 方法计时。10 个训练步合计 77.0 秒，5 次验证合计 6.8 秒，5 次保存合计 55.7 秒。rank 0 的微批取数累计 5.8 秒，已包含在训练与验证方法的耗时中。

单次 SGLang 就绪平均约 33 秒，调大 `evaluation.interval` 可直接摊薄这项固定开销。9B 正式评测每轮包含数千道题，耗时占比需要重新实测。五题 smoke 的准确率仅用于验证数据、路由和打分链路。

## 云端入口

两份生产配方均包含 `evaluation`。启用同卡评测可以传 `--BENCHMARK_ENABLED=true`，指定 `--eval_backend=sglang` 或 `--eval_backend=vllm`。SGLang 为默认。YAML 中的 `${max_length}` 引用 Swift 最终使用的值，包括训练命令行覆盖。直接设置后端原生长度可单独覆盖推理上限。推理并行度和显存参数写在所选后端的 `backend_args` 内。每节点默认一个推理副本，多个节点共同处理同一份题集。

```bash
bash scripts/train/run_sft.sh \
  --TRAIN_CONFIG=configs/training/sft/fast_action/v1_qwen3_5_9b_fp8_fineart_honey_vqa_num_loss.yaml \
  --BENCHMARK_ENABLED=true --eval_backend=sglang
```

模型、训练数据、四项指标及实际并行度以运行目录内的 `wm_launch.json`、`args.json`、`logging.jsonl` 和 `benchmarks/step-N/` 为准。另一个配方为同目录下的 `v1_qwen3_5_9b_fp8_fineart_honey_vqa.yaml`。


## 复查和复跑

共享目录 `$WM_RUNTIME/eval/sft-smoke/20261210/` 保存了八卡十步的逐步指标与预测、两节点组复载成绩、vLLM 四轮训练内评测和正式配置独立评测的真实预测，以及全量索引审计。其 `vqa/` 子目录保留本次五题的输入。正式训练应使用生产配方默认的完整题集。

以下命令在已分配的八卡作业内使用当前数据源重跑同类十步验证。将 `MODEL_DIR` 设为可访问的 Qwen3.5-0.8B 基座，将 `SAVE_DIR` 设为本次作业的共享输出目录。验证集每次取一个全局 batch。

```bash
WM_VQA_DATA_DIR="$WM_RUNTIME/eval/sft-smoke/20261210/vqa" \
bash scripts/train/run_sft.sh \
  --TRAIN_CONFIG=configs/training/sft/fast_action/v1_qwen3_5_9b_fp8_fineart_honey_vqa_num_loss.yaml \
  --MODEL_DIR="$MODEL_DIR" --SAVE_DIR="$SAVE_DIR" --model_type=qwen3_5 --template=qwen3_5 \
  --MAX_STEPS=10 --WARMUP_STEPS=0 --lr_decay_iters=10 --mtp_num_layers=0 \
  --PIPELINE_MODEL_PARALLEL_SIZE=2 --GLOBAL_BATCH_SIZE=8 --MAX_LENGTH=4096 \
  --DATASET_SAMPLES.train=128 --DATASET_SAMPLES.val=16 \
  --EVAL_INTERVAL=2 --eval_iters=1 --SAVE_INTERVAL=2 --SAVE_TOTAL_LIMIT=5 \
  --BENCHMARK_ENABLED=true --VAL_BEFORE_TRAIN=true --BENCHMARK_INTERVAL=2
```


## 代码审核路径

| 位置 | 职责 |
|---|---|
| [两份生产 YAML](../../../configs/training/sft) | 数据源、抽样、相机策略、评测间隔及两种后端的原生参数 |
| [fineart_sampling.py](../../../wmllm/dataset/fineart_sampling.py) | 按 episode 划分 FineART，生成任务分层的训练顺序和均衡的固定验证顺序 |
| [split_files.py](../../../wmllm/dataset/split_files.py) | 构建共享位置索引、按种子生成全局样本排列 |
| [fineart_fast.py](../../../wmllm/dataset/fineart_fast.py)、[honey_vqa.py](../../../wmllm/dataset/honey_vqa.py) | 分别按 JSONL 偏移和 Parquet 对话定位读取；FineART 将相机提示、占位符与图像同步裁剪 |
| [sft.py](../../../wmllm/trainer/sft.py) | 将配方和 CLI 覆盖映射到训练、验证及推理入口 |
| [train_eval_switch.py](../../../wmllm/trainer/train_eval_switch.py)、[sft_eval_callback.py](../../../wmllm/trainer/backends/swift/sft_eval_callback.py) | 通用分布式暂停/恢复与错误传播；Swift 回调绑定评测、保存和日志事件 |
| [serving.py](../../../wmllm/eval/serving.py)、[run_eval.sh](../../../scripts/eval/run_eval.sh) | 单机和多节点服务生命周期、后端原生参数与训练上下文长度、端点路由 |
| [vqa_benchmarks.py](../../../wmllm/eval/vqa_benchmarks.py) | 通过 lmms-eval 发题、计算四项指标、落盘预测和汇总 |
| [setup_vqa_eval_env.sh](../../../scripts/env/setup_vqa_eval_env.sh)、[运行环境锁](../../../environments/vqa_eval) | 从共享 wheel 仓恢复 CPU 评分环境与可选 vLLM 环境 |
| [test_sft_dataset.py](../../../tests/test_sft_dataset.py)、[test_vqa_benchmarks.py](../../../tests/test_vqa_benchmarks.py) | 覆盖采样完整性、相机一致性、后端参数及多 rank 成功/失败恢复 |
