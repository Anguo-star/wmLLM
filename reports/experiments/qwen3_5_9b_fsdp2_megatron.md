# Qwen3.5-9B 训练与评测实测

2026-12-11，单机四张 H800 80 GB。测试使用完整 Qwen3.5-9B、FineART 和 HoneyVQA 图文输入、权重 0.3 的 num_loss。同机其余 GPU 有其他作业。

## 纯训练吞吐

固定 40 条真实图文样本（32 条 FineART 和 8 条 HoneyVQA）循环三次。每条样本的 SHA-256 在进入模型前按去 padding 的 token 序列计算，各组逐步匹配。全局 batch 8，micro batch 1。每组完成 15 步后，取第 6–15 步的 114,588 个有效输入 token 计时，包含图像预处理、训练、逐步日志与输入指纹计算。保存和评测在计时窗外。

| 后端和精度 | 四卡并行 | 秒/步 | 有效 token/s | 样本/s | 训练器上报显存峰值 GiB |
|---|---|---:|---:|---:|---:|
| FSDP2 BF16 | DP4，累积 2 次 | 1.82 | 6,298 | 4.40 | 67.40 |
| Megatron BF16 | TP2、PP2，累积 8 次 | 3.28 | 3,498 | 2.44 | 49.15 |
| Megatron FP8 hybrid/delayed | TP2、PP2，累积 8 次 | 3.79 | 3,023 | 2.11 | 52.47 |

Megatron 测速关闭 MTP。两组各自前后两个五步窗口平均耗时为 FSDP2 1.75 / 1.89 秒、Megatron FP8 3.78 / 3.80 秒。FSDP2 此次的 causal_conv1d 走 PyTorch 回退路径。当前云侧 Megatron 配方为 TP1、PP2，六节点全局 batch 192 时的数据并行度、流水线利用率和通信量均有变化。

## 训练中评测

[9B FSDP2 配方](../../configs/training/sft/qwen3_5_9b_fsdp2_bf16_fineart_honey_vqa_num_loss.yaml) 使用 SGLang 完成 7 步优化更新。测试设置全局 batch 4，每两步评测和保存。

| 检查项 | 结果 |
|---|---|
| 生成式评测 | 第 0、2、4、6、7 步各完成一次，每次 5 道真实题、4 项指标 |
| 恢复训练 | 第 2、4、6 步评测后均完成下一步优化更新 |
| 验证 loss | 第 2、4、6、7 步均为有限值 |
| 保存 | 四次各写出 4 个模型分片、4 个优化器分片及可推理的 HF 权重，最终按配置保留两份，本次为第 2 和第 7 步 |
| 权重回读 | 每次抽查第一层 input_layernorm 权重，HF 与原生分片逐元素相等，相邻检查点的哈希均不同，Adam 步号分别为 2、4、6、7 |
| 评测耗时 | 四次从验证 loss 写入到生成分数写入为 229、217、227、256 秒，包含保存、HF 导出、训推切换与打分；五次 SGLang 就绪耗时 44–56 秒 |

本次训练采用 FSDP2 原生分片和 FP32 HF 导出，单份完整检查点占用约 141 GiB。五题测试用于验证流程。正式评测的总耗时需要用全量题目测量。

## 正式评测口径

[云侧配方](../../configs/training/sft/qwen3_5_9b_fp8_fineart_honey_vqa_shuffle_eval_num_loss.yaml) 默认启用在线 SwanLab、训练前评测，并跟随验证间隔每 100 步进行一轮生成评测。正式数据目录为 `${DATA_DIR}/vqa_benchmarks`。本地逐文件校验 SHA-256，与目录下 sources.json 的固定版本一致。

| SwanLab 指标 | 数据 | 每轮题数 | 计分 |
|---|---|---:|---|
| eval/vqa_mmmu | MMMU validation | 900 | lmms-eval 的 MMMU validation 任务汇总 |
| eval/vqa_erqa | ERQA test | 400 | 用任务自带解析器提取答案，计算正确率 |
| eval/vqa_cv_bench_2d | CV-Bench 2D | 1,438 | ADE20K 633 题、COCO 805 题分别算正确率，再等权平均 |
| eval/vqa_cv_bench_3d | CV-Bench 3D | 1,200 | Omni3D 正确率 |

用本机 lmms-eval 的真实任务加载器打开正式目录，得到 MMMU 900、ERQA 400、CV-Bench 2,638，每轮合计 3,938 题。按训练步记录 0–1 的正确率，评测目录的 summary.json 保存分数和分母，predictions.jsonl 保存逐题结果。[评测入口](../../wmllm/eval/vqa_benchmarks.py) 使用 lmms-eval 0.7.4，全量生成，关闭 bootstrap 置信区间估计。eval_iters 控制单独的验证 loss。

本地分别使用 Swift FSDP2 和 Megatron 的真实 SwanLab 回调，写入第 2 步真实评测分数，并从 SwanLab 0.10.6 离线归档读回四个指标名。云侧上传需要作业成功完成评测并连接 SwanLab。

## 采样覆盖

本次正式配置 FineART 训练集有 24,142,115 个动作窗口、145 个任务。以 seed 42、全局 batch 192、FineART/Honey 权重 80/20 回放一轮完整索引，任务的最大覆盖间隔为 97,488 个混合样本位置，以 508 步为覆盖上界。独立验证面板共 1,920 个样本、690 条轨迹，覆盖 138 个任务，每个任务 13–14 个样本。其余 7 个任务各仅有一条训练轨迹。

## 断点续训与 vLLM

首次从第 2 步原生分片恢复，两个逻辑节点都进入 vLLM 启动阶段。rank 0 实测向 CPU 卸载 26.29 GiB，耗时 15.2 秒。另一作业随后占用四张测试卡每卡约 69 GiB，两侧 vLLM 启动时分别只剩 8.94、9.70 GiB，启动失败。复测已串行排在 Megatron BF16 之后，等待显卡归还。

## 适用范围

真实 9B 的 Megatron FP8 初次按 TP1、PP2、全局 batch 4、四卡运行，训练前 SGLang 评测完成，第二步显存不足。这次运行不提供稳定吞吐。云上六节点的通信、显存和速度需要在实际集群验收。[35B 配方已有的实测范围](qwen4_sft_throughput.md) 包括缩小版 MoE 的训练和保存；完整 35B 的训练、推理与恢复仍待验证。
