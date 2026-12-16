# Qwen3.5-9B 实验迭代

2026-12-15 · [SwanLab 项目](https://swanlab.cn/@ag666/wmLLM) · [日志与评测路径](#日志与评测路径) · [各版改动](#各版改动) · [训练日志](training_log.jsonl)

## 实验总对比表

每个正式评测断点占一行。新版本在表尾追加，已有断点补齐同一行。版本名链接训练配置，实验 ID 链接 SwanLab。“—”表示该项无可比记录，0/10 表示实际跑完 10 局且没有成功。

| 版本 | 步数 | SwanLab | 验证 loss | 验证 num_loss | MMMU / ERQA / CV 2D / 3D (%) | 放杯子 | 有效动作轮数 |
|---|---:|---|---:|---:|---|---:|---:|
| 原始 9B | 0 | [rgqkqn5u](https://swanlab.cn/@ag666/wmLLM/runs/rgqkqn5u) | — | — | 47.33 / 46.75 / 82.19 / 92.42 | 0/10 | 390/416 |
| nanoAstra | 发布权重 | — | — | — | — | 3/10 | 335/335 |
| [V1 CE](../../../configs/training/sft/fast_action/v1_qwen3_5_9b_fp8_fineart_honey_vqa.yaml) | 3000 | [mzaa1v1a](https://swanlab.cn/@ag666/wmLLM/runs/mzaa1v1a) | 0.5703 | — | — | 0/10 | 329/450 |
| [V1 数字损失](../../../configs/training/sft/fast_action/v1_qwen3_5_9b_fp8_fineart_honey_vqa_num_loss.yaml) | 3000 | [a8odljub](https://swanlab.cn/@ag666/wmLLM/runs/a8odljub) | 0.8925 | 0.8544 | — | 0/10 | 84/450 |
| [V2 分层](../../../configs/training/sft/fast_action/v2_qwen3_5_9b_fsdp2_bf16_fineart_honey_vqa_num_loss.yaml) | 1000 | [rgqkqn5u](https://swanlab.cn/@ag666/wmLLM/runs/rgqkqn5u) | 0.7732 | 0.8711 | 56.11 / 43.50 / 74.16 / 87.92 | 0/10 | 326/450 |
| [V2 分层](../../../configs/training/sft/fast_action/v2_qwen3_5_9b_fsdp2_bf16_fineart_honey_vqa_num_loss.yaml) | 1600 | [rgqkqn5u](https://swanlab.cn/@ag666/wmLLM/runs/rgqkqn5u) | 0.7407 | 0.8133 | 55.33 / 42.00 / 72.63 / 82.92 | 0/10 | 172/450 |
| [V3 语义](../../../configs/training/sft/fast_action/v3_qwen3_5_9b_fsdp2_bf16_fineart_semantic_honey_vqa_num_loss.yaml) | 1000 | [ottc24z2](https://swanlab.cn/@ag666/wmLLM/runs/ottc24z2) | 0.9275 | 1.1883 | 55.33 / 41.50 / 76.40 / 90.92 | 0/10 | 450/450 |
| [V3 语义](../../../configs/training/sft/fast_action/v3_qwen3_5_9b_fsdp2_bf16_fineart_semantic_honey_vqa_num_loss.yaml) | 2000 | [ottc24z2](https://swanlab.cn/@ag666/wmLLM/runs/ottc24z2) | 0.8901 | 1.1260 | 54.78 / 46.00 / 74.58 / 88.58 | 0/10 | 450/450 |
| [V3 语义](../../../configs/training/sft/fast_action/v3_qwen3_5_9b_fsdp2_bf16_fineart_semantic_honey_vqa_num_loss.yaml) | 3000 | [ottc24z2](https://swanlab.cn/@ag666/wmLLM/runs/ottc24z2) | 0.8774 | 1.1031 | 55.00 / 44.75 / 75.31 / 89.25 | 0/10 | 450/450 |
| [V4 闭环](../../../configs/training/sft/fast_action/v4_qwen3_5_9b_fsdp2_bf16_fineart_closed_loop_honey_vqa_num_loss.yaml) | 1000 | [bu6oesgu](https://swanlab.cn/@ag666/wmLLM/runs/bu6oesgu) | 0.9920 | 1.2878 | 53.89 / 43.25 / 75.89 / 88.75 | 0/10 | 450/450 |
| [V4 闭环](../../../configs/training/sft/fast_action/v4_qwen3_5_9b_fsdp2_bf16_fineart_closed_loop_honey_vqa_num_loss.yaml) | 2000 | [bu6oesgu](https://swanlab.cn/@ag666/wmLLM/runs/bu6oesgu) | 0.9559 | 1.2216 | 54.56 / 46.50 / 79.98 / 90.25 | — | — |
| [V5 纠错](../../../configs/training/sft/fast_action/v5_qwen3_5_9b_fsdp2_bf16_fineart_recovery_honey_vqa_num_loss.yaml) | 1000 | [6tzbnsvh](https://swanlab.cn/@ag666/wmLLM/runs/6tzbnsvh) | 1.0016 | 1.3015 | 55.44 / 44.50 / 78.25 / 87.75 | 0/10 | 450/450 |
| [V5 纠错](../../../configs/training/sft/fast_action/v5_qwen3_5_9b_fsdp2_bf16_fineart_recovery_honey_vqa_num_loss.yaml) | 2000 | [6tzbnsvh](https://swanlab.cn/@ag666/wmLLM/runs/6tzbnsvh) | 0.9667 | 1.2369 | 54.67 / 48.00 / 79.12 / 90.67 | 0/10 | 450/450 |
| [V6 朝前](../../../configs/training/sft/fast_action/v6_qwen3_5_9b_fsdp2_bf16_fineart_arm_frame_honey_vqa_num_loss.yaml) | 100 | [aq4cgkwg](https://swanlab.cn/@ag666/wmLLM/runs/aq4cgkwg) | 1.1100 | 1.4987 | — | — | — |
| [V6 朝前](../../../configs/training/sft/fast_action/v6_qwen3_5_9b_fsdp2_bf16_fineart_arm_frame_honey_vqa_num_loss.yaml) | 1000 | [aq4cgkwg](https://swanlab.cn/@ag666/wmLLM/runs/aq4cgkwg) | 1.0148 | 1.3328 | 57.56 / 44.75 / 78.67 / 90.92 | 0/10 | 450/450 |
| [V7 LoRA](../../../configs/training/sft/fast_action/v7_qwen3_5_9b_lora_bf16_fineart_hy_umi_honey_vqa_num_loss.yaml) | 800 | 本地 TensorBoard | 1.0451 | 1.3788 | — | 0/10 | 450/450 |
| [V7 LoRA](../../../configs/training/sft/fast_action/v7_qwen3_5_9b_lora_bf16_fineart_hy_umi_honey_vqa_num_loss.yaml) | 1000 | 本地 TensorBoard | 1.0427 | 1.3724 | 55.78 / 47.50 / 81.38 / 92.58 | 0/10 | 450/450 |
| [V7 全量](../../../configs/training/sft/fast_action/v7_qwen3_5_9b_fsdp2_bf16_fineart_hy_umi_honey_vqa_num_loss.yaml) | 1000 | [7ysykvaw](https://swanlab.cn/@ag666/wmLLM/runs/7ysykvaw) | 1.0197 | 1.3381 | 55.11 / 43.75 / 74.75 / 89.08 | 0/10 | 450/450 |
| [V7 全量](../../../configs/training/sft/fast_action/v7_qwen3_5_9b_fsdp2_bf16_fineart_hy_umi_honey_vqa_num_loss.yaml) | 2000 | [7ysykvaw](https://swanlab.cn/@ag666/wmLLM/runs/7ysykvaw) | 0.9850 | 1.2740 | 54.22 / 47.00 / 73.53 / 91.58 | 0/10 | 450/450 |
| [V7 全量](../../../configs/training/sft/fast_action/v7_qwen3_5_9b_fsdp2_bf16_fineart_hy_umi_honey_vqa_num_loss.yaml) | 3000 | [7ysykvaw](https://swanlab.cn/@ag666/wmLLM/runs/7ysykvaw) | 0.9736 | 1.2458 | 56.67 / 45.25 / 76.27 / 91.25 | 0/10 | 450/450 |
| [V8 动作分段](../../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 待训 | — | — | — | — | — | — |

- **评测口径**　VQA 依次为 MMMU 900 题、ERQA 400 题、CV-Bench 2D 1,438 题、3D 1,200 题。原始 9B 取 V2 主 run 第 0 步。放杯子采用 nanoAstra 原版 paused 流程、三视角、种子 100000–100009，每局上限 45 轮。有效动作表示解析通过且有动作，执行是否成功另计。
- **协议复核**　用 nanoAstra `5a99fb7` 的 `parse_reply` 和 `parse_steps` 核验 V1–V7 共 16 个断点、7,200 轮原始回复。V1、V2 部分回复使用旧版增量 `grip`，V3–V7 的 5,400 轮均通过解析。离线贪心诊断和闭环采样分开报告。
- **可比范围**　损失函数、样本与验证划分随版本变化。V5、V6 和 V7 使用同一份固定验证数据，V5 有 30 条与训练轨迹重复。V4 第 2,000 步只有训练侧评测。V5 和 V6 已按权重路径核对训练版本。V7 的本机连通性测试不计入正式成绩。

## 日志与评测路径

训练根目录以各配置的 `output_dir` 为准。文件名新增的 `vN_` 前缀仅用于排序，原输出目录、实验名和断点路径保持不变。以下依次是根目录下的训练子目录，以及 `logs/swanlab/` 下的目录。训练指标查 `<训练子目录>/logging.jsonl`，VQA 成绩和逐题回复查 `<训练子目录>/benchmarks/step-<步数>/{summary.json,predictions.jsonl}`。控制台日志在 `logs/console/node-*-*.log`。

- **V1 CE**　`v4-20261209-151733` · `v4-20261209-151733/run-20261209_151928-mzaa1v1a`
- **V1 数字损失**　`v1-20261209-143134` · `v1-20261209-143134/run-20261209_143333-a8odljub`
- **V2 分层**　`v7-20261212-165956` · `run-20261212_122938-rgqkqn5u`、`run-20261212_165451-rgqkqn5u`、`run-20261212_170203-rgqkqn5u`
- **V3 语义**　`v0-20261213-113652` · `run-20261213_113828-ottc24z2`
- **V4 闭环**　`v0-20261214-090517` · `run-20261214_090706-bu6oesgu`
- **V5 纠错**　`v1-20261214-170517` · `run-20261214_170735-6tzbnsvh`
- **V6 朝前**　`v0-20261215-101255` · `run-20261215_101521-aq4cgkwg`
- **V7 LoRA**　`v0-20261215-051001` · 本地 TensorBoard，未接入 SwanLab。第 1,000 步保存后，SGLang 休眠服务与训练显存配置冲突。隔离子进程配置后在原四卡补评全部 3,938 题，结果见 `benchmarks/step-1000/`，未回填训练日志。
- **V7 全量**　`v0-20261215-163120` · `run-20261215_163310-7ysykvaw`

V2 续训沿用同一实验 ID，0–300 步记录在 `v4-20261212-122751`，400–1,600 步记录在 `v7-20261212-165956`。目录前缀是 Swift 启动序号。新增实验按 `swanlab_run_id`、目录时间和评测的 checkpoint 路径核对归属。

闭环报告在 `$WM_RUNTIME/eval/runs/`。各目录的 `comparison.md` 可查数字，`review.html` 可看原图、回复和执行过程。

- 基线至 V3 使用 `qwen3_5_9b_semantic_3000_20261213/`。V2 另有 `qwen3_5_9b_step1600_20261213/`。
- V4 与 V5 使用 `qwen3_5_9b_recovery_1000_2000_20261215/` 的原版流程，权重清单为 `checkpoint.json`。标定后结果单列在 `calibrated.html`。V4 的指令对照见 `qwen3_5_9b_closed_loop_1000_20261214/`。
- V5、V6 第 1,000 步的对照在 `qwen3_5_9b_arm_frame_1000_20261215/`。首轮方向见 `first_turn.json`，逐轮距离见 `approach.json`，坐标旋转对照见 `rotation_pairs.json`。
- V7 与 V6 的对照在 `qwen3_5_9b_hy_umi_1000_20261215/`。HY-UMI 抽样结果见 `hy.json`，有无历史动作的对照见 `subgroups.json`。数据处理审计保存在 `$DATA_DIR/processed/llm_wm/hy_umi/audit/`。[本地 LoRA 测速](qwen3_5_9b_fsdp2_megatron.md#v7-本地-lora-测速) 单列。
- V7 加训对照和 V8 数据验收在 `qwen3_5_9b_v7_3000_v8_events_20261216/comparison.md`。之前的动作拆解在 `qwen3_5_9b_action_horizon_1000_2000_20261215/diagnosis.md`。

## 各版改动

- **V1 · 初版 Fast**　比较普通交叉熵和加权数字损失。前 1,000 步仅见到当时 143 类中的 4 类，回复偏向甜味剂任务。两个断点各 450 轮，含无效指令的分别有 121、366 轮。
- **V2 · 分层 Fast**　按任务分层、全局打乱 Honey、随机丢弃外部视角。隔离验证的 1,920 条覆盖 138 类。第 1,600 步有 150 轮空动作。1,480 条验证标签用夹爪增量 `grip`，评测用绝对开度 `gripper`。
- **V3 · 语义动作**　按双臂运动切分最长 45 帧的示范，统一提示、厘米位移和绝对开度。四视角首步误差 16.21 → 15.95 → 14.94 mm。第 3,000 步首轮典型平移 23.66 mm，后续仅 1.37 mm，另发现执行器累积漂移。
- **V4 · 闭环适配**　过滤微动，同步平移基座与双手，加入只读历史。第 2–5 轮典型平移从 V3 同一步数的 1.36 增至 10.43 mm。6 局连续 45 轮写回位，112/450 轮仅操作夹爪。
- **V5 · 起手与进度纠错**　优先子任务起手，剔除回位目标，增加指令改写和历史纠错。反复回位从 6 局降到 0 局。杯子在右侧的 7 局，首轮右手前移次数从 1 降到 0。基座标定改善跟踪，仍未完成任务。
- **V6 · 单臂朝前**　60 万条覆盖 145 类。保留一半旧坐标，另两组让左、右基座分别朝 +x。按关节序列剔除重复轨迹。相近起姿且朝前的右手窗口从 0 增到 8,083 条，再约束开度只剩 91 条。
- **V7 · 混合示范**　FineART、HY-UMI、Honey 按样本取 60%、20%、20%。新增 15 万条 HY 训练示范，独立验证 1,920 条。纠正开合方向，剔除快速开合起点与重复三视图。无历史且双手朝前张开 366 条。全量第 1,000 步在 HY-UMI 上有改善，放杯子仍为 0/10。
- **V8 · 动作分段**　按夹爪变化保留接近、开合和后续移动，每段 1–4 步。`fineart_events` 36 万条，`hy_umi_events` 13 万条。原采样权重、基座和验证集不变。明确拿杯或放杯的 HY-UMI 任务中，双爪张开且同一手移动至少 40 mm 后发低开度目标的样本从 1 增至 112，仍缺朝前双手抓杯和杯垫放置示范。

## V7 数据筛选对照

**全量第 1,000 步**　HY-UMI 独立验证抽取 192 个任务各一条，V6 到 V7 的首步平均误差从 15.65 降至 13.01 mm。FineART 固定 138 条从 15.87 变为 15.92 mm。放杯子整轮执行通过从 392 增至 417 轮，但首轮双臂同时移动从 4 增至 8 局，最近距离中位数从 163.4 增至 195.8 mm，进入 100 mm 内从 4 局降至 1 局。

**LoRA 对照**　从第 800 步到第 1,000 步，整轮执行通过从 234 增至 272 轮，仍为 0/10。第 1,000 步比全量少通过 145 轮，HY-UMI 首步误差高 1.84 mm，四项 VQA 更高。100 组图文交叉中，LoRA 首轮双臂同时移动 0 次，全量 85 次。两种配方对同一输入的动作选择差别很大，暂用 LoRA 检查格式和明显退化。

**训测差异**　75 万条机器人数据的动作规则、图片顺序和占位符检查通过。299,851 条使用与评测同名同序的三视角。训练只有第 1、2 轮，上一轮反馈没有失败或跳过。评测最长 45 轮，全量和 LoRA 第 1,000 步分别有 33、172 个输入包含这类反馈。无历史、双手朝前且张开的窗口按未舍入状态有 366 条，按模型可见的舍入数值严格筛选有 337 条。

**输入对照**　全量在同一组 10 个初态贪心预测，去掉全景坐标线及配套说明后，首轮预计靠近量中位数从 −22.6 变为 +13.6 mm。倒序重复方向一致。仅隐藏夹爪指令开度未见稳定改善。未执行动作，不能推断成功率。详见报告目录的 `input_controls.json`、`replicate.json`。

**训练规模**　[nanoAstra 论文](https://arxiv.org/html/2611.29338v1)的四源机器人训练集约 1,490 万条，另有 155 万条 Honey，训练一轮，平均每步约 188 条原始样本。V7 第 1,000 步共 19.2 万个样本位，其中机器人约 15.36 万。动作分段长度不同，不能按样本量比例直接换算所需步数。

**实际训练**　两组使用相同的 9B 基座、种子 42、长度 8,192 和全局 batch 192。CPU 回放前 4 步，768 条样本的顺序、输入、标签和图像张量一致。第 1,000 步各处理 192,000 条样本，学习率进度不同。

- 本地 LoRA 使用 rank 32、alpha 64，峰值学习率 1e-4，预热 50 步，余弦衰减到第 1,000 步。每 200 步保存和验证。
- 云侧全量沿用 V6 的计划，峰值学习率 1e-5，预热 100 步，余弦衰减到第 3,000 步。每 100 步验证，每 1,000 步保存。

本地和云侧 LoRA 共用[同一份 YAML](../../../configs/training/sft/fast_action/v7_qwen3_5_9b_lora_bf16_fineart_hy_umi_honey_vqa_num_loss.yaml)。单卡 batch 2，本地四卡累积 24 次，六节点各八卡累积 2 次。默认记录 TensorBoard，云侧可传 `LOG_BACKEND=swanlab`。两端都在第 1,000 步做完整 VQA，保留 5 个断点。

六节点各八卡时，全量单卡 batch 1，梯度累积 4 次。若另跑一次全量训练以对齐 LoRA 的预热和衰减进度，可用以下参数。

```bash
--MAX_STEPS=1000 --WARMUP_STEPS=50 --EVAL_INTERVAL=200 --SAVE_INTERVAL=200 --SAVE_TOTAL_LIMIT=5 \
--BENCHMARK_ENABLED=true --BENCHMARK_INTERVAL=1000 --VAL_BEFORE_TRAIN=false
```

**延长训练**　全量第 2,000、3,000 步分别有 438、424 轮指令全部执行通过。两轮评测均为 0/10。首轮换指令的 100 组预测仍无一次在参考点 100 mm 内合爪。3,000 步在 60 个固定状态中有 46 次最大单步平移不足 5 mm，移除上一轮对话和回执后降到 13 次，近处合爪仍只有 1 次。

**下一步**　V8 先跑云侧全参，500 步看靠近和合爪，1,000 步同种子复测。若仍无法抓起，单列仿真适配和失败恢复对照，按任务族、物体和布局留出测试，零样本表只记录未使用 RoboTwin 示范的模型。

## V5 失效位置和 V6 对照

- **能读懂指令，动作方向仍易错。** 固定 40 个 Place 输入，首轮回位从 33 次降到 0 次。将 10 条指令与 10 组三视角交叉，V5 两个断点分别有 90、70 次主要用手与杯子同侧，按指令净位移会让同侧手更近的只有 38、25 次。原版最近距离中位数 203、219 mm，nanoAstra 为 56 mm。
- **训练分布。** V5 不带历史的 392,660 条中，同组合三视角 98,021 条，双手同时朝前且张开为 0 条。V6 只改变坐标表达，无法把面对面双臂改成并排。按起点相差小于 15 cm、指尖方向 x 分量大于 0.9 筛选，V6 右手有 8,083 条，再要求开度大于 0.8 就只有 91 条。
- **验证口径。** V5 编号隔离仍有 15 个验证编号与训练关节序列完全相同，涉及 30/1,920 条。V6 从训练计划删除跨集合和训练内的重复编号共 456 个。固定验证保留一对内部重复。首轮姿态覆盖和去重同时变化，不能把差异全部归因于坐标。
- **V6 第 1,000 步**　与 V5 的第 1,000 步相比，首轮实际靠近超过 10 mm 从 2/10 增至 6/10，最近距离中位数从 203.2 降到 163.4 mm。4 局进入初始抓取点 100 mm 内，随后都退远超过 100 mm，最终 0/10。450 轮均有有效动作，392 轮执行全部通过。
- **V6 标定诊断**　恢复 ALOHA 基座标定后，执行通过样本的跟踪误差中位数从 20.19 降至 5.33 mm，但整轮执行通过数降至 328/450。4 局接近后仍退远，成功数仍为 0/10。
- **坐标对照**　固定 94 条无历史样本，旋转坐标后将预测转回原坐标。前后预测差从 8.38 降至 5.90 mm，旋转后与示范的误差从 17.67 变为 17.88 mm。V7 混入 HY-UMI 后，重点看能否在靠近后继续完成抓取。

## 闭环适配 · 1000 步

对照均为两版的第 1000 步。先区分起手误判和后续坚持错误目标。

| 检查 | Semantic | 闭环适配 | 发现 |
|---|---:|---:|---|
| 闭环版验证首步误差，44 条带示范 | 14.81 mm | 11.17 mm | 有正确历史时平均误差降低 |
| 同批中 94 条无历史 | 16.99 mm | 17.46 mm | 起手未见改善 |
| 放杯子首轮误选回位，原始 Place 指令 | 0/40 | 33/40 | 固定图像、状态和其余措辞，单换成 Put 后两版均为 0/40 |
| 只把上轮进度改成回位，下一轮也写回位 | 10/10 | 10/10 | 两版均受错误文字影响 |

动词对照将 4 条指令与 10 个初态交叉配对，贪心解码仅检查进度文字。原版仿真保留原始指令和采样参数，恢复基座标定后仍为 0/10。**不能把改写指令后的文字改善当作成功率。**

闭环版训练共 33,333 条回位相关目标，其中 32,444 条完全匹配 `Return to Home Position`。带历史样本中 98.43% 上下轮进度相同。纠错版替换 97,427 条历史进度，同文占比降到 47.16%。复测时保留原始指令与同一批种子，分别看回位、仅操作夹爪和成功局数。多项数据调整同时生效，独立贡献仍需消融。

## Semantic · 3000 步排查

固定同一权重和 10 个初态，每组 450 轮。首轮输入相同，解码有随机性。仅当前轮组同时去掉历史与执行反馈，轮次重置为 1。

| 设置 | 后续典型平移 | 跟踪误差 | 双手均退至桌沿外 | 整轮执行通过 | 成功 |
|---|---:|---:|---:|---:|---:|
| nanoAstra 原版流程 | 1.37 mm | 17.56 mm | 161 | 373 | 0/10 |
| 仅当前轮 | 18.84 mm | 16.11 mm | 220 | 271 | 0/10 |
| 仅恢复基座标定 | 1.09 mm | 3.03 mm | 5 | 397 | 0/10 |
| 标定与仅当前轮 | 19.23 mm | 3.60 mm | 96 | 250 | 0/10 |

- **基座标定缺失会放大执行偏差。** nanoAstra 的临时目录丢失了 RoboTwin 识别标定所用的 `aloha-agilex` 字样。固定 2000 步模型的同一串回复重放 44 轮，[恢复标定](../../../wmllm/eval/README.md)后跟踪误差从 18.13 降至 1.63 mm。
- **清空历史能放大动作，也让执行失败增多。** 相同 138 条 FineART 输入下，去掉低位相机使首步误差增加 0.14 mm，平移坐标原点增加 1.77 mm。下一版优先检验多轮动作和坐标泛化，保留 9B 与原损失设置，方便对比。

## 验证范围

**V8 流程验收**　4 卡 9B 全参，批量 16，训练 6 步。第 3、6 步保存并换权，8 个 HF 分片的哈希均变化。训练前及两次换权各用 5 题验证流程。六节点通过启动参数检查，尚未实训。两源共 493,840 条记录从数值轨迹重算动作一致。详细记录见同一评测目录的 `smoke.json` 和 `mix.json`。

**云侧 Semantic**　FineART、Honey 和验证集统一并发预取。六节点完成 3000 步，普通训练步平均 9.59 秒，含保存与评测平均 11.28 秒。30 轮验证 loss 从 1.0278 降至 0.8774，三轮 VQA 各 3938 题。

**闭环适配**　修复旧版 Arrow 丢失 `loss: false` 的问题，614 条历史验证样本仅监督当前回答。本机八卡 9B 完成 3 次换权。云侧六节点普通训练步平均 8.24 秒，1000 步完成 3938 题 VQA 并恢复训练。

**纠错版数据**　全量核对 1,808,422 个图像引用，按轨迹编号隔离。完整序列复核见上文。独立回放 4096 条训练与 1920 条验证窗口。Swift 实际编码训练前 1920 条和全部验证，最长分别为 4437 和 4571 tokens，历史与数字掩码通过。

**纠错版验收**　本机 8 张 H800 完成 9B 全参训练 9 步，批量 32。第 3、6、9 步验证、保存、换权，含训练前评测共 4 轮，每轮 5 题仅验流程。普通步取批次含分发平均 0.30 秒，占步时 6.35%。32 / 64 路含解码、模板和标签核验各约 28.9 / 30.2 条每秒，不同片段单次测量，保留 32 路。详见 `$WM_RUNTIME/eval/runs/qwen3_5_9b_recovery_20261214/comparison.md`。

**V6 训练验收**　四卡 9B 去重前实训 9 步，三次保存、换权和恢复通过。去重后 60 万条记录、1,808,107 个图像引用通过检查，另跑 3 步训练和 3 轮验证。云侧六节点第 1,000 步完成验证、保存和 3,938 题 VQA 后恢复训练。

**V4 / V5 步时**　同机四卡，历史闭环版 `f639afa` 为 3.69 秒/步，纠错版为 3.73 秒/步。云端六节点第 21–95 步为 9.29 和 14.51 秒/步，单机未复现差距。

**验证分片**　云端第 100 步验证耗时从 68 秒增至 916 秒。两版原先每卡都编码 1,920 条。改用 Swift 延迟编码，Accelerate 先分配索引。48 路 CPU 回放每路 40 条，输入和标签逐条一致。四卡实训完成两轮全量验证，云端耗时待复测。

**闭环口径**　使用 nanoAstra `place_empty_cup`、paused、三视角、种子 100000–100009，每局最多 45 轮。原始 9B 为 0/10，nanoAstra 权重为 3/10。有效动作要求解析通过且有手臂动作。典型平移取每轮最大单步单臂位移的中位数。跟踪误差取整轮执行通过且有下一帧的活动臂实际位移与指令位移之差的模长中位数。单任务结果不能代表整个 RoboTwin，现有对照也不足以判定数字损失或模型容量的独立作用。

**复核**　[训练日志](training_log.jsonl) · [训练后端测速](qwen3_5_9b_fsdp2_megatron.md) · [数据构造](../../../tools/data/README.md#v6-单臂朝前的坐标增强)。`$DATA_DIR/processed/llm_wm/` 下的 `fineart_fast`、`fineart_semantic`、`fineart_closed_loop`、`fineart_recovery`、`fineart_arm_frame`、`hy_umi` 各有 `实验记录.md`。在 `$WM_RUNTIME/eval/runs/` 下查 `qwen3_5_9b_semantic_3000_20261213` 与 `qwen3_5_9b_closed_loop_1000_20261214` 的 `comparison.md` 及 `review.html`。
