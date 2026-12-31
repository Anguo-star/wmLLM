# 真机 CoT 的全局动作切分

用 [FineART 十集配方](../configs/data/cot/recipes/fineart_global10.yaml) 重放 EP133 至 EP142。在 wmLLM 根目录运行。配方显式允许历史集，适用于同一视频的对照实验。生产领取新任务时请去掉 `include_historical`，并按数据集设置 `sources`、`source` 和集号。

```bash
python -m tools.data.native_pipeline --recipe configs/data/cot/recipes/fineart_global10.yaml --preview
python -m tools.data.native_pipeline --recipe configs/data/cot/recipes/fineart_global10.yaml --allow-models --out work/fineart_global10
```

第一条命令只检查配方。第二条会实际调用模型，需要已配置的模型后端、可读取的原始数据和一个新输出目录。示例使用 GPT-6.3-Astra medium，按集并发，同一集中的动作按时间顺序标注。

## 每一步读写什么

1. `motion` 从真机状态轨迹中提取运动线索、静止区间和候选边界，输出 `motion/fineart/episodes.jsonl`。保留原有的直接运动学切分入口，可作为对照。
2. `plan` 读取任务、整集稀疏多视角图、夹爪和轨迹变化，按已发生的操作划分动作。长片分窗后在重叠区拼接。强制检查每个活动区间的起止、空洞与重叠，再由全频轨迹检查同一只手过度合并的抓放。物体清单、首次可见帧、全局概述和动作说明只写入 `planning_audit.jsonl`。下游仅沿用边界，重新计算运动学、选帧和确认时刻。它不为机器人制定未来操作计划。
3. `synthesize` 读取 `plan/fineart/frames.jsonl` 生成候选。开启 `complete_plan` 后禁用条数和每集动作数限制，核对计划中每集的每个动作、证据时刻和非动作区间。最后一帧是观测端点，长度为 N 的序列覆盖 N−1 个采样间隔。若第 0 帧没有有效视角而第 1 帧可见，缺失区间单列为 `unobservable_opening`。

[配置文件](../configs/data/cot/motion.yaml) 中的 `planning` 控制概览采样、分窗和全局校验，`evidence_sampling` 控制逐动作取证。当前默认每秒约一次概览，每 0.4 秒提供一次运动测量，超过 180 秒时分窗，单个动作自适应选择 2 到 6 个中间帧。仍需按本体提供运动学、单位和视角配置。

## 检查输出

- `cot/progress.jsonl` 记录逐条处理状态和用量。计划中动作数量见 `plan/summary.json` 的 `planned_semantic_segments`。
- `cot/cot_actions.jsonl` 保存初标候选。只有覆盖所有计划动作并通过证据和时间检查，完整模式才报告成功。
- `cot/causal_audit.jsonl` 记录逐动作检查。硬错误进入 `cot/quarantine.jsonl`，软告警进入 `cot/needs_human_review.jsonl`。后者只在有告警时生成。
- 此配方采用 `2A` 与 `audit_only`。同一模型调用能看到动作过程及结果，无法单凭时刻校验排除动作前状态的语义泄漏。需要严格隔离时可单独评测 `2C`。这份配方不执行独立复核或发布。

## 中断后复用回答

`complete_plan` 下的 `single_call` 生成器会在收到结构化回答时写入 `cot/responses/`。超时会记录到隔离清单，已写入的回答可以在新目录中恢复。指向可信的上次输出目录，沿用原计划。

```bash
python -m wmllm.dataset.cot.synthesis \
  --packets work/fineart_global10/plan/fineart/frames.jsonl --source fineart \
  --model 'gpt 6.3 astra medium' --invocation-mode single_call \
  --strategy 2A --gate-mode audit_only --frame-packing separate \
  --complete-plan --workers 10 --allow-transport-reconnects --request-timeout-s 540 --server-max-calls 6 \
  --resume-from work/fineart_global10/cot --out work/fineart_global10_retry --allow-models
```

十集配方对每个持久化 Codex 生成进程设置 `server_max_calls` 为 6。达到次数后在下一次调用前重建进程，动作历史由标注器保留。默认值 0 关闭这一选项，单次复用缓存不消耗配额。

程序根据模型配置、输入图像、提示、历史记忆和输出结构匹配回答，再次执行校验。修补前序缺口可能改变后续记忆，这部分会重新请求。复用的回答有 `replayed` 标记，总量统计保留其原始 token 数。估算新增消耗时应排除这些复用项，并另计没有返回完整用量的请求。
