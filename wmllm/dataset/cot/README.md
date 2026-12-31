# wmllm/dataset/cot/ · 动作 CoT 标注与审核管线

从命令行、YAML 配方或操作台 UI 启动同一条管线，经过 **自动初标封存 → 独立物理与空间复核 → 人工显式裁决 → 训练导出** 四步，将多视角机器人轨迹转为逐动作 CoT 训练数据，记录动作前状态、运动过程、物理因果、结果确认与证据帧引用。

## 1. 一张图看懂软件架构与执行脉络

**五个阶段如何衔接** · 默认的 `--stage audit` 一次完成初标和复核。`replay` 是离线复验支线，不影响人工裁决。

```text
  多源轨迹与视频 (Parquet / Lance / LeRobot v2.1)
    │
    ▼  [1 annotate]  1 Hz 整集规划 ──► 按单元并发初标 (每单元最多 4 个动作)
    │                规则校验 ──► 分级返修 ──► 可选自检 ──────────► sealed/ (只读封存)
    │
    ▼  [2 audit]     先看图再读初稿 ──► 核对物理事实 ──► 100% 单元空间复核
    │                抽 10% 动作盲评 (两稿有差异时交换顺序) ──────► handoff.json (待裁决)
    │
    ├─► [replay]     用原始视频与缓存响应离线复验封存结果 (零模型调用)
    │
    ▼  [3 verdict]   人工核验建议稿与争议帧 (manual_frames) ──────► receipt.json (批准回执)
    │
    ▼  [4 export]    复验批准回执 / 封存指纹 / 训练许可 ──────────► cot_actions.jsonl
                                                                    summary.json (published: true)
```

**从入口到六层架构** · 箭头表示调用方向。`episode.py` 分别调度初标和复核，两个子包互不依赖。

```text
[用户入口层]             配方 CLI            操作台 UI                   单步 CLI
                tools.data.native_pipeline  apps/console    python -m wmllm.dataset.cot.episode
                            │                    │                           │
                            └──────┬─────────────┘                           │
                                   ▼                                         ▼
[顶层编排层]          pipeline.py (多步配方调度) ──────────► episode.py (五阶段调度与批次账本)
                                                                             │
                                   ┌─────────────────────────────────────────┤
                                   ▼                                         ▼
                ┌─────────────────────────────────────┐   ┌─────────────────────────────────────┐
[业务执行层]    │ annotate/   初标与返修              │   │ audit/      独立复核与发布          │
                │ planner     规划整集动作            │   │ facts       盲观察 / 核对 / 补帧    │
                │ windows     划分与拼接时间窗        │   │ spatial     逐单元定点空间复核      │
                │ units       共享边界并发初标        │   │ blind       匿名盲评与顺序互换      │
                │ repair      分级返修与轻量自检      │   │ release     封存 / 裁决 / 导出      │
                │ compiler    编译逐动作记录          │   │ projection  前向任务隔离未来信息    │
                └──────────────────┬──────────────────┘   └──────────────────┬──────────────────┘
                                   └────────────────────┬────────────────────┘
                                                        ▼
                ┌───────────────────────────────────────────────────────────────────────────────┐
[取证与规则层]  │ ingest/      多源读取 / MP4 顺序解码与帧缓存 / 风险采样 / 离散工具轨迹        │
                │              多视角原图拼接 / 局部放大                                        │
                │ validation/  帧引用 / 夹爪语义 / 运动方向与静止状态 / 物理因果与时间可见性    │
                ├───────────────────────────────────────▼───────────────────────────────────────┤
[核心底座层]    │ core/        contracts  数据契约                   request_size  输入量估算   │
                │              scheduling 批量并发 (8 至 24 路)      budget        额度控制     │
                ├───────────────────────────────────────▼───────────────────────────────────────┤
[模型通信层]    │ wmllm/agent/backends/  长驻 codex app-server (单轮无工具 / 内存传图)          │
                │                        Gemini / 兼容 OpenAI 协议的 HTTP 视觉服务              │
                └───────────────────────────────────────────────────────────────────────────────┘
```

| 层级 | 入口或目录 | 职责 |
| --- | --- | --- |
| 用户入口层 | [episode](episode.py)、[native_pipeline](../../../tools/data/native_pipeline.py)、[apps/console](../../../apps/console/) | 选择单个阶段、运行配方或在操作台提交任务。 |
| 顶层编排层 | [pipeline.py](pipeline.py)、[episode.py](episode.py) | 按配方顺序执行各阶段，记录每集状态和批次用量。 |
| 业务执行层 | [annotate/](annotate/)、[audit/](audit/) | 初标生成逐动作记录，复核给出建议稿，人工批准后才能导出。 |
| 取证与规则层 | [ingest/](ingest/)、[validation/](validation/) | 从轨迹和视频提取证据，核验描述与当时可见的信息是否一致。 |
| 核心底座层 | [core/](core/) | 统一数据格式，估算请求大小，分配并发名额与额度。 |
| 模型通信层 | [wmllm/agent/backends/](../../agent/backends/) | 向模型发送图文，校验返回格式并报告用量。 |

在仓库根目录用 `production-py311` 校验架构无环 · `PYTHONPATH=. python -m pytest tests/test_cot_architecture_dag.py -q`

## 2. 标准使用流程（按脉络三步走）

示例处理 FineART 前 10 集，所用解释器支持 Parquet 和 Lance。登录 Codex 后，在仓库根目录的同一终端依次执行，每次 `--out` 都指定新目录。

### 第一步 · 一键初标与全量独立复核（`audit`）

```bash
PY=../../wm_runtime/envs/sample-inspect-py311/bin/python
"$PY" -B -m wmllm.dataset.cot.episode \
  --stage audit --source fineart --limit 10 \
  --model gpt-6.3-astra --effort medium \
  --allow-models --allow-transport-reconnects \
  --concurrency-profile batch --model-self-check \
  --author cot_author --reviewer cot_reviewer \
  --out work/cot_batches/fineart_b01
```

- 只做初标封存时，改用 `--stage annotate` 并去掉 `--reviewer cot_reviewer`。
- `--author` 与 `--reviewer` 必须是不同身份。

### 第二、三步 · 本地人工裁决与训练导出（`verdict` → `export`，零模型调用）

原复核员须在**每集复核开始后 24 小时内**完成裁决。

- 在批次的 `summary.json` 中找到状态为 `awaiting_verdict` 的各集目录，核对 `review/proposal.json` 与 `review/blind.json`。
- 若 `review/facts.json` 或 `review/proposal_facts.json` 的 `manual_frames` 非空，须逐帧核验，并在 `--note` 中写明处置依据。

```bash
# 2. 整批核验通过后，采纳复核建议稿。保留初标稿可改用 --adopt sealed
"$PY" -B -m wmllm.dataset.cot.episode --stage verdict \
  --resume-from work/cot_batches/fineart_b01 \
  --reviewer cot_reviewer --verdict approved --adopt proposal \
  --note "核验通过，采纳独立复核建议稿" \
  --out work/cot_batches/fineart_b01_verdict

# 3. 从裁决批次读取回执，导出已批准的动作
"$PY" -B -m wmllm.dataset.cot.episode --stage export \
  --resume-from work/cot_batches/fineart_b01_verdict \
  --out work/cot_batches/fineart_b01_export
```

每集的 `receipt.json` 与 `handoff.json` 在同一目录。正式训练数据写入 `work/cot_batches/fineart_b01_export/cot_actions.jsonl`。

### 可选 · 中断续跑或改用 YAML 配方

**断点续跑** · 保留第一步的其他参数，将最后一行 `--out` 替换为以下两行。

```bash
  --resume-from work/cot_batches/fineart_b01 \
  --out work/cot_batches/fineart_b01_resume
```

续跑复用已解码帧和有效响应，只为未命中缓存的请求调用模型。裁决时将 `--resume-from` 改为 `work/cot_batches/fineart_b01_resume`。

**YAML 配方** · 配方 CLI 与操作台共用 `wmllm.dataset.cot.pipeline.run`。将以下内容保存为 `audit.yaml`。步骤参数去掉 `--`，连字符改为下划线。

```yaml
steps:
  - id: fineart_b01
    op: episode
    stage: audit
    source: fineart
    limit: 10
    model: gpt-6.3-astra
    effort: medium
    allow_transport_reconnects: true
    concurrency_profile: batch
    tiered_repair: true
    model_self_check: true
    sampling_profile: balanced
    author: cot_author
    reviewer: cot_reviewer
```

用含 PyYAML 的解释器预览配方，不调用模型。第二条命令用 `--allow-models` 授权执行。后续裁决时将 `--resume-from` 指向 `runs/audit/fineart_b01/`。

```bash
RECIPE_PY=../../wm_runtime/envs/production-py311/bin/python
"$RECIPE_PY" -m tools.data.native_pipeline --recipe audit.yaml --preview
"$RECIPE_PY" -m tools.data.native_pipeline --recipe audit.yaml --out runs/audit --allow-models
```

## 3. 核心优化机制与参数配置表（按架构层级索引）

| 所属层级 | 优化机制 | 核心收益与工作原理 | 对应参数与默认值 |
| --- | --- | --- | --- |
| **模型通信层** | **长驻服务与无工具单次调用** | 复用 `codex app-server`，内存传图，省去逐次启动和写临时图的开销。每次请求使用空工具集，不提供命令和子代理工具，免去工具审批并省下内置编程指令占用的输入额度。响应按 JSON Schema 严格校验。 | `--model gpt-6.3-astra` 默认用 `single_call`。`--server-max-calls 6` 表示每个通道默认每 6 次调用轮换进程。加 `--allow-transport-reconnects` 允许自动重连。 |
| **核心底座层** | **自适应并发与三级调度** | 批量模式最多同时处理 80 集（初标最多 80 集，复核最多 20 集），每集最多并行初标 16 个单元。按预计输入 token 数分为轻量（`<16k`）、普通和大型（`>=48k`），大型请求用满 1/4 名额后，短请求优先补位。 | 默认一次处理一集、一个单元。加 `--concurrency-profile batch` 后，全批共享 8 个请求名额，满载且连续成功时逐步增至 24 个。 |
| **核心底座层** | **额度熔断与断点复用** | 按 token 总量和加权额度控制开销。余额不足时停发新请求，保留断点，已发请求继续结算。`responses/` 按请求摘要缓存有效响应，命中后免重复计费。 | `--max-total-tokens`、`--max-weighted-credits` 默认不限，`--resume-from` 指定原批次。 |
| **业务执行层** | **分级返修与轻量自检** | 硬错误必须修正，常规返修最多 4 轮。夹爪开度按标定值修正。单臂小幅垂直反向运动先用 `low` 档修单个字段，引入新问题则撤销整轮修改。精简自检用 `low` 档根据转折点等运动数据筛查提示，存疑再复查图文。 | `--tiered-repair` 默认开启。模型自检默认关闭，正式批次建议加 `--model-self-check`。加 `--compact-self-check` 可直接开启精简自检。 |
| **业务执行层** | **规划缩窗与交换盲评** | 规划输入超过目标时先缩小 1 Hz 概览拼图，再按需缩短时间窗。初标与复核保留原分辨率。全量复核后每集匿名抽评 10% 的动作，至少 1 个。两稿有差异时交换顺序再评，分歧时加评第三票。 | 默认 `--plan-target-tokens 60000`、`--plan-max-tokens 80000`、`--blind-sample-rate 0.10`。加 `--blind-all-changes` 补评全部改动项。 |
| **取证与规则层** | **顺序解码与风险采样** | MP4 取帧时间点排序去重，每批顺序解码最多 128 点。`frames/` 缓存图像，`media/` 保存像素 SHA-256 供校验。按动作风险补采历史帧。 | 默认 `--sampling-profile balanced`，改为 `full` 可提高采样密度。加 `--protect-bimanual` 在双臂靠近时补采。 |

**调优提示**

- **调并发** · 小批调试可在 `batch` 下加 `--slots 4`。超时或重连时对应级别的并发上限减半，限流时总上限减半，连续成功后逐步恢复。在 `progress.json` 查看排队、并发和用量。
- **控用量** · 后端无法给出用量上界时按估算值预留，已发请求结算后可能超限。
- **换模型** · Gemini 使用 `--model gemini-4-neon`。接入兼容 OpenAI 协议的 HTTP 视觉服务时指定 `--model`、`--api-base` 和 `--api-key`。

## 4. 支持数据源与选集参数

每批只选一个来源。用 `--source` 指定内置数据源（[configs/data/cot/motion.yaml](../../../configs/data/cot/motion.yaml)）或 [LeRobot v2.1 数据源](lerobot_v21.py)，也可用 `--episodes-jsonl` 传入外部索引。
`--data-dir` 指定数据根目录，`--episodes 1 3 5` 按集号筛选，`--limit 10` 限制集数。

| `--source` | 数据与视角 |
| --- | --- |
| `fineart` | 通过 URDF 正运动学计算末端位置，按毫米标定值将夹爪开度分为五档。 |
| `hy_umi` | 按 Lance 分片读取轨迹。 |
| `bridge` | 仅使用固定视角。 |
| `droid_success`、`droid_failure` | 分别读取成功与失败轨迹。 |
| `robocasa_atomic`、`robocasa_composite` | 单独记录移动底盘位姿，随底盘移动的外部相机会自动从静态参照中排除。 |
| `ri_droid`、`ri_rh20t`、`vifailback`、`vifailback_right` | LeRobot v2.1 数据，`--data-dir` 指向含 `meta/`、`data/` 和 `videos/` 的目录。 |
