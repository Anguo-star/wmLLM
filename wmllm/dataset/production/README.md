# 可恢复的数据生产

真实记录和新执行的仿真结果进入 `wm_sample_v1`；实体、时间、动作与分支证据分别核对。缺失物体或未知场景不产生真机等价反事实，真实动作窗口仍可保留。当前没有支持“自动认定真机复刻已通过”的路径。

## 运行

在仓库根目录，使用独立的数据环境。MuJoCo 继续通过现有隔离子环境运行，数据环境无需安装 MuJoCo 或训练框架。

```bash
export WM_RUNTIME=/path/to/wm_runtime
"$WM_RUNTIME/bin/uv" venv --python 3.11 "$WM_RUNTIME/envs/production-py311"
"$WM_RUNTIME/bin/uv" pip install --python "$WM_RUNTIME/envs/production-py311/bin/python" \
  --cache-dir /tmp/wmllm-production-uv --link-mode copy \
  -r environments/data-production/requirements.txt

"$WM_RUNTIME/envs/production-py311/bin/python" -m tools.data.produce_dataset \
  --config configs/data/production/fineart_pilot.yaml --out "$WM_RUNTIME/outputs/production/pilot" --plan
"$WM_RUNTIME/envs/production-py311/bin/python" -m tools.data.produce_dataset \
  --config configs/data/production/fineart_pilot.yaml --out "$WM_RUNTIME/outputs/production/pilot"
```

再次运行相同命令即恢复。首次运行会冻结生产代码和协议到 `code/<revision>/`，保存解析后的配置；恢复继续使用该快照，工作区后续修改不会改变正在生产的批次。要采用新代码、输入或依赖版本时另开输出目录；已完成文件内容被改动或截断时保留旧产物并重做对应任务。每个来源配置明确数量、划分和参数，运行期间不要修改源数据。候选行的格式、边界或媒体错误单独隔离，不阻断其后的合法候选；无效全局配置仍立即报错。

首批配方包含 12 条 FineART 轨迹各两个窗口、12 个新仿真布局，以及一条不同本体、15 Hz、三相机 DROID 的适配检查。历史 Fast 已见数据由候选流程排除，已发布 CoT 也从首批选择中排除。额外 `reserved_layouts` 将旧仿真训练/验证布局整体保留，按实际几何而非 seed 排重。

## 产物

- `jobs.sqlite3`：状态、有限重试和事件；单个协调器以文件锁互斥。
- `specs/`、`logs/`、`attempts/`、`jobs/`：每个作业的固定输入、日志、不可变输出和已核验结果指针；发布不需要重命名非空目录。
- `current_release.json`：最后完整发布目录的指针。
- `releases/<版本>/records.jsonl`：统一记录；每条都有来源、分区、证据、覆盖与审核状态。
- `sft_candidates.jsonl`：训练分区的待审对话；`evaluation_candidates.jsonl`、`sealed_candidates.jsonl` 和 `review_only_candidates.jsonl` 分别保存验证/测试、封存及未划分记录，不能混入训练。
- `sft_train.jsonl`：只有明确独立审核批准、内容摘要绑定且属于训练分区的样本；初次生产默认为空。
- `review.html`：展示真实/仿真、前后视角和实际输入输出；封存样本不出现在预览中。最多展示 250 条，完整记录仍在 JSONL。
- `quarantine.jsonl`、`summary.json`：同源跨分区、重复 ID、无法投影等问题及真实计数。

仿真原始产物保存在作业的 `native/`：成功和错误动作、实际 EE 回放末态、四视角结果、`fork_v1` 状态摘要以及可选 A/F/B/R/C 续跑证据。不能把技能接口的末态替代 EE 控制实际末态。恢复失败仍保留比较证据，不能作为成功动作模仿。

FineART 通过视频实际 PTS 取帧，核对完整 episode 的状态/视频时钟，按原状态做 FK。动作编码最多四步，检查整个窗口的平移、旋转和滑块插值误差及量化后往返误差；若原窗口无法压入误差预算，缩短明确记录的监督时长，仍达不到要求就隔离。编码重建误差不是真机控制误差。

## 审核后导出

审核 JSONL 每行包含 `record_id`、`record_digest`、`reviewer_id`、`verdict` 和 `evidence_refs`。`record_digest` 从审阅记录的 `extensions.audit_record_digest` 读取，指向不可变作业中的原记录；修改观测或标签后旧审核失效。作者与复核者不能相同。身份字段不能单独证明审核会话独立，审核者仍须实际核对证据。

```bash
"$WM_RUNTIME/envs/production-py311/bin/python" -m tools.data.produce_dataset \
  --out "$WM_RUNTIME/outputs/production/pilot" --publish-only --reviews reviewed.jsonl
```

前向提示词只投影任务、当前状态、当前图像及需要的候选动作；事后比较才附后图。原始归档、未来状态、错误分支名和审核结果不整体拼入提示词。SLOW 的公开计划为规则生成的命令摘要，并非真实操作者或模型的思考记录；Sim 版预测使用实际执行末态作监督。语义质量仍需复核。当前仅限制回答字符数，未宣称完成特定基模的多模态 token 预算验收。

## 扩展数据源

`robot_window` 复用 `configs/real2sim/profiles.json` 中的读取与本体配置；FineART 可产生核验后的 EEF 标签，其他机型当前保守导出状态/画面比较，不猜测未验证的动作语义。没有可解码视频时明确隔离，不补造相机或关节。

`normalized` 接收其他格式适配器产生的统一 JSONL，通过字节偏移分片，默认每作业 256 条，媒体必须位于声明的 `asset_root`。带证据链、loss mask 或工具多轮语义的数据需要相应来源适配器；当前通用导入会拒绝无法迁移的证据引用和预置审批，避免无声丢字段。Parquet、Lance、HDF5、NPZ、打包数组和工具对话不能仅凭扩展名互换语义。

作业并发有界、每个进程独立、失败有限重试、单条失败不损坏其他作业；大规模生产按来源分片扩展 `sources`，保持本体和动力学隔离。本版本覆盖已识别的边界，不能声称穷尽所有数据和所有真实物理情况。

退出码：完整完成为 0；配置/调用错误为 2；存在隔离或失败作业、仅完成部分发布为 3。部分发布保留成功产物，调度器应同时读取 `run.json` 与 `quarantine.jsonl`。
