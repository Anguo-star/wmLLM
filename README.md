# wmLLM

以同一个 LLM 在统一的语言输出空间中生成动作，并预测候选动作执行后的世界状态。

## LLM 统一操控方案

**[方案 HTML](reports/nanoastra_fineart_semantic_world_model_roadmap.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/nanoastra_fineart_semantic_world_model_roadmap.html)**

这条研究线统一在上述 HTML 更新，只保留方案主图、快慢思考路线、来源数据清单、数据构造和 prompt 输入输出示例。主图已内嵌，HTML 可单文件离线阅读；环境和验证记录单独保存，具体执行按需逐项安排。

当前以 nanoAstra 方法为基线，保留快思考执行、慢思考预测与真实反馈的方向。FineART FAST 动作数据已完成按事件采样和七组批处理。训练入口从校验通过的分组索引加载样本，并以单独一组用于验证。

- [快慢思考与 nanoAstra 借鉴](reports/nanoastra_fineart_semantic_world_model_roadmap.html#design)
- [FineART 数据构造与几何适配](reports/nanoastra_fineart_semantic_world_model_roadmap.html#data-plan)
- [来源数据与官方链接](reports/nanoastra_fineart_semantic_world_model_roadmap.html#datasets)
- [Prompt 输入输出与真实尝试历史](reports/nanoastra_fineart_semantic_world_model_roadmap.html#examples)
- [阶段性技术研判：状态预测/精细动作边界、Harness 与自有数据飞轮](reports/fineart_state_action_gap_and_data_flywheel.html) · [在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/fineart_state_action_gap_and_data_flywheel.html)：记录 FineART 上 GPT 能力边界实测、决策点漂移、MotorMind / Vesta / nanoAstra / Neso-RL 对照与混合造数分工。
- [机器可读接口草案与真实样例](configs/fineart_fast_v0/)：profile、输出 schema、控制/审阅 prompt 和构造配方；尚未批量标注或实机执行。
- [已完成一条 FAST 约束试制](configs/fineart_fast_v0/example.json)：真实四视角、示教历史与 6×14 动作，Swift 模板编码及数值还原通过。
- [FineART 批处理入口](scripts/build_fineart_fast_batch.sh) · [运行方式与代码结构](tools/data/README.md#fineart-数据处理管线) · [固定机器人配置](configs/robots/fineart_trossen_v1.json)
- 已核对官方 FK、独立 URDF 链和真实帧投影。95 条完整目标样本通过数值回读与 Swift 编码。[几何验证记录](reports/experiments/fineart_geometry_check.json) · [跨任务验证结果](reports/experiments/fineart_fast_jsonl_validation.json) · [真实单行示例](configs/fineart_fast_v3/example.jsonl)
- [环境与云侧启动](environments/swift/CLOUD_STARTUP.md)

原 Markdown 方案与数据清单仅保留历史链接入口，不再维护第二份方案正文。通用 WorldModel / JEPA / Predictor 调研仍由独立的 `index.html` 维护。

### FineART FAST Dataset

训练和推理共用的 Dataset 位于仓库根目录的 [`dataset/`](dataset/)。离线采样、导出和校验见 [FineART 数据处理管线](tools/data/README.md#fineart-数据处理管线)。

从仓库根目录加载一个或多个分组的 `fast/index.json`：

```python
from dataset import FineARTFastDataset

dataset = FineARTFastDataset.from_indexes("/批次目录/fast/index.json", position_unit="cm")
training_row = dataset[0]
inference_row = dataset.inference_input(0)
```

复现 nanoAstra 的 FAST ACT 时，可给 `from_indexes()` 或 `from_jsonl()` 传入 `require_progress=True`，只加载有非空 `progress` 文本的样本。默认值为 `False`，保留全部样本。

FineART v3 的原始位置、平移和夹爪增量用 mm，旋转用度。`position_unit="cm"` 在读取时转换末端和基座坐标、`move` 标签及提示词，夹爪仍用 mm，旋转仍用度。省略 `position_unit` 时使用源单位。启用 `require_progress=True` 时，system prompt 明确要求输出当前子任务文本。

Dataset 从索引加载已校验的 JSONL，取样时生成 nanoAstra 风格的 `messages + images`。训练样本包含 system、user 和 assistant 动作标签，推理输入由同一套渲染生成。已有单个 JSONL 时用 `from_jsonl()`。初次加载会构建 Arrow 缓存，可用 `cache_dir` 指定位置。挂载前缀变化时，用 `map_path` 映射索引里的 JSONL 路径和样本里的图片路径。

[`render_fast_user`](dataset/fineart_fast.py) 支持传入回合编号和真实反馈。后续可通过 `user_renderer` 接入历史构建。

## 本地训练环境

- [持久化 uv 环境、源码 Swift 启动与 FineART 数据处理计划](environments/swift/README.md)：支持当前 FAST SFT 路线，环境放在 `dataset/ag_data/wm_runtime/`。
- 首次构建：`bash scripts/setup_swift_env.sh`；新容器挂载后：`source scripts/wm_env.sh`。
- 本地环境检查用 `bash scripts/run_train.sh --startup-check`，训练用 `bash scripts/run_train.sh --MODEL_DIR=... --SAVE_DIR=...`。
- 云任务把 `run_shell_script` 设置为 `scripts/run_train.sh`。默认 trainer 为 `fineart`，可通过 `--TRAINER` 选择。[启动说明](environments/swift/CLOUD_STARTUP.md)
- 下面的数据容量描述是历史核验记录；本地下载完成量以实际文件与 episode 审计为准。

## 独立的 WorldModel / Predictor 技术调研

[index.html](index.html) 是另一份独立的中文技术调研报告，包含通用世界模型设计、数据目录、训练配方与 Predictor 专项探索。它与上面的 LLM 统一操控方案分别维护。

以下为该调研的历史记录。

2026-11-26 新版 Predictor 方案已写入 HTML：目录收录按监督适配、采用证据和可用性判断，区分默认训练、增量、专项与评测。新增 Gen-HumanEgo、EgoMimic、HoloAssist、HD-EPIC、Open-HumanWAM-50K，并保存 10 组采用证据与选型决定。

- 默认 S1：Gen-HumanEgo 35%、EgoDex 15%、DROID 20%、Bridge 10%、EPIC 5%、SSv2 5%、LIBERO 5%、RoboCasa 5%。按有效单视角时序窗口采样。
- S2：真实机器人 60%、人类交互 20%、受控仿真 15%、操作语义 5%；历史分支生成后单独替换配额。
- 通用视频、图文/编辑和导航默认不占首轮主训练配额，分别做增量或专项。HD-EPIC 保留独立评测。
- `tools/data/predictor_plan.json` 是待验证训练配置；`reports/predictor-data-review.json` 记录采用证据。**本轮未执行训练。**
- Gen-HumanEgo 的完整远端范围为 **62,035,012,405,416 bytes / 44,636 文件**。用户表示已下载，但未提供本地目录，本轮没有将远端容量冒充本地容量。
- Open-HumanWAM 全库查询触发 429，改为完成全部分规模索引的核验：**1,538,777,125 bytes / 10 文件**。发布仍在上传，这不是 50K 小时视频的精确容量。
- 下方“首批”是既有容量选择口径，与新版默认训练来源和采样概率分开。

截至 2026-11-26 已完成本轮可访问范围的容量核验，**未读取或保存训练文件正文**。本轮查询文件树、发布清单、DOI 登记和 HTTP 响应头。

| 核验结果 | 项目与范围 |
| --- | --- |
| 27 项逐文件容量 | 16 项已选文件 + 11 项完整指定范围；每项保留范围、版本、逐文件字节和证据 |
| 首批精确选择 | **13 项、2,631 个文件、1,653,563,899,540 bytes（1.653564 TB）** |
| 扩展精确选择 | Human-1M 完整批次、Kinetics-700 train、OXE 三个 train 子集；另计 903,193,743,103 bytes |
| SCAND | 官方 DataCite 登记 v5.2 的 284 个容量值合计 **344,324,920,157 bytes**；没有路径映射，不充当下载清单 |
| Panda-70M | 官方 2M 索引 ZIP **114,255,340 bytes**；索引与源视频容量分开 |
| HowTo100M | 已核对作者公布的预处理视频约 **12 TB**（原文 12Tb）；账号申请入口有效，旧公开索引链接 404，精确清单需授权 |
| 无法读取官方精确清单 | **Ego4D、Ego-Exo4D**：官方清单返回 403，需已获授权的 AWS 凭据 |
| 尚未生成 | 自建仿真没有现成文件，生成后统计；不当作已核验的零字节 |

EPIC 已按原规划 100 GB 配额选择 67 个完整 train 视频及标注，全部 68 个文件的 HEAD 长度与发布清单一致。SSv2 的 HEAD 返回 403，但流式 GET 响应头可读：只取 Content-Range 总长后关闭响应，不读取正文，三个发布文件共 19,450,115,851 bytes。

Human-1M 只核验一个完整 `data/meta/videos` 批次，不能称为整个 100K 小时数据的容量；Molmo2-Cap 只覆盖该标注仓库。RxR 完整 train pose traces、配套标注和 Matterport3D Habitat 场景包共 31,882,527,315 bytes / 158,937 文件，作为扩展范围单列。场景包的训练划分和内容使用许可仍须遵守发布方要求。

| 路径 | 用途 |
| --- | --- |
| `tools/data/` | 数据来源、子集配置和元数据核验器 |
| `tools/data/datasets.lock.json` | 固定 HF commit、EPIC 标注版本、明确的发布范围与子集规则 |
| `reports/data-capacity/capacity_report.json` | 内置于 HTML 的汇总报告，可再次导入 |
| `reports/data-capacity/manifest.json`、`files.csv` | 已选文件清单与精确容量 |
| `reports/data-capacity/inventories/` | 完整指定范围文件树；压缩文件只含元数据 |
| `reports/data-capacity/evidence/` | 响应头、DOI 登记容量、来源核对与访问结果 |
| `scripts/update_capacity_assets.py` | 从本地报告重建 HTML 容量区域和内嵌工具包 |

```bash
python -m pip install -r tools/data/requirements.txt
# 只查询元数据；全部扩展范围的文件树较大
python tools/data/wm_data.py plan --config tools/data/datasets.lock.json --all-datasets --out wm_plan
# 返回码 2 表示有条目不能直接组成下载清单；不把已核验的扩展范围视为失败

# 从本地快照同步 HTML，不访问网络
python scripts/update_predictor_plan.py
python scripts/update_capacity_assets.py
python -m pytest -q tests/
```

页面支持离线查看结果、下载完整工具包和报告、导入报告、恢复内置结果及导出目录 CSV。真实数据下载必须另外确认许可并显式使用 `download --execute`。本次未执行真实数据下载、解压或训练样本检查，也未配置 GitHub Pages。
