# 独立的 WorldModel / Predictor 技术调研与历史容量核验记录

**[调研 HTML](world_model_predictor_survey.html)** · **[在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wmLLM/blob/main/reports/world_model_predictor_survey.html)**

该文档为独立维护的通用世界模型 / JEPA / Predictor 中文技术调研，包含通用世界模型设计、数据目录、训练配方与 Predictor 专项探索，与主线的 LLM 统一操控方案（[nanoastra_fineart_semantic_world_model_roadmap.html](nanoastra_fineart_semantic_world_model_roadmap.html)）分别维护。

## 历史核验记录（2026-11-26）

新版 Predictor 方案已写入 HTML：目录收录按监督适配、采用证据和可用性判断，区分默认训练、增量、专项与评测。新增 Gen-HumanEgo、EgoMimic、HoloAssist、HD-EPIC、Open-HumanWAM-50K，并保存 10 组采用证据与选型决定。

- 默认 S1：Gen-HumanEgo 35%、EgoDex 15%、DROID 20%、Bridge 10%、EPIC 5%、SSv2 5%、LIBERO 5%、RoboCasa 5%。按有效单视角时序窗口采样。
- S2：真实机器人 60%、人类交互 20%、受控仿真 15%、操作语义 5%；历史分支生成后单独替换配额。
- 通用视频、图文/编辑和导航默认不占首轮主训练配额，分别做增量或专项。HD-EPIC 保留独立评测。
- `tools/data/predictor_plan.json` 是待验证训练配置；`reports/predictor-data-review.json` 记录采用证据。**本轮未执行训练。**
- Gen-HumanEgo 的完整远端范围为 **62,035,012,405,416 bytes / 44,636 文件**。
- Open-HumanWAM 全库查询触发 429，改为完成全部分规模索引的核验：**1,538,777,125 bytes / 10 文件**。

| 核验结果 | 项目与范围 |
| --- | --- |
| 27 项逐文件容量 | 16 项已选文件 + 11 项完整指定范围；每项保留范围、版本、逐文件字节和证据 |
| 首批精确选择 | **13 项、2,631 个文件、1,653,563,899,540 bytes（1.653564 TB）** |
| 扩展精确选择 | Human-1M 完整批次、Kinetics-700 train、OXE 三个 train 子集；另计 903,193,743,103 bytes |
| SCAND | 官方 DataCite 登记 v5.2 的 284 个容量值合计 **344,324,920,157 bytes**；无路径映射 |
| Panda-70M | 官方 2M 索引 ZIP **114,255,340 bytes**；索引与源视频容量分开 |
| HowTo100M | 已核对作者公布的预处理视频约 **12 TB**；精确清单需授权 |
| 无法读取官方精确清单 | **Ego4D、Ego-Exo4D**：官方清单返回 403，需已获授权的 AWS 凭据 |
| 尚未生成 | 自建仿真没有现成文件，生成后统计 |

## 重建 HTML 工具命令

```bash
python -m pip install -r tools/data/requirements.txt
python tools/data/wm_data.py plan --config tools/data/datasets.lock.json --all-datasets --out wm_plan

# 从本地快照同步 HTML，不访问网络
python scripts/reports/update_predictor_plan.py
python scripts/reports/update_capacity_assets.py
```
