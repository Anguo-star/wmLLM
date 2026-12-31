# WorldModel Predictor 数据获取与容量核验

Python 3.10+。按官方发布范围读取实际文件字节、选择完整文件并生成容量报告。不按视频时长或假设码率推算文件容量。`plan` 只读元数据及响应头，不读取或保存训练文件正文。

```bash
python -m pip install -r requirements.txt
python wm_data.py plan --datasets egodex droid bridgev2 libero --out wm_plan
# 固定 HF commit；扩展范围较大，完整查询可能耗时较长
python wm_data.py plan --config datasets.lock.json --all-datasets --out wm_audit
```

默认检查首批；`--all-datasets` 包含全部 34 项。公开元数据查询不需要 `--approved`，不接受任何许可；gated 仓库能列出文件也不代表已经取得内容访问权。

## SPAR V4 / V5 对话索引

先按[还原步骤](../../docs/sft.html#restore)生成 `SPAR-SFT-RoboDesk/dialogues`。在仓库根目录按训练版本选择一条命令。原图默认从同级 `SPAR-CPT-RoboDesk/shards` 读取，也可用 `--root` 指定包含 `shards` 和 `all_full` 的目录。

```bash
python -m tools.data.build_spar_v4 --data "${DATA_DIR}/SPAR-SFT-RoboDesk" --workers 8
python -m tools.data.build_spar_v5 --data "${DATA_DIR}/SPAR-SFT-RoboDesk" --workers 8
```

按原始清单顺序校验 211 个分片，读取对话文件计算 SHA-256，每 64 份记录一个块，最后原子写入 `v4/index.json` 或 `v5/index.json`。不复制 JPEG 或更改原始监督。两版均只用机器人数据。V4 保留原推理，V5 在线移除推理和围栏，使用 `eef_delta_cm_rad_v2`。用 [训练目录](../../configs/training/sft/spar) 下的 `v4_*_spar_only.yaml` 或 `v5_*_spar_only.yaml`，对应独立评测为 [V5 9B](../../configs/eval/sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) 和 [V5 27B](../../configs/eval/sft/spar/v5_qwen3_8_27b_fsdp2_bf16_spar_only.yaml)。

## SPAR SFT V6 与 wmLLM-Fast V1

SPAR SFT 系列止于 SPAR SFT V6。wmLLM-Fast V1 单独立项，使用 `eef_delta_cm_rad_v4`。两款模型均待训练。 SPAR SFT V6 只用 RoboDesk，两个系列共用 `${DATA_DIR}/SPAR-SFT-RoboDesk/v6/index.json`。已有完整索引时直接读取。需要重建时在仓库根目录运行 `python -m tools.data.build_spar_v6 --data "${DATA_DIR}/SPAR-SFT-RoboDesk"`。

[9B 训练](../../configs/training/sft/wm_fast/v1_qwen3_5_9b_fsdp2_bf16_multisource.yaml) · [27B 训练](../../configs/training/sft/wm_fast/v1_qwen3_8_27b_fsdp2_bf16_multisource.yaml) · [六维分布与样本](../../docs/assets/data/wm_fast_v1.html#distribution) · [云侧训练与评测](../../docs/sft.html#wm-fast-v1-prepare)

### 准备三视角历史数据

全量扫描得到 **6,342,509 个真机窗口**和 **151,015 个校准仿真上下文**，另加去污染的 HoneyDataV2。三路真机保留全部合格窗口，按本体和技能调整重复次数。

设置 `DATA_DIR` 和 `WM_RUNTIME` 后，首次构建按顺序运行下列命令。扫描阶段固定窗口、验证集和分层索引。图像提取阶段核对扫描清单，复用已缓存的 JPEG，补齐其余图像。已有构建任务在运行时，请等待它发布清单。

```bash
"$WM_RUNTIME/envs/geometry-py311/bin/python" tools/data/build_wm_fast_v1.py --phase scan
"$WM_RUNTIME/envs/geometry-py311/bin/python" tools/data/build_wm_fast_v1.py --phase materialize
```

以 `${DATA_DIR}` 为根目录，训练读取以下路径。

| 数据 | 路径 | 核验内容 |
| --- | --- | --- |
| SPAR RoboDesk | `SPAR-SFT-RoboDesk/v6` | 对话索引和 `SPAR-CPT-RoboDesk/shards` 原图 |
| FineART | `processed/llm_wm/wm_fast_v1/fineart_history` | `train/train.jsonl`、`test/validation.jsonl` 与 `audit/SHA256SUMS` |
| HY-UMI | `processed/llm_wm/wm_fast_v1/hy_umi_history` | 同上，按表内实际回合编号定位图像 |
| SPAR-CoSFT-Sim | `SPAR-CoSFT-Sim/data` | 只读取 calvin、robocasa、libero、robodojo 的合格记录 |
| HoneyDataV2 | `HoneyDataV2/Honey-Data-V2` | 开启 `decontaminate_honey`，按评测图片去污染 |

FineART 与 HY-UMI 分别需要补齐 6,435,701 和 9,819,999 张 JPEG。每个来源完成提取并核对样本数与历史窗口数后，才会发布正式 JSONL。两个来源都发布完成后再启动训练。`audit/strata.json` 和 `audit/strata_uint8.bin` 需要随清单保留。

两份真机示例来自已发布的只读历史清单，供核对三视角和夹爪动作。正式训练读取 `processed/llm_wm/wm_fast_v1/` 下的新清单。两份仿真示例用固定种子截取原始记录的前两轮，展示校准和动作格式。训练时基础窗保留完整前缀，偏移窗承担多步监督。

### 全量真机与分层采样

- **SPAR RoboDesk**　直接读取 `SPAR-SFT-RoboDesk/v6/index.json` 的 211 个分片。306,202 个回合、11 种本体的 2,684,938 份对话全部保留，含 100% 的逆动力学（IDM）样本。
- **FineART**　覆盖 151 项任务，原始数据含 597 个 90 Hz 回合。去重后训练集有 39,176 个回合，其中 39,174 个产生窗口。1,721,492 个训练窗口中，1,292,807 个带历史图像。独立验证集有 848 个回合、36,276 个窗口。
- **HY-UMI**　使用 20 张完整 Lance 表 `table_000..019`，按实际回合编号读取，修正 `table_006/014/019` 的编号跳跃。992 个任务标签对应 226,080 个训练回合，其中 226,078 个产生窗口。1,936,079 个训练窗口中，1,438,802 个带历史图像。独立验证集有 4,835 个回合、42,619 个窗口。

FineART 和 HY-UMI 保留全部合格的非重叠窗口，取消每任务和每标签的数量上限。固定三视角顺序为 `overview`、`left_camera`、`right_camera`，外部相机丢弃率为 0%。历史轮仅作上下文，监督当前轮完整的 1–4 步事件。

真机先无放回遍历两次，再按本体和技能分层。表中目标包含前两遍，剩余采样权重与「窗口数 ×（目标遍数 − 2）」成正比。SPAR 用本体权重，FineART 和 HY-UMI 用扫描时生成的分层索引。

| 来源 | 本体或技能分层 | 训练窗口 | 目标遍数 |
| --- | --- | ---: | ---: |
| SPAR RoboDesk | head · AgiBot | 1,291,883 | 2.25× |
| SPAR RoboDesk | mid · DROID、Galaxea、LeT、RealMan、单视角 Franka | 962,970 | 5.35× |
| SPAR RoboDesk | priority · AgileX、Piper、三视角及双臂 Franka | 430,085 | 6.50× |
| FineART | pick_place · 普通取放 | 691,218 | 2.25× |
| FineART | general · 一般操作 | 729,455 | 6.14× |
| FineART | priority · 精细与柔性操作 | 300,819 | 7.00× |
| HY-UMI | placement · 高频放置与收纳 | 571,681 | 2.25× |
| HY-UMI | general · 一般操作 | 759,236 | 5.31× |
| HY-UMI | priority · 精细、柔性与双手协作 | 605,162 | 6.75× |

### 校准仿真和图文问答

SPAR-CoSFT-Sim 的 **90,556 个基础窗口**保留完整可见前缀，监督全部 **645,501 个有效轮次**。另加 **60,459 个偏移窗口**，起点错开半窗（4 轮），每窗 8 轮，让跨越原边界的同阶段动作可组成 `actions` 或 `rollout`。两类合计 151,015 个上下文。

CALVIN 有 4,924 个回合，RoboCasa 有 9,278 个回合，LIBERO-90 有 4,483 个回合、90 项训练任务。RoboDojo 的 2,999 条记录对应 2,895 个回合、28 项双臂任务。

33,633 条仿真记录中排除 LIBERO 四套评测的 1,946 条、RoboTwin2 的 9,677 条和 RoboDojo 回放失败的 326 条。接纳 21,684 条成功记录，去重后为 21,580 个回合，共 1,826,286 张内嵌图。LIBERO 只读 `libero/libero_90/*`，跳过 `robotwin2_clean` 和 `robotwin2_rand`。RoboTwin2 与 LIBERO 评测示范混入率均为 0%。

LIBERO-90 外部与腕部画面均水平翻转至正确方向，缩放为 256×256，按任务定义校正左右。抓取点转到法兰后，动作往返误差最大为 0.085 mm。RoboDojo 保留 ARX-X5 原生腕轴，三视角缩放为 480×360。

HoneyDataV2 逐图比对 ERQA、CV-Bench 和 MMMU 的 dHash，剔除命中的对话。`IMAGE_MAX_TOKEN_NUM=512` 时每包约有 10,116 个监督 token。预计监督占比为 **7.63%**，目标严格低于 10%。每个 rank 在最初 20 包后按累计监督量控制，达到 9% 软阈值后交替延后问答包，若下一包会超过 10% 硬上限则改取真机包。

仿真按行组流式读取 Parquet，只解码可见帧。仅保留已有阶段名作为 `subtask`，去掉预告轨迹的文字。没有阶段标签时只监督单步动作，同阶段才允许多步控制或推演。

### 八路数据的六维分布

| 分组 | 包占比 | 监督 token 占比 |
| --- | ---: | ---: |
| 真机 | 92.0% | 87.61% |
| 校准仿真 | 6.7% | 4.76% |
| 机器人合计 | 98.7% | 92.37% |
| 去污染图文问答 | 1.3% | 7.63% |

每个模型用 48 张 GPU，每卡每步累积 27 个微批，每个微批装一包。全局每步 1,296 包，3,200 步共 **4,147,200 个 16K 包**。每包上限 16,384 token，预计总计 **65.60B** token，其中 **7.15B** 个参与监督。

八路包占比（%）　40.5 / 29.0 / 22.5 / 0.1 / 2.0 / 0.5 / 4.1 / 1.3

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

1. **监督 token 占比决定损失权重**　`flash_ce` 将交叉熵之和除以全局 `labels != -100` 的数量。看各源对损失的相对权重，先看参与监督的 token 占比。HoneyDataV2 只占 1.3% 的包，却预计贡献 7.63% 的监督。
2. **包占比安排算力**　YAML 按包分配训练预算。装满程度相近时，包占比近似输入与输出的总 token 占比。校准仿真占 6.7% 的包，约占总 token 的 6.46%。
3. **窗口遍数限制重复**　预计遍数等于包数乘每包平均窗口数，再除以窗口池大小。每个 rank 对每套仿真实际最多读取 8.0 遍，达到上限后把余下配额转给真机，减少小数据池过拟合。
4. **控制决策轮衡量作答频率**　只在机器人数据内统计控制决策。SPAR 每窗约 2.344 次，FineART 和 HY-UMI 每窗各一次。SPAR 多轮对话占决策的 51.11%，仿真约占 13.64%。逆动力学、规划和定位仍计入监督。
5. **物理动作步检验控制平衡**　按执行步数展开动作段。SPAR 每窗约 2.712 步，FineART 与 HY-UMI 按各层实扫步数和目标遍数加权，仿真沿用第一阶段步数。三路真机分别占 31.27%、32.45%、28.35%，各接近三分之一，仿真占 7.93%。

以 LIBERO-90 为例，平均 7.91 遍。按每卡一个读取进程、装包密度固定且问答未触发限额估算，若无限制，48 个 rank 中有 19 个会超过 8 遍。执行上限后预计将 153 包转给真机，LIBERO-90 从 20,737 包降到 20,584 包。

## 文件与统计口径

- `manifest.json`：选中文件、精确字节、版本与完整清单摘要。手工 URL 可能含临时凭据，分享前应检查。
- `files.csv`：选中文件容量，无下载 URL。
- `capacity_report.json`：可导入 HTML；首批小计、扩展范围、登记容量、索引容量和近似发布值分开。
- `inventories/*.json.gz`：完整指定范围的文件树。报告中的 `inventory_sha256` 是解压后 JSON 的 SHA256。
- `evidence/*.json`：响应头、登记记录或官方来源检查。`evidence_sha256` 对规范化 JSON 计算 SHA256。
- `selected_bytes: null` 表示没有组成此次下载选择，不等于该项未核验，更不是零字节。

| 状态 | 含义 |
| --- | --- |
| `planned` / `local` | 精确选中文件容量 / 本地已有文件 stat |
| `inventoried` | 完整指定范围已逐文件核验，扩展范围单列，不属于未核验项 |
| `partial` | SCAND 登记容量、Panda 索引或 Open-HumanWAM 分规模索引已核验；这些容量不充当已选训练视频容量 |
| `published` | HowTo100M 作者公布的约 12 TB 已核对，非逐文件精确字节 |
| `blocked` | 官方清单访问受限；本次为 Ego4D 与 Ego-Exo4D |
| `not_generated` | 自建仿真尚未生成，无现成文件 |

报告的 `download_unresolved` 表示不能直接组成下载清单的条目，不等同“未核验”；不包含 `inventoried`。下载器仍兼容旧报告的 `pending` 字段。返回码 2 表示这些条目仍需单独处理，已取得的容量统计仍有效。查询失败不会用估算值或零字节替代。

## 新版训练配置

`predictor_plan.json` 记录新版 S0/S1/S2 的来源概率、窗口、预算、条件混合、接入门槛与评测隔离；它是规划，不是已执行训练的结果。HTML 可直接下载此 JSON，工具包 `audit/predictor-data-review.json` 保留本轮证据。

目录“默认主训练”标签以该配置为准；旧容量报告中的 `phase=starter` 是之前的下载选择范围，两者不能混用。Gen-HumanEgo 用户表示已下载，但未提供路径；本次只核验远端版本。不要重复下载已有文件，先以本地 stat 和 episode 清单确认范围。

## 已固定的范围

- Gen-HumanEgo：完整 HF commit 的 44,636 文件，包含 44,632 个 MCAP；主训练候选，六视角按同一 episode 分组。
- EgoMimic：作者直链 HF 的完整 HDF5 发布范围；用于跨域对齐消融。
- HoloAssist：官方 7 个视频/手头眼/相机/标注/划分包；训练须按官方 split 过滤，不含深度和 IMU。
- HD-EPIC：作者 Videos/ 完整子目录，156 个 MP4 及时间映射/日志，共 487 文件；评测保留，不含 VRS、SLAM、独立 GitHub 标注等其他部分。
- Open-HumanWAM：整库递归触发 HF 429 后停止；只核验固定 commit 的 `subsets/` 目录 10 个索引文件。报告 `partial` 的索引容量不能当训练视频量；发布方仍在上传，先确认索引对应文件配套再使用。合集与 Gen-HumanEgo/EgoDex 原始数据去重。


- EPIC：作者推荐的两个 torrent **清单描述符**提供 700 个原始视频的长度；不连接 tracker/peer。按官方 AR train ID、固定种子、100 GB 上限选出 67 个完整视频，保留固定 commit 的训练标注；68 个选中文件另经 HTTP HEAD 核对。
- SSv2：两份官方视频分卷和 labels ZIP。服务器 HEAD 返回 403，配置显式允许 `stream=True`、`Range: bytes=0-0` 的响应头查询，读取 **Content-Range 的总长**后立即关闭；不读取正文，不把 Content-Length=1 当作总量。其他 HTTP 源默认不启用此回退。
- Human-1M：`oss_100k_v1` 下一个完整发布批次，包含 data/meta/videos，共 29 个文件。HF bucket 不是不可变 Git 仓库；保留每个对象的 Xet hash，下载前通过只读 paths-info 请求重新比较。不能据此声称核验了整个 100K 小时数据。
- Kinetics：S3 `700_2020` 中 700 个完整 train 归档及 train.csv。
- OXE：官方 `gresearch/robotics` 的 fractal20220817_data 0.1.0、language_table 0.0.1、taco_play 0.1.0；完整 train TFRecord 分片及格式元数据。GCS 清单固定对象 generation，避免与已选 Bridge/DROID 重复。
- RxR：完整 train pose traces、guide/follower 标注及 Matterport3D Habitat 场景包。158,937 文件作为已核验扩展范围写入压缩 inventory；需要组成下载清单时把该项 mode 改为 `all` 后重新 plan。训练仍按 train scan 划分。
- Assembly101、AgiBot Beta/2026、LLaVA-Video、Molmo2-Cap、RoboCasa MimicGen：完整配置仓库范围单列。Molmo2-Cap 仅为该标注仓库。
- SCAND：Dataverse 主站 API 403；官方 DOI 注册机构 DataCite 保存 v5.2 的 284 个文件容量值。Dataverse 源码明确导出文件字节数；登记记录缺少容量与文件路径的映射，不能按 relatedIdentifiers 顺序拼成下载清单。
- Panda：已核验官方 2M 索引 ZIP 的 HEAD 长度；YouTube 源视频取决于可用性、分辨率与裁剪结果，没有统一固定视频归档。
- HowTo100M：作者的预处理视频约 12 TB（原文 12Tb，无音频），需表单申请下载账号；本次只查看入口，没有提交表单。旧公开索引/字幕 ZIP 链接返回 404。
- Ego4D / Ego-Exo4D：官方 v2_1 / v2 清单均返回 403，需已有授权凭据；自建仿真须先生成。

`all` 选择全部指定范围，`fixed` 选择配置列出的文件，`filtered` 选择全部匹配完整文件，`budget` 在上限内确定性选择完整分片，`inventory` 只登记完整范围。预算含必要标注，不是实际容量。归档选择只是下载粒度；训练时仍要按成员、split、时间段和任务过滤。

## FineART Semantic 短程训练

[9B 训练配置](../../configs/training/sft/fast_action/v3_qwen3_5_9b_fsdp2_bf16_fineart_semantic_honey_vqa_num_loss.yaml) 直接读 `processed/llm_wm/fineart_semantic`。默认 60 万条训练窗口和 1,920 条固定验证，任务分布见数据目录下的 `数据统计.md`。视角丢弃和分层排序已离线完成，训练保留文件顺序。图像相对路径依赖同级 `fineart_file_groups_7`。

[构造入口](build_fineart_semantic.py) 按 `audit/plan.json` 中锁定的任务、验证标记和原始分片读取轨迹，复用 FAST 可用图像帧索引。[窗口和动作编码](fineart_semantic.py) 从双臂实际运动中选关键点，使用 nanoAstra 的提示和回复格式。平移为厘米，夹爪为归一化绝对开度。旧 FAST 的协议和文件保持不变。

在仓库根目录重建到新目录时，使用同一版本的 FineART 原始 Parquet、图像目录、几何资源和兄弟仓库 nanoAstra（本批使用 `5a99fb7`）。训练本身不需要导入 nanoAstra。

```bash
pool="$DATA_DIR/processed/llm_wm"
PYTHONPATH=.:../nanoAstra OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$WM_RUNTIME/envs/geometry-py311/bin/python" tools/data/build_fineart_semantic.py \
  --data "$DATA_DIR" --assets "$WM_RUNTIME/assets/fineart_geometry_20261130" \
  --plan "$pool/fineart_semantic/audit/plan.json" \
  --output "$pool/fineart_semantic_rebuild" --workers 32
(cd "$pool/fineart_semantic_rebuild" && sha256sum -c ../fineart_semantic/audit/SHA256SUMS)
```

可用 `--train-rows` 和 `--val-rows` 调整样本量。更改后按新规模检查覆盖率和训练步数，原批次校验值仅适用于默认规模。

### 闭环适配实验

[独立 9B 配方](../../configs/training/sft/fast_action/v4_qwen3_5_9b_fsdp2_bf16_fineart_closed_loop_honey_vqa_num_loss.yaml) 读取同级 `fineart_closed_loop`。重建时沿用上面的计划，在构造命令中加 `--closed-loop`，输出改为全新目录。此版本保留原训练和验证轨迹划分，调整三处。

- 过滤非关键的小幅平移与旋转，保留夹爪变化附近的动作和末端目标。逐帧复核超差或产生全等待步时回退到原编码。
- 部分样本同步平移基座和双手坐标，保持相对动作不变。
- 在轨迹足够长时抽取结束于当前帧的上一轮示范。历史回答标注 `loss: false`，只附当前图像、监督本轮回答。反馈由成功示范重建，不包含执行失败后的恢复示范。

共享数据的逐任务数量见 `audit/records.json`。在发布目录内用 `sha256sum -c audit/SHA256SUMS` 复核文件。对比不同标签版本时，使用固定输入和闭环指标。

### 起手与进度纠错

[9B 配方](../../configs/training/sft/fast_action/v5_qwen3_5_9b_fsdp2_bf16_fineart_recovery_honey_vqa_num_loss.yaml) 读取 `fineart_recovery`。沿用 Semantic 构造命令，将输出设为新目录并加 `--recovery`。它包含闭环适配，以下变化只用于训练。验证集与闭环版逐字节一致。

- 同一时间段优先选子任务前 45 帧内已有平移的起点。排除收尾回位目标，保留真实夹爪过渡和关键帧。
- 对约一半符合条件的 Pick and Place 或 Pick & Place 任务，从任务名生成 Place、Put 或 Set 指令。两轮用同一指令，原任务名仍用于分层。指令不读取答案。
- 上下轮进度相同时，约一半样本将上轮进度替换为更早的子任务或回位文字。上轮只作上下文，保留原动作和状态。这项增强训练模型纠正文字误判，不提供物理执行失败后的恢复轨迹。

`audit/train.jsonl` 逐行记录子任务内帧偏移 `subtask_offset`，改写时另存 `instruction` 或 `original_progress`。训练沿用有序预取，无需加载审计索引。每版数据目录的 `实验记录.md` 可与[版本表](../../docs/assets/experiments/fast_action.md)对照。

### V6 单臂朝前的坐标增强

[训练配方](../../configs/training/sft/fast_action/v6_qwen3_5_9b_fsdp2_bf16_fineart_arm_frame_honey_vqa_num_loss.yaml) 使用 `fineart_arm_frame`。重建时沿用 Semantic 命令，指定 `--plan "$pool/fineart_arm_frame/audit/plan.json" --output "$pool/fineart_arm_frame_rebuild" --arm-frame`。它包含起手与进度纠错。V6 的计划按完整关节序列去重，固定验证优先，训练重复保留最小编号。剔除的编号见 `audit/dedup_plan.json`。

每个训练窗口独立选择坐标系。约一半沿用 V5，另两组各约四分之一，使左或右臂的基座朝向成为 +x。先选坐标系，再用同一个刚体变换处理双臂当前位置、朝向和历史，重新编码动作。系统提示声明实际基座与朝向。图像不变，双臂仍面对面。`audit/train.jsonl` 的 `forward` 标记选中的手，未旋转时省略。验证数据与 V5 逐字节一致。

## V8 动作分段

[训练配置](../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) 使用 `fineart_events/train` 和 `hy_umi_events/train`。训练中的验证 loss 沿用 V7 的 `fineart_arm_frame/test/validation.jsonl`。V8 两份独立验证清单供动作回放对照。

[action_events.py](action_events.py) 在单个连续子任务内选择近、远起点和移动段，按双爪开合边界分段。每条最多 4 步，不补空步。保留两源原有坐标和图像约定，按任务分层。每个数据目录的 `audit` 按行记录轨迹、帧、动作边界与历史起点，`数据统计.md` 记录筛选结果。强开合按意图编码，夹爪实测值单列。

以下命令从原始数值轨迹重算当前和历史动作，与两份训练、验证清单逐条核对。使用几何环境，首次生成 HY-UMI 数值缓存时需要 Lance。传入与该版本源数据匹配的缓存目录。

```bash
python tools/data/check_action_events.py --data-dir "$DATA_DIR" \
  --assets "$WM_RUNTIME/assets/fineart_geometry_20261130" --cache "$WORK/hy_umi"
```

## V11 历史图像

[训练配置](../../configs/training/sft/fast_action/v11_qwen4_35b_a3b_fsdp2_ep_bf16_action_history_honey_vqa_num_loss.yaml)从 `$DATA_DIR/processed/llm_wm` 下的 `fineart_history` 和 `hy_umi_history` 读取 `train/train.jsonl`、`test/validation.jsonl` 和 `images/`。**云端迁移时还需保留三个同级目录的 images 子目录**，即 `fineart_file_groups_7`、`hy_umi_events` 和 `hy_umi_transitions`。清单按相对路径复用 V9 的当前图，最后一个目录含两条 HY-UMI 验证样本的替换图。Honey VQA 仍读原路径。

从 V9 重建时需要 `fineart_transitions` 和 `hy_umi_transitions` 中的对话及逐行审计记录。FineART 还需原始 LeRobot 表和视频，HY-UMI 需原始 Lance 表。使用安装相应数据依赖的环境，在仓库根目录运行以下命令。

```bash
python tools/data/build_action_history.py --source fineart --workers 16
python tools/data/build_action_history.py --source hy_umi --workers 16
```

脚本按 `history_start` 找上一轮起点，只补与当前轮相同的视角，图像依次对应历史和当前两轮。没有历史的样本保留单轮。脚本检查轨迹隔离、相机顺序、两轮时间衔接和图片文件，通过后发布清单和 `audit/counts.json`。FineART 可从 `audit/frames.jsonl` 中已完成的轨迹继续。

## HY-UMI 数据处理设计

V7 在 `$DATA_DIR/processed/llm_wm/` 下并列存放 `fineart_arm_frame` 和 `hy_umi`。选择各自的 `train/` 子目录即可复用 `chat_files`、分片和预取。不要将父目录整体交给加载器。

| 路径 | 用途 |
|---|---|
| `hy_umi/train/train.jsonl` | 150,000 条，989 个原始任务标签，41,550 条轨迹 |
| `hy_umi/test/validation.jsonl` | 1,920 条，975 个标签，1,085 条隔离轨迹 |
| `hy_umi/images/` | 原始全景、左腕、右腕 JPEG，按表和行号定位 |
| `hy_umi/audit/` | 验证轨迹清单、逐行索引、图像摘要、回放误差和分布 |

[混合配置](../../configs/training/sft/fast_action/v7_qwen3_5_9b_fsdp2_bf16_fineart_hy_umi_honey_vqa_num_loss.yaml) 按样本抽取 60% FineART、20% HY-UMI、20% Honey。训练期间的验证 loss 沿用 V6 固定集。单独检查 HY 时可覆盖 `--DATASET_PATH.val.fineart=${DATA_DIR}/processed/llm_wm/hy_umi/test/validation.jsonl`，在独立运行中记录，避免混入 V6 指标。

**转换规则**

- [来源适配](hy_umi.py) 按[腾讯坐标表](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA/blob/main/README.md#-coordinate-system)解读左右手。场景坐标保持不变，局部接近轴取 +Z，夹爪轴取 +X。开度为 `1 - 原值 / 90`，0 闭合、1 张开。保留记录的末端参考点，不假设固定基座或指尖偏移。
- 同帧取图和状态，监督来自后续实测状态。两维 `action` 不作为下一帧位姿。任务改变、未知标签、坏状态、时间断层和大幅跳变均切断动作。起点沿同一轨迹回看最多两帧，任一手开度变化达到 4% 就跳过。图像与状态没有做全局移帧。
- 沿用 nanoAstra 提示和动作语法。每段最多跨 45 帧、8 步。任务用原始中文标签，进度用实测运动生成简短英文描述，不推断接触或成功。历史仅含过去状态和动作，旧回答关闭监督。
- [构建入口](build_hy_umi.py) 只按锁定的验证清单读取 table_000 至 table_004。先拟合动作再分层取样，最后按行批量读图。开度方向、相机顺序和历史掩码见[测试](../../tests/test_hy_umi.py)。每版另选新输出目录，已存在的目录不会被覆盖。

**离线重建**

从仓库根目录执行。离线依赖为几何环境、同级 nanoAstra 和独立的 `pylance==15.0.0`。训练无需导入 Lance。

```bash
export PYTHONPATH="$PWD:$PWD/../nanoAstra:$WM_RUNTIME/overlays/pylance-15.0.0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LANCE_IO_THREADS=4 LANCE_CPU_THREADS=4
"$WM_RUNTIME/envs/geometry-py311/bin/python" tools/data/build_hy_umi.py   --source "$DATA_DIR/tencent/Hy-Embodied-0.5-VLA-Data"   --holdout "$DATA_DIR/processed/llm_wm/hy_umi/audit/holdout.json"   --output "$DATA_DIR/processed/llm_wm/hy_umi_rebuild"
```

原始字段见[腾讯数据卡](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data)。处理前的数值试算保存在 `$WM_RUNTIME/eval/runs/hy_umi_design_20261215/`，实际分布以发布目录的 `数据统计.md` 为准。

## FineART 数据处理管线

日常从仓库根目录运行 [`scripts/data/build_fineart_fast_batch.sh`](../../scripts/data/build_fineart_fast_batch.sh)。同一个入口提供分组、按组处理、续跑、长度汇总和固定窗口对照。批处理按 Parquet 生成 FAST 样本，100 个固定窗口用于早期对照。方案和真实示例见[统一方案](../../docs/assets/archive/nanoastra_fineart_semantic_world_model_roadmap.html#data-plan)。

**第一步仅训练 FAST ACT，不等待新增语义标注。** 动作由脚本转换，progress 使用当前有效子任务。后续以独立 JSONL 问答加入 DESCRIBE（真实画面→当前状态）、PREDICT（当前画面+指定动作→未来状态）、COMPARE（真实前后画面→变化）；FAST / SLOW 是各任务的回答方式，预测不必写 think。共享机器人/状态定义，按任务选择输出格式；不能全部使用动作专用 system。同源任务变体按 episode 统一划分，未来图只对预测任务禁止作为输入。

**起步采用 nanoAstra 式短序列闭环。** 动作任务中 FAST 空 think，SLOW 可加 state / forecast / check，两者都输出 progress + steps。模型根据当前观测决定动作段数，在下一次需要观测的位置结束；执行失败时跳过剩余步骤。历史先保留最近一轮真实反馈，长期记忆、异步调度和 RL 验证服务留作扩展。详见[统一方案](../../docs/assets/archive/nanoastra_fineart_semantic_world_model_roadmap.html#structured-contract)。

固定窗口使用输入 `step_ticks` 做数值诊断。事件采样模式由行为边界决定段数，源时长和实际切点保存在审计中。未来画面只作为离线目标或真实后续轮次；示教回放不能伪造成模型执行成功。FineART.action 是原始关节位置目标，我们的 steps 是转换后的文本动作。

```text
本地 Parquet + meta + 四路视频
  → 选样、抽帧、时间对齐 → manifest.jsonl + sample.json + 当前/未来图片
  → 来源核验 → FK 与夹爪转换 → 分段、量化、还原误差筛查
  → candidates.jsonl（合格） / rejected.jsonl（失败） + audit.jsonl
  → 从最终 JSONL 回读数值 → Swift 图文模板检查
  → pipeline_complete.json（所有检查成功后才生成）
```

| 组成部分 | 实现 | 输入 → 输出 / 职责 |
| --- | --- | --- |
| 本地数据检查 | `inspect_lerobot_local.py` | 检查本地文件、episode、通道及时间信息；只读，不下载 |
| 试制样本准备 | `build_fineart_pilot.py` | 固定任务和随机种子，10 任务 × 2 episodes × 5 个时刻；生成清单、状态、原始动作和图片 |
| 官方几何依据 | `configs/protocols/action/ee_delta_mm_deg_v3/fineart_trossen/geometry.lock.json` | 固定 URDF、通道映射和官方 FK 的哈希；`check_fineart_geometry.py` 用于几何核对 |
| 动作协议的使用端配置 | `configs/protocols/action/ee_delta_mm_deg_v3/fineart_trossen/action_profile_v1.json`、`robot_profile.py` | 声明 FineART Trossen 的编码档位、执行器、夹爪含义及范围。 |
| 动作转换 | `convert_fineart_actions.py` | 原始关节目标 → 双臂末端平移、旋转和夹爪增量；计算逐段来源与重建误差 |
| 编码与解析 | `fineart_action_protocol.py` | 共用格式化、严格解析、量化网格、执行器能力和夹爪状态校验 |
| 批量导出 | `export_fineart_fast_jsonl.py` | 遍历准备好的清单，核验、转换、筛选、记录原因；每行输出一条 `messages + images` |
| 文件回读 | `check_fineart_action_roundtrip.py` | 从最终 JSONL 的可见输入解码动作，与原始 Parquet / FK 对照；包含输入舍入误差 |
| 训练格式检查 | `check_fineart_fast_jsonl.py` | 检查四图片、空 think、监督遮罩及训练/推理前缀，记录 token 长度分布 |
| 文件调度与采样 | `build_fineart_event_manifest.py` | 按文件调度读取、按 episode 采样、按文件合并清单并派发校验 |
| 单文件导出与校验 | `run_fineart_fast_pipeline.sh` | 事件批处理与固定窗口对照共用。依次导出、数值回读、Swift 编码，全部通过后写完成标记 |
| 批处理分组与长度汇总 | `prepare_fineart_file_groups.py`、`fineart_token_lengths.py` | 由启动脚本调用，分别生成 Parquet 清单和合并已验证样本的长度直方图 |

### 已固定的规则与编码档位

协议 `ee_delta_mm_deg_v3`；机器人配置 `fineart_trossen_v1`；编码档位 `fineart_standard_v1`。协议/配置含义变化时创建新版本，不原地修改旧版本的数值含义。

| 内容 | 单位 | 量化步长 | 小数位 |
| --- | --- | --- | --- |
| `move` | mm | 0.1 | 1 |
| `rotate` | deg | 0.1 | 1 |
| `grip` | mm | 0.01 | 2 |
| 输入 `position_mm` | mm | 0.01 | 2 |
| 输入四元数 `quaternion_xyzw` | 无量纲 | 0.000001 | 6 |

动作字符串固定小数位；输入状态是 JSON 数值，尾部零不影响含义。采用十进制“最近值、正中取偶数”舍入，零增量省略，不产生负零。量化步长独立于小数位：0.25 mm 档位允许 0.50，不允许 0.30。步长检查使用精确分数，不靠浮点余数。

FineART 的滑块原值在第 6、13 通道（从 0 计数），单位 m；先转 mm 并量化目标，再减去前段已解码目标。正增量打开、负增量闭合，对称双滑块使用同一个坐标；不是总开口宽度。原始 FK 仍使用 m/rad，边界处转换为 mm/deg。

世界坐标系固定为官方 world；旋转按 roll → pitch → yaw 作用，再加平移。双臂与夹爪在同一段同时变化，段间顺序执行；每段相对量从前段已解码目标计算，避免舍入漂移。`control.source_fps` 与 `step_ticks` 指定源时钟安排，输出段数必须匹配。

### 自动处理与失败规则

1. **来源核验**：检查 14 维向量、有限值、连续动作索引、时间戳、通道顺序、来源版本、原始 Parquet 选中行、当前图片哈希及四视角顺序。重复 episode/frame 不重复导出。
2. **输入隔离**：模型只接收当前四图、当前状态、任务及可用历史。子任务只取当前时间之前最近的一条；未来图片留在证据中，不进入输入，也不编造重试记录。
3. **数值转换**：按官方 FK 转末端坐标；平移使用目标位置减已解码起点，旋转使用相对旋转矩阵，夹爪使用滑块相对增量。奇异姿态、越界或配置不一致明确失败，不裁剪数值。
4. **压缩筛查**：事件采样按运动和子任务边界选切点；固定窗口对照可用 `--knots 1 2 3 4 5 6` 保留全部 6 个目标，或用 `--knots 2 4 6` 做三段压缩。两条路径都逐个源目标比较平移、旋转和夹爪轨迹。
5. **格式校验**：拒绝重复 JSON 键、未知字段/命令、非有限数、错误小数位、非网格值、重复/乱序轴，以及 wait 与动作混用。新旧协议及机器人/编码档位标识不匹配就拒绝。
6. **结果分流**：源数据或转换失败进入 `rejected.jsonl`；误差超过显式阈值也进入拒绝记录。合格数据写 `candidates.jsonl`，数值推导和来源写 `audit.jsonl`，统计和哈希写 `summary.json`。
7. **整批验证**：重新打开最终 JSONL 做数值还原与 Swift 检查。脚本异常返回非零，未完成导出保留 `.partial`。全部通过才写 `pipeline_complete.json`，续跑只处理缺少完成标记的文件。

源时间戳与标称 30 Hz 不一致的窗口会隔离，不自动改时间。源时钟安排不等于实测控制器时延。数据重建误差阈值由运行参数设置，与已固定的编码步长分开。真实最小可靠位移、死区、重复定位精度、硬件控制频率保持未知，不能由编码档位推断。

### 按 Parquet 文件生成 FAST 数据

在仓库根目录运行。脚本按文件名顺序调度本地 FineART。Parquet 读取、episode 处理和文件校验共用一个进程池，`FINEART_WORKERS` 默认总容量为 160。采样阶段每个 Parquet 读一次，episode 切片暂存为本机 Arrow IPC 文件，worker 通过内存映射读取自己的切片。临时文件默认写入 `/tmp`，可通过 `TMPDIR` 指定本地盘，单个 Parquet 完成后清理。每个 episode 的四路视频各顺序解码一次，只保存命中的帧到 `events/images/ep<编号>/`。拟合或抽帧不合格的窗口会计入审计，然后继续处理后续事件。

```bash
bash scripts/data/build_fineart_fast_batch.sh
```

默认输出至 `dataset/wm_share/data/processed/llm_wm/fineart_fast_act_<UTC 时间>/`。每个源文件独立导出 `fast/<chunk>/<file>/candidates.jsonl`，完成校验后写入同目录的 `pipeline_complete.json`。无合格样本的文件输出空 JSONL，完成状态为 `no_valid_samples`。`fast/index.json` 汇总各文件状态和训练 JSONL 的位置。

`fast/system_prompt.txt` 是整批共享的 prompt。划分训练集和验证集时，按需合并 `data_path_verified` 对应的 JSONL，再向训练入口传入 `--system /绝对路径/fast/system_prompt.txt`。源文件列表在 `events/file_queue.json`，切点和拒绝记录在各文件的采样清单和校验报告中。

指定原批次目录即可继续处理未完成的 Parquet。可修改并发数。试跑时可用 `FINEART_EPISODES="769 18355"` 指定少量 episode，续跑时沿用同一组输入。

```bash
SAVE_DIR=/绝对路径/已有批次 bash scripts/data/build_fineart_fast_batch.sh --resume
```

`--fixed-window` 用原试制清单复跑固定窗口对照。

### 按组在多台机器上处理

先在共享盘生成一次清单。七组的编号为 0 至 6。各组 Parquet 文件数最多相差一个，分配时优先让各组的原始帧数接近。FineART 当前共有 211 个 Parquet，其中一组 31 个，其余各 30 个。

```bash
bash scripts/data/build_fineart_fast_batch.sh --make-groups 7
```

各机器挂载同一份数据和分组清单，分别传入自己负责的组号。

```bash
bash scripts/data/build_fineart_fast_batch.sh --group 0
```

默认清单和各组产出位于 `dataset/wm_share/data/processed/llm_wm/fineart_file_groups_7/`，可通过 `FINEART_GROUPS_DIR` 指定另一目录。第 0 组输出到 `runs/group-0/`，重跑同一命令会续跑这一组。每台机器使用自己的进程池，默认共 160 个槽位，实际并行度受待处理任务数限制。每组内部仍按 Parquet 文件输出和校验。

云侧只要保持 `dataset/ag_data/code/wmLLM` 的相对目录结构，脚本就会从仓库位置推导 `ag_data`、FineART、运行环境和分组目录。各机器只需传自己的 `--group`。下列环境变量用于实际布局或配置与默认值有差异时。

通过 `algorithm/ag_algo/startup.sh` 提交数据任务时，在平台配置 `work_dir=/opt/huawei/dataset/ag_data/code/wmLLM`、`run_shell_script=scripts/data/build_fineart_fast_batch.sh` 和各机器自己的 `group=0` 到 `group=6`。启动器用 Bash 运行 `run_shell_script`。命令行也接受 `--group 0`、`--group=0` 或 `group=0`，显式组号优先于环境变量。

| 环境变量 | 用途 |
| --- | --- |
| `FINEART_WORKERS` | 调整单机共享进程池容量，默认 `160` |
| `FINEART_GROUP` | 通过环境变量指定组号，兼容云任务的 `group` 参数 |
| `WM_AG_DATA` | 显式指定 `ag_data` 根目录，例如 `/opt/huawei/dataset/ag_data` |
| `FINEART_DATA_ROOT` | 单独覆盖 FineART 数据目录 |
| `FINEART_GROUPS_DIR` | 指定共享分组清单和默认分组输出目录 |
| `SAVE_DIR` | 自定义批次输出目录。按组覆盖时，每组使用独立目录 |
| `FINEART_ASSETS_DIR`、`FINEART_TEMPLATE_MODEL` | 覆盖几何资产和离线模板 processor 目录 |
| `WM_GEOMETRY_PYTHON`、`WM_SWIFT_PYTHON` | 覆盖两个 Python 解释器的完整路径 |
| `WM_ROBOT_PROFILE`、`TMPDIR` | 覆盖机器人配置或本机临时目录 |

这些设置也接受云启动器转发的 `--NAME VALUE` 或 `--NAME=VALUE`，例如 `--SAVE_DIR=/共享盘/fineart/run-group-0`。省略 `SAVE_DIR` 或传空值时，使用共享盘上的 `runs/group-N`。平台附带的 `OUTPUT_DIR` 由批处理入口自动跳过。

云启动器可同时转发挂载路径和节点信息，例如 `--wm_share=...`。批处理入口按上表提取任务配置，自动跳过其余平台键值。FineART 路径由默认目录结构或 `FINEART_DATA_ROOT` 决定。直接在本地执行时，未知选项会报错。

如果共享盘里的虚拟环境仍指向旧挂载路径，入口会用当前挂载的基础 Python 在本机临时目录重建解释器入口，复用共享盘上已安装的包。临时环境随任务退出清理。显式设置 `WM_GEOMETRY_PYTHON` 或 `WM_SWIFT_PYTHON` 时使用指定环境。

正式全量运行使用完整的分组清单。小批试跑可显式设置 `FINEART_EPISODES`。分组清单使用相对路径，可以在挂载前缀不同的环境启动新批次。批次队列和样本记录使用实际路径，同一批次续跑时沿用原来的挂载路径和输出目录。

各组处理后，汇总所有已校验样本的总序列、动作 JSON、图像和监督 token 长度。报告 `token_lengths.json` 包含中位数、P95、P99、最大值和每个长度的计数。汇总单个批次时，用 `SAVE_DIR` 指定该批次的产出目录。

```bash
bash scripts/data/build_fineart_fast_batch.sh --token-stats
```

### FAST Dataset

从 `wmllm.dataset` 导入 `FineARTFastDataset`（或在训练 YAML 的 `datasets` 中配置 `name: fineart_fast` 与对应 `path`）可加载本管线产出的分组目录或 `fast/index.json`。使用示例见 [统一数据源与 FineART FAST Dataset](../../README.md#统一数据源与-fineart-fast-dataset)。

### 扩展其他机器

新增版本化机器人配置，声明执行器名称、编码档位、支持的命令及夹爪坐标含义；新增对应数据/运动学适配器，将其数据转成相同物理量。复用配置加载、命令编码/解析及 JSONL 结构；重新验证来源、数值还原和模板。当前 FineART 转换器会检查自身数据布局、末端参考点、滑块语义及 URDF 范围，不能直接拿它解析另一种机器人数据。

同协议已测试单执行器名称、0.25 mm 档位及不同夹爪范围。吸盘开关、力控等新命令需要显式扩展协议和适配器。SLOW 复用相同动作协议；结构化 think 中的预测必须关联候选动作、时间范围及可验证状态变化。字段方案仍待定义，不改变 FAST 的动作数值定义。

## FineART 末端动作转换

[`convert_fineart_actions.py`](convert_fineart_actions.py) 是数据构造流程中的一个处理步骤：复用 `build_fineart_pilot.py` 输出的单条 `sample.json`（包括已抽好的当前图片），将关节目标转换成末端动作候选。它不负责下载、抽帧、语义分段选点或大模型打标。

从仓库根目录运行，使用 [geometry 环境依赖](../../environments/geometry/requirements.lock)：

```bash
WM_RUNTIME=/opt/huawei/explorer-env/dataset/ag_data/wm_runtime
"$WM_RUNTIME/envs/geometry-py311/bin/python" tools/data/convert_fineart_actions.py \
  --sample "$WM_RUNTIME/data/processed/fineart_pilot100_v1/representative_sample.json" \
  --assets "$WM_RUNTIME/assets/fineart_geometry_20261130" \
  --knots 6 \
  --out "$WM_RUNTIME/data/processed/fineart_ee_conversion_review"
```

`--knots 6` 将前 6 个动作目标压成一段；`--knots 3 6` 分成两段。选点由调用者提供，后续语义分段可复用相同接口。输出目录必须是新目录，避免覆盖已审阅样本。

- `example.json`：当前输入与 FAST 候选输出；不是正式训练发布文件。
- `assistant.json`：紧凑动作 JSON，不手写模型模板的空 think 标记。
- `audit.json`：每段起点、目标、未舍入位移、编码后误差及源文件/代码哈希。原始关节数据保留在输入样本中，不反向改写。

CLI 校验原始 Parquet、通道顺序、来源版本、当前图片哈希和时间，并过滤未来子任务。`convert_sample` 是可复用数值入口；`pose_commands` / `apply_arm_commands` 负责编码和解析，`encode_segments` 负责分段与末端、夹爪误差计算；旧 `apply_commands` 仅接受末端命令，遇到 grip 会报错。

协议 v3 固定长度为 mm、角度为 deg；旋转在 world 轴上依次作用，后续段以已解码的前段目标为起点。支持 move / rotate / grip / wait。`grip +1.23` 表示单侧滑块相对打开 1.23 mm，负值闭合，两侧对称滑块取相同目标；夹爪输入与目标保留 0.01 mm，后续增量从已解码目标计算。使用原始米制数据，不做 0–1 归一化；源值或还原值超出 URDF 名义 0–44 mm 范围就报错，不裁剪；XYZ 欧拉角奇异点会明确报错。误差按线性平移和姿态插值估算，不代表 IK、控制器路径、接触或任务成功已验证。SLOW 的 think 标注由后续语义标注步骤负责，本脚本不生成推理标签。

### 批量导出 FAST JSONL

[`export_fineart_fast_jsonl.py`](export_fineart_fast_jsonl.py) 读取已准备的 `manifest.jsonl`，复用单样本转换。最终数据文件是 **`candidates.jsonl`，每行一条 `messages + images` 记录**，不是一个 JSON 数组。图片以当前四视角路径引用，未来帧、审计字段和来源信息不混入模型输入。

```bash
WM_RUNTIME=/opt/huawei/explorer-env/dataset/ag_data/wm_runtime
"$WM_RUNTIME/envs/geometry-py311/bin/python" tools/data/export_fineart_fast_jsonl.py \
  --manifest "$WM_RUNTIME/data/processed/fineart_pilot100_v1/manifest.jsonl" \
  --assets "$WM_RUNTIME/assets/fineart_geometry_20261130" \
  --knots 1 2 3 4 5 6 --limit 100 \
  --max-position-mm 3 --max-rotation-deg 1 --max-carriage-mm 0.1 \
  --out "$WM_RUNTIME/data/processed/fineart_fast_jsonl_review"
```

上例保留全部 6 个目标，先作为准确性基线；压缩比较可显式改为 `--knots 2 4 6`。`control.step_ticks` 和 `source_fps` 在输入中固定每段的源时钟节拍，输出段数须一致。上述阈值仅为本轮离线筛查参数，不是机器人安全或任务成功标准。输出同时含逐条 `audit.jsonl`、拒绝原因 `rejected.jsonl` 和汇总 `summary.json`。输出目录必须新建；异常中断会保留 `.partial` 文件，不能当作完成数据使用。`--limit 0` 处理整个准备好的清单；仍不自动划分训练/验证集。

[`fineart_action_protocol.py`](fineart_action_protocol.py) 是统一协议入口，版本 `ee_delta_mm_deg_v3`。导出调用 `serialize_response`，读取和推理侧可调用 `parse_response`；拒绝重复 JSON 键、额外字段、非有限数、错误精度、乱序/重复轴、混用 wait 和未知命令。编码后的命令也由同一解析器进行数值还原。`decode_carriage` 还原相对夹爪位移，`validate_context` 检查输入状态、目标范围和段数。夹爪筛查指标现在是“已编码开合轨迹的重建误差”，不再是“保持不动的误差”。

从已写出的 JSONL 回读，重新对照原始 Parquet / 官方 FK 检查每个目标，包括夹爪的米↔毫米转换和对称映射：

```bash
"$WM_RUNTIME/envs/geometry-py311/bin/python" tools/data/check_fineart_action_roundtrip.py \
  --exports "$WM_RUNTIME/data/processed/fineart_fast_jsonl_review" \
  --manifest "$WM_RUNTIME/data/processed/fineart_pilot100_v1/manifest.jsonl" \
  --assets "$WM_RUNTIME/assets/fineart_geometry_20261130" \
  --out "$WM_RUNTIME/data/processed/fineart_fast_jsonl_review/roundtrip_check.json"
```

用现有 Swift 环境逐行核对模板（不加载模型权重）：

```bash
"$WM_RUNTIME/envs/swift-py311/bin/python" tools/data/check_fineart_fast_jsonl.py \
  --jsonl "$WM_RUNTIME/data/processed/fineart_fast_jsonl_review/candidates.jsonl" \
  --model /opt/huawei/explorer-env/dataset/ag_models_nlp/Qwen3.5-0.8B \
  --out "$WM_RUNTIME/data/processed/fineart_fast_jsonl_review/template_check.json"
```

JSONL 的 assistant content 只存 JSON，空 think 由 Swift 模板生成。数据构建阶段校验格式并报告完整序列长度。正式训练可根据分布和算力设置序列预算，并用目标模型的 processor 复核。单独运行校验器时，可传 `--max-length` 检查指定的训练预算。

本轮跨 10 任务、20 episodes 的 100 窗口结果见 [JSONL 验证记录](../../docs/assets/experiments/fineart_fast_jsonl_validation.json)：完整 6 目标版本导出 95 行，三段压缩版本导出 83 行，全部通过文件回读数值校验和 Swift 编码；5 个窗口实际约 90 Hz，与元数据 30 Hz 不一致，仍被隔离。完整目标版本最大还原误差为位置 0.0895 mm、姿态 0.0814°、滑块 0.005 mm。真实单行示例见 [example.jsonl](../../examples/fineart/fast/ee_delta_training_row_v3.jsonl)。SLOW 后续单独构造，不承担补齐 FAST 动作字段的职责。

## 自有清单和本地统计

### FineART 本地内容抽检

`inspect_lerobot_local.py` 用于已下载 FineART LeRobot v3 快照的只读、有界抽样：
读取 episode 行数、state/action 的一帧对齐，以及可选的各相机起始帧。它会读取本地训练数据内容，
与 `wm_data.py plan` 的远端元数据核验用途不同；不修改原始文件，也不代表全量下载或动作语义审计已通过。
需要 NumPy、PyArrow，使用 `--decode` 时还需要 PyAV；这些依赖已在 WM 的持久化 Swift 环境中，
本目录的轻量 `requirements.txt` 不包含它们。仓库内运行方式：

```bash
source scripts/env/wm_env.sh  # 在 wm 仓库根目录执行
python tools/data/inspect_lerobot_local.py \
  --root "$WM_AG_DATA/../wm_share/data/lerobot/FineART" --sample-episodes 3 --decode \
  --output "$WM_RUNTIME/logs/fineart-local-probe.json"
```

正式数据合成顺序见[统一方案](../../docs/assets/archive/nanoastra_fineart_semantic_world_model_roadmap.html#data-plan)。

### FineART 100 条候选与单条样本审阅

`build_fineart_pilot.py` 只读取本地已下载文件，按固定任务列表与 seed 选择 10 类任务、
每类 2 个 episode、每条 5 个时刻。输出到持久化盘，不向仓库提交原始数据或派生图像。

```bash
source scripts/env/wm_env.sh
# --out 必须为新目录，避免覆盖已有审阅记录。
python tools/data/build_fineart_pilot.py \
  --root "$WM_AG_DATA/../wm_share/data/lerobot/FineART" \
  --out "$WM_RUNTIME/data/processed/fineart_pilot100_v1"
python tools/data/render_fineart_sample.py \
  --pilot "$WM_RUNTIME/data/processed/fineart_pilot100_v1" \
  --sample ep08365_f000253
```

输出 `manifest.jsonl`、`selection.json`、四视角当前帧与独立保存的后 1 秒帧、原始 30×14 动作段，
以及单条样本的 `review.html`、原始行和目标字段设计 JSON。HTML 是数据审阅产物，不是另一份方案文档。
所有候选标记 `pilot_review_only`，当前未做批量模型标注、未划分正式训练/验证集、未转换为 EEF 指令。
检查下载完成标记、统一 revision、完整行数、连续帧号、视频末尾及抽取时间；不把这些检查等同于全库内容哈希审计。

可运行 `python -m pytest -q tests/test_fineart_pilot.py` 验证时间边界和视频读取。

### 自有清单

若已有授权 HTTP(S) 地址，在 `manual_urls_template.csv` 中填写 `dataset,path,url`：

```bash
python wm_data.py plan --datasets scand --manual-csv manual_urls_template.csv --out wm_scand
python wm_data.py plan --datasets ego4d --local ego4d=/data/ego4d_selected --out wm_local
```

本地 stat 只统计所选目录已有文件，跳过隐藏文件和符号链接，不代表远端全集。手工清单需要自行保证分卷、视频、动作、状态、标注完整，不将原文件和解压副本重复计为有效训练数据。

## 下载

本轮未执行下载。下面命令默认仅演示，实际下载需另加 `--execute`：

```bash
python wm_data.py download --manifest wm_plan/manifest.json \
  --dest /data/worldmodel --approved egodex droid bridgev2 libero --max-gb 1000
```

`--approved` 声明你已经确认许可，不会代你接受条款。执行前核对预算和磁盘空间，默认额外预留 50 GB；解压、转码、latent 缓存、检查点空间另算。报告中存在不能直接下载的条目时默认拒绝执行；只执行已选部分需要显式 `--allow-partial`。

HTTP 下载前检查长度、ETag、Last-Modified；GCS 固定 generation，Human bucket 比较 Xet hash，HF 固定 commit。内容变化需重新 plan。RECON 的旧 gzip/x-gzip 响应必须保留归档原始字节，不自动解压。断点续传检查范围与长度；`--sha256` 可校验具有 LFS SHA256 的 HF 文件。长度核验不等同内容哈希核验或样本质量检查。

工具包 `audit/` 包含报告、已选清单、CSV 和补充证据；大型完整文件树保存在 Git 仓库 `docs/assets/data-capacity/inventories/`。本次完成在线元数据核验、离线合成响应测试和页面交互验证，未进行 TB 级真实下载。有效训练量须在筛选、去重和解包后另行统计；同一内容的不同镜像、转码或视角组合不能直接相加。

## FAST v0 单条约束试制

`export_fineart_fast_trial.py` 从原始 Parquet 重算一条目标，不直接把设计 fixture 当训练数据。
它核对 state/action 通道顺序、源 revision、连续帧与节拍、当前图像 SHA256、历史边界、
当前 subtask、6×14 差分、固定六位小数和数值还原；只按白名单生成 Swift `messages` + `images`。
输出目录须不存在或为空。示例路径已有本次产物，重跑请使用新的输出目录。

```bash
source scripts/env/wm_env.sh
python tools/data/export_fineart_fast_trial.py \
  --pilot "$WM_RUNTIME/data/processed/fineart_pilot100_v1" \
  --sample ep08365_f000253 \
  --out "$WM_RUNTIME/data/processed/fineart_fast_trial_v0/ep08365_f000253"

# 仅加载本地 processor/tokenizer，不加载模型权重、不训练、不下载。
python tools/data/check_fineart_fast_template.py \
  --trial "$WM_RUNTIME/data/processed/fineart_fast_trial_v0/ep08365_f000253/trial.jsonl" \
  --model /opt/huawei/explorer-env/dataset/ag_models_nlp/Qwen3.5-0.8B
```

本例产物：`trial.jsonl`、`assistant.json`、`system.txt`、`user.txt`、`metadata.json`、
`template_check.json`、`supervised_text.txt`、`rendered_training.txt`、单文件 `review.html`。
另保存本次会话的 `visual_review.json` 与可复用的 `annotation_request.json`，它们不进入 policy 输入。
视觉审阅来自当前会话助手查看四视角，不是另调教师 API 的结果；数值标签来自确定性转换。

本地 Qwen3.5-0.8B processor + Swift `qwen3_5` 的检查结果：总长 3372 tokens，图像 880 tokens，
assistant JSON 793 tokens，监督 799 tokens（包含空 think 与轮次结束符），其余 2573 tokens 被 mask。
训练与非思考推理前缀一致，当前启动器的默认训练路径也一致。4096 下无截断。
这不替代正式 9B processor 的同样检查，也不是实际推理时延测试。

该 JSONL 只有一条，状态仍为 `pilot_review_only`；没有正式 train/val/test 划分，也没有实机验证。
重试字段已预留，但本例只有已记录的示教历史，不含可确认的失败或重试标签。
完整方案继续见 [FAST v0 接口](../../docs/assets/archive/nanoastra_fineart_semantic_world_model_roadmap.html#robot-interface)。

## 逐段实录证据

`build_fineart_step_evidence.py` 使用与转换器相同的 knots，按 `[b_i, b_next)` 的源动作区间抽取前后记录状态和四视角，保存视频请求/实际 PTS、误差及图片哈希。输出 `transitions.jsonl` 是审计记录，不是训练 messages。`converted_commands` 指我们的文本动作，`action_frame_range_inclusive` 指 FineART 原始 action 的行号。

```bash
export WM_RUNTIME=/opt/huawei/explorer-env/dataset/ag_data/wm_runtime
"$WM_RUNTIME/envs/geometry-py311/bin/python" tools/data/build_fineart_step_evidence.py \
  --sample "$WM_RUNTIME/data/processed/fineart_pilot100_v1/representative_sample.json" \
  --assets "$WM_RUNTIME/assets/fineart_geometry_20261130" \
  --video-python "$WM_RUNTIME/envs/swift-py311/bin/python" \
  --knots 2 4 6 --out /tmp/fineart_step_review
```

`--video-python` 默认使用当前解释器；分离环境时复用已有 Swift 的 PyAV，不重复安装。输出目录须新建。本条边界 253 / 255 / 257 / 259，共 16 张实录图片；三段结束画面嵌入统一 HTML，证据在 `docs/assets/experiments/fineart_step_evidence.jsonl`。没有调用大模型补标。

此窗口原始 `FineART.action[t] == observation.state[t+1]`，两列都是 14 维位置坐标；action 不是增量。生成方向与独立传感器来源尚未确认，不能用相等证明实机零误差。画面可标注示教场景变化，但不同的新动作没有这条示教的反事实 GT。

## 闭环交互轨迹筛选导出

[`curate_rollout_trajectories.py`](curate_rollout_trajectories.py) 从闭环评测（`sim_closed_loop.py --save-frames`）、`AReaL-v2` 在线 RL rollout 或真机遥操作日志（`TrajectorySink` JSONL）中筛选包含环境反馈适应、人工接管或前瞻重规划的成功多轮轨迹，并导出可直接挂入 SFT `datasets: [{name: chat_files, ...}]` 混训的多模态样本：

```bash
python3 tools/data/curate_rollout_trajectories.py \
  --inputs /path/to/trajectories.jsonl \
  --out-dir /tmp/curated_rollouts
```

输出 `episodes.jsonl`（完整入选回合）、`sft_chat.jsonl`（`messages + images` 训练样本）与分类统计 `summary.json`。

## 路线二：真机状态/原语描述打标与慢思考多任务 SFT 编译

1. **[`annotate_fineart_world_states.py`](annotate_fineart_world_states.py)**：读取 [`export_fineart_annotation_evidence.py`](export_fineart_annotation_evidence.py) 导出的 FineART `before / action / after` 四视角证据，在不篡改任何真实动作数值的前提下生成 `world_state_v1` 状态锚点、接地双臂技能原语与 `transition`，并自动识别静止无变化的伪决策点（支持 `--annotator kinematics` 零 API 纯运动学确定性基线或 `--annotator openai` 强 VLM 打标，支持断点续跑）：

```bash
python3 tools/data/annotate_fineart_world_states.py \
  --evidence /path/to/fineart_evidence.jsonl \
  --out-dir /tmp/fineart_world_states \
  --annotator kinematics
```

2. **[`compile_slow_sft_jsonl.py`](compile_slow_sft_jsonl.py)**：将路线二真机 `world_state_records.jsonl` 与路线三无头仿真 `world_state_records.jsonl` 合流编译为 `DESCRIBE`、`COMPARE`、`PREDICT`、`SLOW ACT` 多任务 SFT 数据集（支持 `--cot-style free | sim | both`），内置五条防泄漏红线硬校验与按 `scene_id / episode_index` 原子划分 `train_sft.jsonl` / `val_sft.jsonl`：

```bash
python3 tools/data/compile_slow_sft_jsonl.py \
  --inputs /tmp/fineart_world_states/world_state_records.jsonl /tmp/bimanual_causal_data/world_state_records.jsonl \
  --out-dir /tmp/compiled_slow_sft \
  --cot-style both
```

## 路线三：无头双臂刚体因果与反事实轨迹合成

[`synthesize_bimanual_causal_traces.py`](synthesize_bimanual_causal_traces.py) 基于 [`wmllm/env/bimanual_code/`](../../wmllm/env/bimanual_code/README.md) 无头 Trossen 双臂 MuJoCo 引擎（仅在首帧 $I_0$、检查点与中途滑移时刻 $I_t$ 稀疏渲染四相机图像，中间全无头分叉），一键生成严格同源配对的自由自然 CoT 与 `<sim>` 探针 CoT 样本：

```bash
python3 tools/data/synthesize_bimanual_causal_traces.py \
  --out-dir /tmp/bimanual_causal_data \
  --episodes-per-scenario 25 \
  --cot-style both
```

输出：
- `sft_free_cot.jsonl`、`sft_sim_cot.jsonl` 与 `sft_chat.jsonl`：直通 `chat_files` SFT 数据源，覆盖一轮多阶段长动作链（`4..11` 步）与多轮检查点 `slow_start_plan`、符合预期时空 `<think>` 快续接 `fast_continuation`、中途滑移重规划 `slow_perturbation_replan` 及同首帧异动作 `counterfactual_predict`（坏动作绝不混入 ACT 监督）；
- `rlvr_manifest.jsonl`：供 `bimanual_direct_free_cot_grpo_smoke.yaml`、`bimanual_causal_swift_grpo_smoke.yaml` 与 `bimanual_causal_areal_smoke.yaml` 在线 RLVR 使用的 `TaskSpec` 清单；
- `world_state_records.jsonl` 与 `summary.json`：带 `fork_group_id` 的世界状态评测记录与防泄漏审计摘要。
