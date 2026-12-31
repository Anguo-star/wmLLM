# wmLLM-Fast、SPAR 与 Fast Action 实验记录

## 实验背景

机器人根据画面、指令和双臂状态生成动作，执行后再看新画面。用真实操作数据微调，能否让它在 RoboTwin 新场景里完成更多任务？

**尚未观察到稳定的任务成功率提升。** 原始 Qwen4 成功 9/100 局，V8、V9、V10 分别成功 11、12、7 局。微调后更常抓住物体，但搬运和放置仍然困难。

## 实验设置与数据配置

- **训练**　主对照使用 Qwen4-35B-A3B。V8–V10 采用全参模式，冻结注意力索引器和 n-gram 嵌入表，训练 3,000 步，每步 192 条，使用 FSDP2、BF16 和 8,192 词元上下文。V8 另有 Qwen3.5-9B 对照。
- **数据**　FineART 占 60%，HY-UMI 占 20%，Honey VQA 占 20%。V8 拆分动作，V9 重建历史并修正开合标签，V10 只调整开合时机。
- **闭环评测**　沿用 nanoAstra 的 RoboTwin paused 模式。50 项任务，每项固定 2 个种子。各模型共用指令、双臂初始状态和首轮三路画面，每局最多 45 轮。

## 评测维度

**RoboTwin 唯一主指标是任务成功率。** 沿用 [nanoAstra 的判分方式](https://github.com/CSCG-FIT/nanoAstra/blob/5a99fb76664c51df95843fda4fa6cbd69e7edc12/scripts/summarize.py)，用环境判定成功的局数除以全部评测局数。同一批任务和种子逐局配对，每个微调模型与自己的初始权重比较。

**辅助分析用于定位短板。** 对比成功变失败、失败变成功的场景，检查接触、抓持、搬运和松爪。验证损失和四项 VQA（共 3,938 题）用来跟踪拟合程度与通用能力。以上指标均不计入成功率。

## 版本迭代与分析

### 实验总对比表

本地评测采用 paused 模式并关闭思考。前六行使用同一批 100 局，末三行来自 [nanoAstra 论文表 1](https://arxiv.org/html/2611.29338v1#S3.T1)。论文每个模型测了 500 局，单独比较。

| 模型 | 版本 | 评测范围 | 任务成功率 |
|---|---|---|---:|
| Qwen4-35B-A3B | 原始权重 | 本地 · 50 × 2 | **9%**（9/100） |
| Qwen4-35B-A3B | V8 · 3,000 步 | 本地 · 50 × 2 | **11%**（11/100） |
| Qwen4-35B-A3B | V9 · 3,000 步 | 本地 · 50 × 2 | **12%**（12/100） |
| Qwen4-35B-A3B | V10 · 3,000 步 | 本地 · 50 × 2 | **7%**（7/100） |
| Qwen3.5-9B | 原始权重 | 本地 · 50 × 2 | **4%**（4/100） |
| Qwen3.5-9B | V8 · 3,000 步 | 本地 · 50 × 2 | **5%**（5/100） |
| Qwen3.5-9B | 原始权重 · 关闭思考 | 论文 · 50 × 10 | **3.2%** |
| Qwen3.5-9B | 原始权重 · 开启思考 | 论文 · 50 × 10 | **8.2%** |
| nanoAstra-9B | 发布权重 · 关闭思考 | 论文 · 50 × 10 | **17.8%** |

**Qwen4**　相对原始权重，V8 多成功 2 局，V9 多 3 局，V10 少 2 局。按任务重采样，三组成功率差的 95% 区间均包含 0。V9 在这批场景中成功率最高，尚不能确认微调带来稳定提升。

**Qwen3.5-9B**　原始权重成功 4 局，V8 成功 5 局。按任务和种子配对，两版成功的场景没有重合。V8 净增 1 局，成功率差的 95% 区间为 −5 至 +7 个百分点，尚不能确认稳定提升。

**论文对照**　关闭思考时，nanoAstra 比原始 9B 高 14.6 个百分点。本地 nanoAstra 只测过[放杯 10 局](#单任务对照)，单独统计。

### 失败分析与数据调整

**9B 的抓持改善带来了多少成功？** 在 40 局有明确平面目标的场景里，原始 9B 与 V8 分别有 1 局、10 局持续抓持，最终都是 0/40。下一轮要检查抓住后能否继续搬到目标位置并松手。

**V10 丢了哪些成功局？** 相比 V9，V10 新增 1 局打开微波炉，失去 6 局，净少 5 局。丢失的 6 局都接触过目标，其中 3 局是按铃、拨开关、按闹钟，只有 1 局出现远距离合爪。仅调整合爪时机很难覆盖这些失败。

**哪些能力值得补数据？** 下表列出待验证的假设。每次只改变一种样本分布，保持训练预算、动作格式和验证集不变。

| 薄弱环节 | 同场观察 | 数据调整方向 |
|---|---|---|
| 抓住后搬运与放置 | 40 局有明确平面目标的任务中，V9、V10 都是 0/40。抓持期间向目标靠近超过 10 毫米的从 10 局降至 3 局。 | **V11 首跑补上一轮图像。P1 单独验证配对采样。** 同一任务配对“仍在途中，继续搬”和“已经到位，可以松爪”的连续示范。 |
| 按压时的夹爪状态 | 按铃的种子 100004 要求右爪闭合。V9 第 2 轮合爪、第 3 轮成功。V10 在第 3–9 轮接触铃，第 21 轮才合爪。 | 单独核查按压前是否有合爪示范。拨开关、按铃和抓取的前置动作不同，按任务分开统计。 |
| 接近时选择合爪时机 | 需要张爪且两版都合过爪的 59 局中，首次合爪时距目标超过 100 毫米且未接触的从 7 局增至 17 局。 | 单独对照远处继续接近与近处合爪的样本，核查接触时机。 |

**如何验收 V11**　以 V9 为基线，先看 1,000 步趋势，再按 3,000 步的同场任务成功率判断。若仅过程指标改善，记录对应能力变化，暂不认定整体进步。[查看 V11 数据、训练配置与评测](#v11-历史图像)

### 各版改动

V1–V7 主要用 Qwen3.5-9B 做放杯和固定输入诊断。V8 起增加 50 项任务，表中 V8–V10 比较 Qwen4 的末步结果。

| 版本 | 改了什么 | 结果与遗留问题 |
|---|---|---|
| [V10](#v10-夹爪时序校准) | 校准夹爪开合时机 | 成功率从 12% 降至 7%。实测再张开从 17/60 增至 20/60。 |
| [V9](#v9-闭环对照) | 用实测轨迹重建历史，补慢开合并截去回弹 | 成功率从 11% 变为 12%。执行更顺利，持续抓持减少。 |
| [V8](#v8-模型对照) | 将接近、开合、后续移动拆成 1–4 步 | Qwen4 成功率 11%，Qwen3.5 成功率 5%。两份训练配置也有差异。 |
| [V7](#v7-数据筛选对照) | 加入 15 万条 HY-UMI 示范 | 千步时 HY-UMI 首步误差从 15.65 降至 13.01 毫米，放杯时手离杯子却更远。 |
| [V6](#v5-失效位置和-v6-对照) | 扩充任务，变换单臂朝向 | 首轮明显靠近的从 2 局增至 6 局，进入 100 毫米内的 4 局随后都退远。 |
| [V5](#v5-失效位置和-v6-对照) | 去掉回位目标，加入历史纠错 | 反复回位从 6 局降至 0 局，但仍常选错手。 |
| [V4](#闭环适配--1000-步) | 过滤微动，加入只读历史 | 第 2–5 轮典型平移从 1.36 增至 10.43 毫米，6 局持续输出回位。 |
| [V3](#semantic--3000-步排查) | 统一动作分段、位移单位和绝对开度 | 放杯动作都能解析，首轮后典型平移仅 1.37 毫米。 |
| [V2](#训练断点与放杯成绩) | 按任务分层采样，打乱 Honey，随机丢弃外部视角 | 验证集覆盖 138 类，1,600 步仍有 150 轮空动作。 |
| [V1](#训练断点与放杯成绩) | 对比普通交叉熵和数字损失 | 首千步仅覆盖 143 类中的 4 类，无法单独判断数字损失的效果。 |

## wmLLM-Fast V1

SPAR SFT 系列止于 SPAR SFT V6。wmLLM-Fast V1 单独立项，使用 `eef_delta_cm_rad_v4`。两款模型均待训练。

**机器人占 98.7% 的包，预计贡献 92.37% 的监督 token。** 全量扫描得到 **6,342,509 个真机窗口**和 **151,015 个校准仿真上下文**，另加去污染的 HoneyDataV2。三路真机保留全部合格窗口，按本体和技能调整重复次数。

| 分组 | 包占比 | 监督 token 占比 |
| --- | ---: | ---: |
| 真机 | 92.0% | 87.61% |
| 校准仿真 | 6.7% | 4.76% |
| 机器人合计 | 98.7% | 92.37% |
| 去污染图文问答 | 1.3% | 7.63% |

[八路分布图](../data/wm_fast_v1.html#distribution) · [真机合爪](../../sft.html#wm-fast-v1-fineart) · [真机松爪](../../sft.html#wm-fast-v1-hyumi) · [LIBERO-90 两步推演](../../sft.html#wm-fast-v1-libero) · [RoboDojo 双臂控制](../../sft.html#wm-fast-v1-robodojo) · [云侧启动](../../sft.html#wm-fast-v1-prepare) · [实验档案](../sft/wm_fast_v1.html#data)

### 八路数据的六维分布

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

### 真机窗口与分层采样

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

### 仿真窗口、评测隔离与问答监督

SPAR-CoSFT-Sim 的 **90,556 个基础窗口**保留完整可见前缀，监督全部 **645,501 个有效轮次**。另加 **60,459 个偏移窗口**，起点错开半窗（4 轮），每窗 8 轮，让跨越原边界的同阶段动作可组成 `actions` 或 `rollout`。两类合计 151,015 个上下文。

CALVIN 有 4,924 个回合，RoboCasa 有 9,278 个回合，LIBERO-90 有 4,483 个回合、90 项训练任务。RoboDojo 的 2,999 条记录对应 2,895 个回合、28 项双臂任务。

33,633 条仿真记录中排除 LIBERO 四套评测的 1,946 条、RoboTwin2 的 9,677 条和 RoboDojo 回放失败的 326 条。接纳 21,684 条成功记录，去重后为 21,580 个回合，共 1,826,286 张内嵌图。LIBERO 只读 `libero/libero_90/*`，跳过 `robotwin2_clean` 和 `robotwin2_rand`。RoboTwin2 与 LIBERO 评测示范混入率均为 0%。

LIBERO-90 外部与腕部画面均水平翻转至正确方向，缩放为 256×256，按任务定义校正左右。抓取点转到法兰后，动作往返误差最大为 0.085 mm。RoboDojo 保留 ARX-X5 原生腕轴，三视角缩放为 480×360。

HoneyDataV2 逐图比对 ERQA、CV-Bench 和 MMMU 的 dHash，剔除命中的对话。`IMAGE_MAX_TOKEN_NUM=512` 时每包约有 10,116 个监督 token。预计监督占比为 **7.63%**，目标严格低于 10%。每个 rank 在最初 20 包后按累计监督量控制，达到 9% 软阈值后交替延后问答包，若下一包会超过 10% 硬上限则改取真机包。

### wmLLM-Fast V1 训练与独立评测

| 模型 | 全参训练 | 独立评测 | 实验档案 |
| --- | --- | --- | --- |
| Qwen3.5-9B | [训练 YAML](../../../configs/training/sft/wm_fast/v1_qwen3_5_9b_fsdp2_bf16_multisource.yaml) | [评测 YAML · TP 1](../../../configs/eval/sft/wm_fast/v1_qwen3_5_9b_fsdp2_bf16_multisource.yaml) | [配置与断点](wm_fast_v1_9b_multisource.html#steps) |
| Qwen3.8-27B | [训练 YAML](../../../configs/training/sft/wm_fast/v1_qwen3_8_27b_fsdp2_bf16_multisource.yaml) | [评测 YAML · TP 4](../../../configs/eval/sft/wm_fast/v1_qwen3_8_27b_fsdp2_bf16_multisource.yaml) | [配置与断点](wm_fast_v1_27b_multisource.html#steps) |

两款模型均用 BF16 全参训练、FSDP2 和 `flash_ce`，关闭思考。每 400 步保存，最多保留 9 份断点。训练内关闭评测，独立作业依次评测第 400、800、1,200、1,600、2,000、2,400、2,800、3,200 步。比较 RoboTwin 和 LIBERO 四套任务的成功率、延迟与非法输出率，同时核对 ERQA、CV-Bench 和 MMMU 得分。

## SPAR V6

**9B 周期评测**　云侧训练 `v0-20261229-200637` 仍在进行，目标为 2,000 步。6 个节点已完成[第 800、1,200 步的 8 项评测](spar_v6_9b_robot_only.html#steps)。RoboTwin 从 3.00% 降至 2.60%，LIBERO 四套件均为 0.00%。ERQA 从 46.00% 降至 43.50%，CV-Bench 从 84.29% 升至 84.37%，MMMU 从 52.44% 降至 50.56%。

**只增加同阶段两步推演，能否改善闭环控制？** V5 和 V6 都只训练 SPAR RoboDesk（`robot_percent: 100`）。同规模实验从相同的 Qwen 原始权重独立启动。两版共享全部 2,684,938 个窗口、16K 装包规则、训练超参和默认单步评测方式。视觉问答只用于评测。

**只改部分控制窗口的末轮。** 在至少三轮的窗口中按 30% 抽样，随机选一个还能观察两次变化的时刻。已知阶段在第二步切换或失效时，整窗保留单步。没有可靠初始阶段的窗口可用纯动作推演。历史仍每轮只回答一个动作，末轮才按“动作、实测变化、动作、实测变化”的顺序回答。[按版本查看样本](../../sft.html#spar-ownership)。

**四步规划保持原样。** 它从同一时刻的图像和状态预测四个开环动作，不看历史、不预测结果。V5、V6 的四步规划、逆动力学与定位共用相同的输入和答案。两步推演则能在控制对话中呈现执行滞后，例如[左臂取笔的三帧读数](../../sft.html#v6-measurements)。

| 在取白板笔时 | 下发的指令 | 下一帧实测变化 |
|---|---|---|
| 第一步 | 左夹爪闭合 7.9 cm | 只闭合 1.1 cm，开度从 7.9 变到 6.8 cm |
| 第二步 | 左臂抬高 5.8 cm，夹爪维持原目标 | 抬高 5.7 cm，开度从 6.8 降到 0.5 cm，又闭合 6.3 cm |

**为什么要分开预测？** 在 22,173 次观测转移中，2,982 条非零夹爪指令有 2,512 条与实测变化相差超过 0.5 cm（84.24%）。这种差异可能来自执行延迟或受阻，仅凭一次读数无法判定接触或抓取成功。训练第二步时模型看到第一步的实测结果，推理时看到预测结果，误差可能累积。主评测用单步 Fast。诊断时可请求两步，执行第一步后重新观察。

**为什么结果里没有转角？** RoboDesk 中有一例，欧拉角从 [−2.55, 0.70, 2.24] 变成 [1.74, 1.20, 0.46]，指令为 [1.15, 1.24, 1.36] rad。把角度差折回 ±π 后得到 [−1.99, 0.50, −1.78] rad，第一项绝对值超过 1.9，按三维旋转（SO(3)）计算的目标姿态与实测姿态误差却只有 0.0035 rad。同一姿态可用不同欧拉角表示。因此 `action` 仍有平移、欧拉角和开度，`outcome` 只监督 x、y、z 与 width 的实测差，按 0.1 cm 取整并省略零值。

**约 95% 的控制轮仍然是单步。** 按种子 42 回放第一个周期的前 128 块，共 8,175 份对话。4,215 个控制窗口中，4,064 个至少三轮，抽中 1,211 个，30 个因阶段切换回退。实际推演 1,181 个，其中 812 个有同一已知阶段，369 个省略阶段。控制图像从 78,708 张减至 65,736 张。

| 同一批控制回答 | 单步 | 两步推演 |
|---|---:|---:|
| 回答轮数 | 20,861（94.64%） | 1,181（5.36%） |
| 计入损失的 token，含结束符 | 1,303,542（85.90%） | 213,980（14.10%） |

**怎样比较？** 两版均训练 2,000 步，每 400 步对照同规模、同进度的权重。关闭思考，V5 使用 `eef_delta_cm_rad_v2`，V6 使用 `eef_delta_cm_rad_v3`，两者默认都请求阶段和一个动作。比较 RoboTwin 和 LIBERO 成功率、非法输出率、延迟及三项问答成绩，同时报告实际窗口数和监督量。[复核抽样与分词](../../sft.html#v6-replay)。

| 模型 | V6 训练 | 独立评测 |
|---|---|---|
| Qwen3.5-9B | [9B 配置](../../../configs/training/sft/spar/v6_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) | [TP 1](../../../configs/eval/sft/spar/v6_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) |
| Qwen3.8-27B | [27B 配置](../../../configs/training/sft/spar/v6_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) | [TP 4](../../../configs/eval/sft/spar/v6_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) |

[并行启动、权重导出与独立评测命令](../../sft.html#v6-prepare)　·　[实验记录](../sft/spar_v6.html#analysis)

## SPAR V5

**9B 训练与评测**　[云侧训练 `v0-20261227-202602`](spar_v5_9b_robot_only.html#steps) 已在 48 卡上完成 2,000 / 2,000 步。独立评测运行中，尚无完整的 8 项成绩。

**实验问题**　去掉数值动作计划、保留可靠的阶段描述，能否减少控制延迟，同时保持非零动作召回率和任务成功率？V4、V5、V6 都只训练 SPAR。V6 在 V5 基础上增加同阶段两步推演。

**整段选择控制指令**　首轮明确标注阶段时，保留原文，即使阶段与整个任务相同。后续仅有动作计划就沿用上一阶段，出现新阶段时更新。若首轮缺失阶段，或任一轮为空或无效，整段只问动作。全部 1,387,569 份控制对话中，68.85% 按指令先写 `subtask` 再写 `action`，31.15% 只写 `action`。[六份原图与问答](../../sft.html#v5-samples)覆盖这两种指令和三类辅助任务。

**监督边界**　审计的 6,411,091 轮非空 `<think>` 中，223,460 轮写了 `hold position.`，却有非零增量。[抓杯入袋第 7 轮](../../sft.html#v5-last)就有六个右臂增量。V5 保留真实动作，移除推理正文、数值计划和 Markdown 围栏。

| 版本 | 每轮助手上下文，标签为 −100 | 监督到结束标记 |
|---|---|---|
| V4 · `eef_delta_cm_rad_v1` | 助手头和 `<think>\n` | 推理余文、闭合标记、带围栏的稀疏 JSON 和 `<\|im_end\|>` |
| V5 · `eef_delta_cm_rad_v2` | 助手头和空前缀 `<think>\n\n</think>\n\n` | 紧凑 JSON（含指令要求的 `subtask`）和 `<\|im_end\|>` |

逐轮分词并计入每轮结束符，**全库监督 token 减少 170,802,290（20.38%）**。Qwen3.5-9B 和 Qwen3.8-27B 的分词器在全部 211 个分片上得到相同的 V5 计数。图像和实测状态仍作上下文，不计入下表。

| 按 V5 指令分组 | 对话数 | 回答轮数 | V4 监督 token | V5 监督 token | 降幅 |
|---|---:|---:|---:|---:|---:|
| 控制 · 阶段与动作 | 955,347 | 5,936,384 | 537,646,325 | 405,631,931 | 24.55% |
| 控制 · 纯动作 | 432,222 | 2,664,206 | 150,972,640 | 132,205,522 | 12.43% |
| 四步规划 | 460,707 | 460,707 | 90,372,407 | 87,147,458 | 3.57% |
| 逆动力学 | 782,776 | 782,776 | 54,738,257 | 38,373,516 | 29.90% |
| 2D–3D 定位 | 53,886 | 53,886 | 4,279,619 | 3,848,531 | 10.07% |
| 全库 | 2,684,938 | 9,897,959 | 838,009,248 | 667,206,958 | 20.38% |

V5 统一使用 `enable_thinking: false`，训练设置 `add_non_thinking_prefix: true`。例如 `{"subtask":"Reach the cup","action":{"left_arm":{"x":2}}}` 表示左臂的 x 坐标增加 2 cm。角度沿用欧拉角弧度，夹爪增量用 cm。省略项补零。全零时按指令回答 `{"subtask":"Reach the cup","action":{}}` 或 `{"action":{}}`。

三类单轮辅助任务共 1,297,369 份，监督 token 从 149,390,283 降至 129,369,505，减少 13.40%。三类回答均不带阶段。四步规划把四个增量对象按顺序放入 `actions` 数组，保持时保留对应的 `{}`。逆动力学只给 `action`。定位在 `action` 外另给 `current_point_2d` 和 `target_point_2d`，保留零坐标。

**机器人评测**　LIBERO 与 RoboTwin 默认要求 `subtask` 和 `action`。缺少任一字段、阶段为空、非空推理和围栏均判为非法。历史保留完整 JSON，执行时只取 `action`。9B 显式补历史空前缀，27B 由模型模板补齐。

**数据与运行**　使用 [V5 索引命令](../../sft.html#v5-prepare) 校验 211 个分片，写入 `SPAR-SFT-RoboDesk/v5/index.json`。读取器 `spar_v5` 每 64 份对话一块，各卡独立装入 16K 包。两种模型均训练 2,000 步，预热 60 步。每 400 步保存断点，单独导出评测。对照相同步数时，也要报告实际消耗的对话数和监督长度。

| 模型 | 纯 SPAR 训练 | 独立评测 |
|---|---|---|
| Qwen3.5-9B | [9B 配置](../../../configs/training/sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) | [TP 1](../../../configs/eval/sft/spar/v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) |
| Qwen3.8-27B | [27B 配置](../../../configs/training/sft/spar/v5_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) | [TP 4](../../../configs/eval/sft/spar/v5_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) |

**验证范围**　两款模型的真实处理器均已核对三轮控制的 Swift 训练输入和推理模板，包含历史回复、当前生成前缀和图像占位符。另用还原对话及原图核对两种指令的监督区间和 16K 装包。闭环速度和成功率仍待实测。

## SPAR V4

**纯 SPAR 增量控制基线。** [9B 配置](../../../configs/training/sft/spar/v4_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) 和 [27B 配置](../../../configs/training/sft/spar/v4_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) 都读取公开机器人对话，无额外本体加采。保留上游 `<think>`、代码围栏和逐轮动作，按 `eef_delta_cm_rad_v1` 精确省零。训练模板关闭自动思考，评测机器人时开启思考以提供起始标记。[审核真实样本与监督边界](../../sft.html#v4-samples)。

### 9B 第 400、800 与 2,000 步校准后评测

<span id="results-9b-第-400-步与第-800-步评测"></span>校准坐标、手腕朝向和相机后，同一断点的 RoboTwin 成功率在第 400 步从 1.20% 升至 4.40%，第 800 步从 2.00% 升至 3.80%。第 2,000 步为 **4.80%（24/500）**，比 9B 基线多成功 2 局。

| 评测集 | [Qwen3.5-9B Base](baseline_9b.html#steps) | V4 9B（400 步） | V4 9B（800 步） | [V4 9B（2,000 步）](spar_v4_9b_robot_only.html#steps) |
|---|---:|---:|---:|---:|
| RoboTwin 500 | 4.40%（22/500） | 4.40%（22/500） | 3.80%（19/500） | **4.80%（24/500）** |
| LIBERO Spatial / Object / Goal / 10 | 各 0.00% | 各 0.00% | 各 0.00% | 各 0.00% |
| ERQA | 45.75% | 35.50% | 32.25% | **33.00%** |
| CV-Bench | 87.19% | 84.75% | 84.24% | **83.98%** |
| MMMU | 57.44% | 53.22% | 51.78% | **52.56%** |

**LIBERO 四套件均未成功。** 校准前第 800 步在 Goal 成功的 1 局（0.20%）未复现。纯 RoboDesk 含单臂 Franka 样本，但没有覆盖 LIBERO 式桌面和厨房任务中密集的夹爪开合事件。V4 每轮只执行一步，基线可用预设朝向并连续走多步。训练数据和动作协议各自的影响仍需单独验证。

**推理延迟**　基线关闭思考，V4 在输出动作前先生成一段简短推理，延长了机器人等待指令的时间。汇总报告只列出各项评测的总耗时，无法据此算出单次动作增加了多少延迟。

**校准前的轨迹**　第 400 步在 RoboTwin 的 22,431 轮中没有解析失败或空动作。第 400 至 800 步，单臂运动未达标率从 76.12% 降到 43.91%，发出闭爪指令的局数从 90 增至 193。两次成功的场景没有重合。

**校准前手臂受阻后容易重复动作。** RoboTwin 中，所有收到运动指令的手臂都几乎没动时，下一轮重复同一动作的比例在第 400、800 步分别为 **88.30%、65.74%**。LIBERO 第 400 步在目标受阻且手臂和夹爪几乎没动时，这一比例为 **90.56%（20,843 / 23,015）**。

**坐标与相机校准** RoboTwin 使用底座中点、指尖位置和无刻度头顶图。LIBERO 按场景读取 Panda 底座，迎面相机中 +x 向下、+y 向右。模型看到的末端位置从 `grip_site` 沿手腕局部 +z 反向回退 9.65 cm 到法兰，执行时用目标姿态补回偏移，避免转腕引入额外位移。

预热 10 步后，全开读数可能为 7.7446 cm，按一位小数会显示 7.7 cm。仅当驱动目标全开、双指均接近外限且无外部接触时，向模型报告 8.0 cm。受阻或夹持时保留实测反馈。两种环境都沿用原执行预算，受阻后提供新观测。

V4、V5、V6 共用校准后的物理转换，各用同名评测配置。保留原路径与启动参数，`resume: true` 会重跑指纹失效的分片。仅 LIBERO 变化时，已完成且校验通过的 RoboTwin 和问答分片可直接复用。[查看校准前后对照、训练分布与重启命令](spar_v4_eval_alignment_rca.md)。

### 9B 纯 SPAR 验证

每步最多 1,296 个 16K 包，共训练 2,000 步，预热 60 步，每 400 步保存完整续训断点，最多保留 5 份。两种模型都关闭自动评测。

纯 SPAR 训练的 100% 只说明每个目标都来自机器人。机器人输入仍含相机图像、实测状态和指令，目标占输入的 10.28%。2,000 步共有 13,473,712 次对话抽取和 49,670,185 个回答。3,883 份对话被读取四次，2,628,150 份五次，52,905 份六次。每次保存前各卡写入已消费数据的位置。

| 独立评测断点 | 累计输入 token | 累计监督 token | 每份对话平均读取 |
|---|---:|---:|---:|
| 400 | 81.82 亿 | 8.41 亿 | 1.004 次 |
| 800 | 163.64 亿 | 16.82 亿 | 2.007 次 |
| 1,200 | 245.46 亿 | 25.23 亿 | 3.011 次 |
| 1,600 | 327.28 亿 | 33.64 亿 | 4.015 次 |
| 2,000 | 409.09 亿 | 42.05 亿 | 5.018 次 |

上述数字来自固定索引的 48 卡数据回放。按更新步数保存，单个断点不保证每份对话都恰好增加一次。分别从前四个断点恢复读取到第 2,000 步，累计核对 5,184,000 个包。各卡的对话顺序和后续断点游标均与连续读取一致。这项检查只覆盖数据读取。

**自然分布的实际覆盖**　按 48 个读取进程和 2,000 步完整回放，用实际分词长度逐包统计。打乱 42,054 个数据块，块内再打乱对话。第 400 步已读取 2,679,700 份不同对话，全程覆盖 2,684,938 份。相对 V4 全库遍历一次，六个来源各自的输入占比变化均小于 0.008 个百分点，11 个本体各自的变化均小于 0.005 个百分点。双臂占监督的 82.69%，AgiBotWorld 单一来源占监督的 45.48%。保留了来源的规模差异。

| 2,000 步实际抽取 | 读取次数占比 | 输入 token 占比 | 监督 token 占比 |
|---|---:|---:|---:|
| 多轮控制 | 41.32% | 62.39% | 65.68% |
| 旋转增强 | 10.36% | 15.67% | 16.50% |
| 四步规划 | 17.16% | 6.84% | 10.79% |
| 逆动力学 | 29.15% | 14.64% | 6.53% |
| 2D–3D 定位 | 2.01% | 0.47% | 0.51% |

**适用范围**　每条控制对话有多轮问答，控制与旋转增强合计占监督的 82.17%。这版优先验证控制能力。逆动力学和定位的回答较短，需要分别报告分项结果。表中百分比独立四舍五入。

**云端训练与独立评测**　V4 9B 从 `v0-20261225-173340` 的第 800 步断点续训，`v1-20261226-155851` 已完成 2,000 / 2,000 步。第 400、800 和 2,000 步均已按[同名评测配置](../../../configs/eval/sft/spar/v4_qwen3_5_9b_fsdp2_bf16_spar_only.yaml)完成校准后的 8 项独立评测。[实验记录](../../team/data_and_training.xlsx)列出第 2,000 步成绩，校准前的两份报告保留在 `_not_aligned` 目录。

早期的[混合采样回放与吞吐记录](spar_sampling_history.md)仅供追溯。V4、V5、V6 均只训练机器人数据。

### SPAR 的定位题占多少

机器人 2D–3D 定位同时预测夹爪当前像素点、目标像素点和三维增量动作。[公开生成示例](https://github.com/manyuan97/spar/blob/main/spar/data_engine/robodesk.py#L1128-L1186) 要求相机内外参可用，且轨迹未做旋转增强。从可选动作中随机试最多四个，首个两帧投影都有效的候选生成一道题，然后停止。[公开装包示例](https://github.com/manyuan97/spar/blob/main/spar/data_engine/cpt_packer.py#L481-L508) 统一打包机器人文档，再按机器人和 VLM 两条流分配，没有给该题型单独加权。[默认训练脚本](https://github.com/manyuan97/spar/blob/main/examples/train/stage1_cpt/run_cpt.sh#L17-L25) 的 `EEF_SELECTION` 为空，`EEF_RATIO` 为 0.35。[训练读取器](https://github.com/manyuan97/spar/blob/main/spar/training/cpt_dataset.py#L120-L144) 可以按行选择数据，只有机器人流时其份额为 100%。

| 同一份公开库，各遍历一次 | 定位题数 | 占机器人文档 | 占机器人输入 | 占机器人监督 |
|---|---:|---:|---:|---:|
| SPAR 原格式 | 53,886 | 2.007% | 0.392% | 0.384% |
| V4 本地格式 | 53,886 | 2.007% | 0.468% | 0.511% |

本地逐分片核对，这些题全部来自 DROID。V4 保留全部点坐标，坐标为零也照写。定位监督从 5,858,848 个 token 缩短到 4,279,619 个，其他任务缩短更多，因此其相对占比反而上升。

[论文 §2.3](https://arxiv.org/html/2612.22941v1#S2.SS3) 的 15% 指 VLM 内的二维指点与定位，按 65% 配比折算为总配方的约 9.75%。它与机器人轨迹中的标定定位题分开统计。[论文 §3.1](https://arxiv.org/html/2612.22941v1#S3.SS1) 还按阶段调整本体采样。公开库占比无法还原全量训练的精确任务权重。9B 纯 SPAR 验证使用上述机器人题的自然频率，未引入 VLM 指点数据。

### 为什么多轮控制变短

**每份控制对话仍有平均 6.20 次观测和 18.53 张图。** 全量还原后逐文档核对，图像、状态文本和顺序均未改变。每份控制对话平均少 411.30 个 token，其中监督少 380.15 个，系统指令少 32.16 个，其余模板边界增加约 1 个。IDM 和定位的系统指令较长，整条输入反而增长。

| 任务 | 文档数 | SPAR 总长 → V4 总长 | SPAR 监督 → V4 监督 | 视觉 token，前后相同 |
|---|---:|---:|---:|---:|
| 逐观测控制 | 1,109,387 | 4,995.96 → 4,584.66 | 876.26 → 496.11 | 2,604.76 |
| 旋转增强 | 278,182 | 5,003.50 → 4,591.78 | 877.51 → 496.94 | 2,606.56 |
| 原生四步规划 | 460,707 | 1,276.90 → 1,209.59 | 437.26 → 196.16 | 418.98 |
| 逆动力学 | 782,776 | 1,432.08 → 1,524.43 | 129.25 → 69.93 | 836.79 |
| 2D–3D 定位 | 53,886 | 630.52 → 707.32 | 108.73 → 79.42 | 140.00 |
| 全库按文档平均 | 2,684,938 | 3,231.95 → 3,036.27 | 567.87 → 312.11 | 1,664.98 |

**动作表示**　对 11,280,080 步的 142,781,737 个分量逐项比对，省掉 68,515,664 个零值后全部能还原。未对小量设阈值，原数据没有整步全零的动作。JSON 正文从 12.148 亿 token 降至 5.281 亿，减少 56.53%。仅去空格时为 8.993 亿。单独对齐 V3 可匹配的 2,926,373 步控制和旋转动作，去掉外围文字和多步包装，V3 原语平均 52.92 个 token，V4 为 46.55 个，再少 12.03%。

**完整输入**　全库 9,897,959 轮、31,799,367 张图。211 个图像文件共 814,847,751,614 字节，逐文件 SHA-256 与下载记录全部吻合。机器人监督由 15.247 亿降至 8.380 亿 token，含图像的总长度从 86.776 亿降至 81.522 亿，减少 6.05%。保留全部原短推理与每轮结束符。文档长度中位数 1,840，P99 为 7,374，最长 9,372。若沿用 8K 上限会超长 242 份，16K 可完整容纳。两款模型各抽 544 份真实对话、2,378 个回答，用训练模板核对分词、掩码、解码和组批。

### 八卡训练效率

单机 8 张 H800，每卡每次前后向一个 16K 包，累积 27 次，每步 216 包。正式 48 卡的单步上限为 1,296 包。单机步时不能直接当作跨机实测。

| 模型与窗口 | 实际输入 token | 包填充 | 平均每步 | 每卡 token/秒 | 单卡显存峰值 |
|---|---:|---:|---:|---:|---:|
| 9B 纯 SPAR · 全部 10 步 | 34,087,781 | 96.32% | 83.95 秒 | 5,075 | 45.65 GiB |
| 9B 纯 SPAR · 第 2–10 步 | 30,672,427 | 96.30% | 81.39 秒 | 5,234 | 45.65 GiB |

共读 11,401 份对话，逐步输入 token 数与排程回放的差值均为 0。10 步测试关闭保存、外部上报和评测，预热 1 步。

### 训后评测各自衡量什么

**同一 checkpoint 在两条入口使用相同动作接口。** 训练 YAML 的 `evaluation` 与独立 [评测配置](../../../configs/eval/sft/spar) 共用任务解析和模型协议检查。V4 的 [9B](../../../configs/eval/sft/spar/v4_qwen3_5_9b_fsdp2_bf16_spar_only.yaml) 使用 TP 1，[27B](../../../configs/eval/sft/spar/v4_qwen3_8_27b_fsdp2_bf16_spar_only.yaml) 改用 TP 4。按 [版本表](../../sft.html#spar-eval) 核对训练数据、模型规模与评测接口。

| 任务 | 模型收到什么 | 评测衡量什么 |
|---|---|---|
| RoboTwin · 50 项 × 10 局 | 双臂实测位姿和夹爪宽度、标定全景、两张腕图 | 在 nanoAstra 选取的固定任务、种子和判定规则下完成双臂操作的能力 |
| LIBERO · 四个套件各 500 局 | Panda 末端实测位姿、夹爪宽度、外部图和腕图 | 单臂迁移能力。适配器将模型目标转换成逐控制周期的 OSC 动作 |
| ERQA、CV-Bench、MMMU | 各任务原生图文问答 | 与初始模型比较空间理解和通用能力保留情况 |

**模型如何回答**　V1/V2 给 `progress` 和单步 `steps`。V3 给 `subtask` 和当前阶段的 `actions`，失败会中止序列并重新观察。V4 和 V5 按训练中的控制题作答，用厘米与欧拉角弧度增量更新实测值，夹爪也是厘米增量。缺项补零。保持位置时，V4 给空对象，V5 给 `{"subtask":"...","action":{}}`。模型每轮一个目标，历史最多保留三个有效问答及对应图片。四步规划单独监督。两个环境使用贪心解码，V1/V2、V4 和 V5 最多生成 512 个 token，V3 为 1,536 个。评测时由环境裁定成功。与 nanoAstra 的原生成绩对比时要注明提示、策略、历史和解码差异。

**为什么不能直接套用原解析器**　从 155 个双臂分片各取首份控制或旋转增强对话，1,129 个真实 V4 答案均可还原。相同文本交给 nanoAstra 的 `parse_reply` 和 `parse_steps` 均返回空步骤。另抽 AgiBot、DROID 两种本体的真实回答，三套接口正确配对通过 678/678，交叉错配拒绝 1,356/1,356。格式可解仍要检查漏报非零分量、静止分量误动、夹爪开合方向和真实成功率。

**验证边界**　按训练版本与模型规模检查独立评测配方、训练内评测任务和权重元数据。两条入口应使用相同模型协议，跨版本或模型规模不符时拒绝启动。预检通过不能代替真实闭环评测。

## SPAR V3

**按子任务组织多轮对话，能否让模型更好地利用执行后的新观测？** SPAR 与上表的 Fast Action 分别编号。两版均用 Qwen3.8-27B，按样本抽取 90% SPAR、10% Honey VQA。V3 用整体指令和当前观测回答 `subtask` 与 `actions`，在子任务切换后提供新的图像和状态。每轮回答及其结束符都参与交叉熵监督。

| 配方 | 控制与未来动作的监督 | 运行状态 |
|---|---|---|
| [SPAR V2](../../../configs/training/sft/spar/v2_qwen3_8_27b_fsdp2_bf16_spar_honey_vqa.yaml) | 用动作概述填 `progress`，再输出 `steps` | 云端 6 节点 × 8 卡，全局批量 192。第 0 步 RoboTwin 资产预检失败，成功率缺测。 |
| [SPAR V3](../../../configs/training/sft/spar/v3_qwen3_8_27b_fsdp2_bf16_spar_honey_vqa.yaml) | 每轮预测同一阶段的连续动作。单轮只补阶段中途未覆盖的起点 | 48 张 H800 训满 3,000 步，耗时 11 小时 26 分。训后 RoboTwin 初始化时读到打包机上的 cuRobo 路径，未完成任何一局。已修正资源解析，分数待测。 |

**云端训练基线**　六节点日志共 915,878,169 个输入 token 槽位，每条平均 1,590 个。每步平均 13.73 秒，其中前后向含通信与同步约 13.43 秒，取数等待约 0.037 秒。统计不含训后评测。

### 哪些观察会成为训练输入？

[转钥匙的真实样本](../../sft.html#v3-decisions)中，第一轮从 t0 看图并预测两步，第二轮从 t2 看新图并预测四步。t1、t3、t4、t5 分别独立预测该阶段的剩余动作。普通控制有 375,392 条对话、496,580 个阶段起点和 1,843,347 个阶段中途起点。控制与续接的起点互斥，动作序列仍有重叠。每条对话最多 4 个阶段，动作数按有效记录确定，开合夹爪不会截断。

机器人内部按样本分配给阶段控制 51.8%（含转轴增强 10.4%）、中途续接 17.1%、IDM 29.1%（原生 24.1%、相邻观测 5%）、DROID 定位 2%。[数据和权重](../../sft.html#spar-v3-counts)共 8,896,627 条候选，复用同一记录的不同题型单独计数。按全局批量 192 估计，LET 和 Galaxea 的部分控制流需要再读一遍。其他流不会同步重置。

**监督核验**　用 Qwen3.8-27B 模板从 66 路机器人数据各取一条，12 条包含多轮。78 个回答分别有一个受监督的 `<|im_end|>`，包括中间轮。全部 77 条四轮对话共 308 次回答，结束符均参与监督，最长对话 3,835 token。另按配方混读 256 条，每批 4 条，核验图像顺序、监督区间和填充，跳过 0 条。详见[监督色块与原文](../../sft.html#loss-mask)。

### 下一状态能靠命令猜中吗？

从 211 个普通控制分片各取前 100 段，按单臂保留有新开合目标及后继实测的 14,603 次。分片编号能被 5 整除的 2,909 次用于核对，其余 11,694 次用于统计常见答案。每只手的变化方向、开度区间和目标偏差全部相符才计对。

| 无图基线 | 正确手次 | 命中率 |
|---|---:|---:|
| 假设开度不变 | 11 | 0.38% |
| 假设立刻到达目标 | 434 | 14.92% |
| 按本体、手别和命令猜最常见描述 | 2,546 | 87.52% |

第三种方法没有读取图像和当前状态。开度变化能反映执行延迟，无法直接证明物体被提起或脱手。这个核对按分片留出，不能保证轨迹独立，命中率也不代表模型成绩。

**V3 暂不监督未来状态。** 在 121,188 个能观察到下一阶段起点的普通控制阶段中，只用起点状态和专家动作，110,061 个阶段的主要平移方向与是否转动可以复算吻合（90.82%）。若强制要求存在后续阶段，能保留的多轮对话将从 115,723 条降到 5,397 条。动作回答去掉 `expected_change`，也不单独训练坐标预测或夹爪文字 `result`。后续只用经过核验的物体交互结果，如物体是否随手上升、滑落或重新获得支撑。未来证据仅用于制作答案。

### 如何判断多轮与续接是否有用

- **阶段历史**　用相同的观测、指令和监督动作，对照保留真实历史、去掉历史和打乱历史图像。分别检查阶段切换、开合时机和重复动作。
- **中途续接**　固定整体训练预算，比较是否混入阶段中途起点，分开报告正常阶段起点与阶段中断后的表现。开环专家示范无法直接证明失败恢复能力。
- **任务标识**　固定数据、回答格式和训练预算。一组在训练和推理时都在线加入[任务标识](../../sft.html#spar-v3-markers)，另一组都不加。普通问答始终不加标识。比较回答格式错误率和标识回显率。
- **离线核验**　先用外部可核验的轨迹边界划分训练集和测试集，避免随机拆分公开打包行造成同轨迹泄漏。只给当前观测和允许的历史，隐藏未来图像与状态。按手核对下一次实测的平移方向、旋转和开合，分别报告分类准确率和缺测率。阶段切换由相邻两轮的 `subtask` 推断。上述两片四轮窗内有上一轮且参与监督的 14,175 轮中，仅 957 轮（6.75%）切换阶段。全猜延续也有 93.25% 准确率，因此另报切换类的精确率、召回率和 F1。
- **闭环验收**　固定任务和种子，配对比较成功率、动作解析率及首个可执行动作的延迟中位数和 P95。按有无新夹爪命令分组复核开合方向与闭环表现，单列实测发生变化时的方向准确率，防止始终预测不变也得高分。
- **普通问答**　让底模、V2、V3 看同一画面，分别给出控制指令、开放问题和指定格式的题目。检查过滤前的原始回复，统计动作 JSON 合规率、问答误用机器人动作格式的比例和按题作答的格式合规率。按题意输出的 JSON 算合规，夹带机器人动作字段另计。另报 ERQA、CV-Bench 和 MMMU 得分。

**完成判断**　[SPAR 对话核查](../../sft.html#v3-end)没有找到独立的任务成功真值。用有环境判定或人工核验的动作后观测单独监督停止决策，区分已完成、尚未完成和证据不足。连续相同状态、窗口切换、夹爪停止运动均不能替代成功判定。评测时同时记录提前停止率和完成后漏停率。

**评测边界**　V3 的评测任务保留在训练配置的 `evaluation` 中，使用 `spar_actions_v3`。给定 [ROBOT_CONTROL]、当前本体实测状态和相机图像，回答 `subtask` 与 `actions`。执行完整序列后重新观察，遇到失败则提前停止该序列。此前按原生接口启动的运行不能当作这套接口的结果。[对照各版本配置](../../sft.html#spar-eval)。

## 附录 · 数据、配置与复现

### 数据目录与训练配置

2026-12-22 复核 · [SwanLab 项目](https://swanlab.cn/@ag666/wmLLM) · [训练日志](training_log.jsonl) · [数据构建](../../../tools/data/README.md)

动作数据根目录为 `$DATA_DIR/processed/llm_wm/`。表中列出相对路径，验证列的目录下读取 `test/validation.jsonl`。Honey 路径为 `$DATA_DIR/HoneyDataV2/Honey-Data-V2`。旧实验实际采样、恢复点和评测范围见[训练断点与放杯成绩](#训练断点与放杯成绩)及[日志与评测路径](#日志与评测路径)。

| 版本 | 训练配置 | FineART | HY-UMI | 验证数据 |
|---|---|---|---|---|
| V1 | [CE](../../../configs/training/sft/fast_action/v1_qwen3_5_9b_fp8_fineart_honey_vqa.yaml) · [数字损失](../../../configs/training/sft/fast_action/v1_qwen3_5_9b_fp8_fineart_honey_vqa_num_loss.yaml) | `fineart_fast` | — | `fineart_fast` |
| V2 | [分层](../../../configs/training/sft/fast_action/v2_qwen3_5_9b_fsdp2_bf16_fineart_honey_vqa_num_loss.yaml) | `fineart_fast` | — | `fineart_fast` |
| V3 | [语义](../../../configs/training/sft/fast_action/v3_qwen3_5_9b_fsdp2_bf16_fineart_semantic_honey_vqa_num_loss.yaml) | `fineart_semantic/train` | — | `fineart_semantic` |
| V4 | [闭环](../../../configs/training/sft/fast_action/v4_qwen3_5_9b_fsdp2_bf16_fineart_closed_loop_honey_vqa_num_loss.yaml) | `fineart_closed_loop/train` | — | `fineart_closed_loop` |
| V5 | [纠错](../../../configs/training/sft/fast_action/v5_qwen3_5_9b_fsdp2_bf16_fineart_recovery_honey_vqa_num_loss.yaml) | `fineart_recovery/train` | — | `fineart_recovery` |
| V6 | [朝前](../../../configs/training/sft/fast_action/v6_qwen3_5_9b_fsdp2_bf16_fineart_arm_frame_honey_vqa_num_loss.yaml) | `fineart_arm_frame/train` | — | `fineart_arm_frame` |
| V7 | [全量](../../../configs/training/sft/fast_action/v7_qwen3_5_9b_fsdp2_bf16_fineart_hy_umi_honey_vqa_num_loss.yaml) · [LoRA](../../../configs/training/sft/fast_action/v7_qwen3_5_9b_lora_bf16_fineart_hy_umi_honey_vqa_num_loss.yaml) | `fineart_arm_frame/train` | `hy_umi/train` | `fineart_arm_frame` |
| V8 | [Qwen3.5](../../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) · [Qwen4](../../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | `fineart_events/train` | `hy_umi_events/train` | `fineart_arm_frame` |
| V9 | [Qwen4](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) | `fineart_transitions/train` | `hy_umi_transitions/train` | `fineart_transitions`、`hy_umi_transitions` |
| V10 | [Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | `fineart_aligned/train` | `hy_umi_aligned/train` | `fineart_transitions`、`hy_umi_transitions` |

V1–V6 的训练配置按 FineART 与 Honey 80% / 20% 混合。V7 起按 FineART、HY-UMI、Honey 60% / 20% / 20% 混合。V8 仍使用旧标签的 1,920 条 FineART 验证样本。V9、V10 使用同一份 V9 验证数据，两个动作源各 1,920 条。跨验证集的损失不能直接比较。

### 评测复现

[nanoAstra 论文第 3 节](https://arxiv.org/html/2611.29338v1#S3) 报告以下结果。我们用 RoboTwin paused 成功率比较任务表现，另跟踪四项 VQA。其余项目仅列论文口径。

| 评测项目 | 论文指标与范围 |
|---|---|
| RoboTwin 随机场景（表 1） | 50 项任务，每项 10 局。统计任务成功率。 |
| 推理与执行（表 2） | 单次推理时延、平均指令数、动作耗时、推理时延与动作耗时之比。 |
| 实时执行（表 3） | 每项 5 局。比较 blocking 与 streaming 的成功率、每轮等待时长和空闲时间占比。 |
| RoboDojo Open（表 4） | 8 项任务 × 10 个种子 × 每种子 5 次。分别报告成功率与任务进度分。 |
| 训练监控（图 7） | 训练损失、MMMU、ERQA、CV-Bench 2D 和 3D 准确率。 |

- **模型与采样**　nanoAstra 代码版本 `5a99fb76664c51df95843fda4fa6cbd69e7edc12`，按任务文件名排序，用 `random.Random(20261217)` 打乱并逐任务从前 10 个种子抽一个。第二组用 `random.Random(20261218)` 按相同顺序从各任务余下的 9 个种子抽取。使用 paused 模式，温度 0.6、top_p 0.95、top_k 20。
- **逐局对齐**　核对任务、种子、指令、双臂状态、首轮提示和三张图。原始 Qwen4 的 100 局中，有 94 局能直接核对目标物初始坐标，另 6 局缺少场景记录，均已从抓持对照中排除。保留仿真环境判定的成败，另在双方都没有专家回放警告的场景复核。按任务整体重采样 10,000 次，每次保留该任务的全部共同种子，随机种子为 20261219。
- **结果归档**　`$WM_RUNTIME/eval/runs/fast_action_paired100_20261219/` 下，`plans/s1.json` 和 `plans/s2.json` 是抽样清单。`verified-1400/` 下的 `episodes.csv`、`summary.csv` 和 `pairs.csv` 分别是逐局结果、断点汇总和配对差异。复算时固定这份快照。
- **原始 Qwen3.5-9B**　使用 `$MODELS_DIR/Qwen/Qwen3.5-9B` 发布权重，与 V8 的 9B 同用 SGLang、单卡推理、关闭思考、16,384 词元上下文。权重校验信息见 `weights/raw_q35.json`。归档中 `raw` 指原始 Qwen4，`raw_q35` 指原始 9B，`v8_q35_3000` 指微调后的 9B。

### 训练断点与放杯成绩

每行记录一次评测，包含未保存权重的验证点。版本链接配置，实验 ID 链接 SwanLab。放杯子和有效动作轮数仅统计固定 10 局。横线表示未测或无可比记录，0/10 表示跑完后没有成功。[50 项闭环对照](#v9-闭环对照)另列。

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
| [V8 Qwen3.5](../../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 0 | [840amgc8](https://swanlab.cn/@ag666/wmLLM/runs/840amgc8) | — | — | 46.33 / 46.75 / 82.19 / 92.42 | — | — |
| [V8 Qwen3.5](../../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 500 | [840amgc8](https://swanlab.cn/@ag666/wmLLM/runs/840amgc8) | 1.4574 | 1.6701 | 54.56 / 48.00 / 76.01 / 89.50 | 0/10 | 450/450 |
| [V8 Qwen3.5](../../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 1000 | [840amgc8](https://swanlab.cn/@ag666/wmLLM/runs/840amgc8) | 1.5626 | 1.6526 | 55.56 / 45.00 / 79.23 / 89.75 | 0/10 | 450/450 |
| [V8 Qwen3.5](../../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 1500 | [840amgc8](https://swanlab.cn/@ag666/wmLLM/runs/840amgc8) | 1.5821 | 1.6296 | 54.67 / 47.50 / 77.86 / 89.92 | 0/10 | 450/450 |
| [V8 Qwen3.5](../../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 2000 | [840amgc8](https://swanlab.cn/@ag666/wmLLM/runs/840amgc8) | 1.6415 | 1.5937 | 56.33 / 47.75 / 77.48 / 89.92 | 0/10 | 450/450 |
| [V8 Qwen3.5](../../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 2500 | [840amgc8](https://swanlab.cn/@ag666/wmLLM/runs/840amgc8) | 1.7029 | 1.6166 | 57.78 / 47.75 / 78.96 / 89.92 | — | — |
| [V8 Qwen3.5](../../../configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 3000 | [840amgc8](https://swanlab.cn/@ag666/wmLLM/runs/840amgc8) | 1.6990 | 1.6062 | 57.56 / 50.50 / 78.85 / 90.33 | — | — |
| [V8 Qwen4](../../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 0 | [cj3huy9d](https://swanlab.cn/@ag666/wmLLM/runs/cj3huy9d) | — | — | 41.56 / 50.25 / 82.06 / 94.25 | — | — |
| [V8 Qwen4](../../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 500 | [cj3huy9d](https://swanlab.cn/@ag666/wmLLM/runs/cj3huy9d) | 1.3715 | 1.5905 | 60.44 / 55.75 / 80.94 / 93.17 | — | — |
| [V8 Qwen4](../../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 1000 | [cj3huy9d](https://swanlab.cn/@ag666/wmLLM/runs/cj3huy9d) | 1.3780 | 1.5691 | 62.33 / 53.25 / 82.70 / 94.25 | — | — |
| [V8 Qwen4](../../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 1500 | [cj3huy9d](https://swanlab.cn/@ag666/wmLLM/runs/cj3huy9d) | 1.4368 | 1.5758 | 62.22 / 52.75 / 81.90 / 93.67 | 0/10 | 450/450 |
| [V8 Qwen4](../../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 2000 | [cj3huy9d](https://swanlab.cn/@ag666/wmLLM/runs/cj3huy9d) | 1.4845 | 1.5477 | 61.67 / 53.25 / 81.70 / 92.50 | — | — |
| [V8 Qwen4](../../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 2500 | [cj3huy9d](https://swanlab.cn/@ag666/wmLLM/runs/cj3huy9d) | 1.5223 | 1.5696 | 62.00 / 51.50 / 81.82 / 92.75 | — | — |
| [V8 Qwen4](../../../configs/training/sft/fast_action/v8_qwen4_35b_a3b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) | 3000 | [cj3huy9d](https://swanlab.cn/@ag666/wmLLM/runs/cj3huy9d) | 1.5270 | 1.5645 | 63.44 / 52.00 / 81.70 / 93.00 | — | — |
| [V9 Qwen4](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) | 0 | [zq7jwi9o](https://swanlab.cn/@ag666/wmLLM/runs/zq7jwi9o) | — | — | 41.44 / 50.00 / 82.17 / 93.92 | — | — |
| [V9 Qwen4](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) | 500 | [zq7jwi9o](https://swanlab.cn/@ag666/wmLLM/runs/zq7jwi9o) | 1.3480 | 2.4345 | 62.11 / 53.25 / 79.59 / 93.75 | — | — |
| [V9 Qwen4](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) | 900 | [zq7jwi9o](https://swanlab.cn/@ag666/wmLLM/runs/zq7jwi9o) | 1.3083 | 2.3304 | — | — | — |
| [V9 Qwen4](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) | 1000 | [zq7jwi9o](https://swanlab.cn/@ag666/wmLLM/runs/zq7jwi9o) | 1.3042 | 2.3402 | 61.00 / 54.50 / 82.95 / 93.25 | — | — |
| [V9 Qwen4](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) | 1500 | [zq7jwi9o](https://swanlab.cn/@ag666/wmLLM/runs/zq7jwi9o) | 1.2666 | 2.2416 | 63.44 / 52.25 / 81.68 / 92.67 | — | — |
| [V9 Qwen4](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) | 2000 | [zq7jwi9o](https://swanlab.cn/@ag666/wmLLM/runs/zq7jwi9o) | 1.2521 | 2.2053 | 63.11 / 52.75 / 81.52 / 94.00 | — | — |
| [V9 Qwen4](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) | 2500 | [zq7jwi9o](https://swanlab.cn/@ag666/wmLLM/runs/zq7jwi9o) | 1.2367 | 2.1686 | 63.78 / 55.00 / 81.63 / 94.17 | — | — |
| [V9 Qwen4](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) | 3000 | [zq7jwi9o](https://swanlab.cn/@ag666/wmLLM/runs/zq7jwi9o) | 1.2339 | 2.1632 | 63.33 / 53.50 / 81.63 / 94.08 | — | — |
| [V10 Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | 0 | [eifdly9w](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) | — | — | 42.89 / 50.00 / 82.52 / 94.17 | — | — |
| [V10 Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | 100 | [eifdly9w](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) | 1.4864 | 2.7827 | — | — | — |
| [V10 Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | 500 | [eifdly9w](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) | 1.3487 | 2.4259 | 61.44 / 52.50 / 80.73 / 93.00 | — | — |
| [V10 Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | 900 | [eifdly9w](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) | 1.3090 | 2.3521 | — | — | — |
| [V10 Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | 1,000 | [eifdly9w](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) | 1.2998 | 2.3247 | 62.00 / 50.75 / 82.06 / 92.67 | — | — |
| [V10 Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | 1,500 | [eifdly9w](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) | 1.2697 | 2.2455 | 62.33 / 49.75 / 81.70 / 93.42 | — | — |
| [V10 Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | 2,000 | [eifdly9w](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) | 1.2501 | 2.2015 | 62.11 / 48.50 / 82.41 / 93.67 | — | — |
| [V10 Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | 2,500 | [eifdly9w](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) | 1.2364 | 2.1683 | 61.11 / 53.50 / 82.06 / 92.92 | — | — |
| [V10 Qwen4](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml) | 3,000 | [eifdly9w](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) | 1.2332 | 2.1609 | 62.00 / 52.25 / 82.57 / 93.33 | — | — |

- **评测口径**　VQA 依次为 MMMU 900 题、ERQA 400 题、CV-Bench 2D 1,438 题、3D 1,200 题。原始 9B 取 V2 第 0 步。对照 V8 的变化时用各自第 0 步。放杯子采用 nanoAstra 原版 paused 流程、三视角、种子 100000–100009，每局上限 45 轮。有效动作表示解析通过且有动作，执行是否成功另计。
- **协议复核**　用 nanoAstra `5a99fb7` 的 `parse_reply` 和 `parse_steps` 复核此前 Qwen3.5 的 V1–V8 共 20 个放杯断点、9,000 轮原始回复。V1、V2 部分回复使用旧版增量 `grip`，V3–V8 共 7,200 轮，其中 7,200 轮通过解析且有动作。离线贪心诊断和闭环采样分开报告。
- **可比范围**　损失函数、样本与验证划分随版本变化。V5–V8 使用同一份固定验证数据。V5 有 30 条与训练轨迹重复。V8 两个模型仍在旧版 FineART 的 1,920 条样本上计算 loss，动作步数和小数精度与 V8 训练标签不一致。优先看同分段动作误差与闭环。V4 第 2,000 步只有训练侧评测。V5 和 V6 已按权重路径核对训练版本。V7 的本机连通性测试不计入正式成绩。

### 日志与评测路径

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
- **V8 Qwen3.5**　`v0-20261216-110713` · `run-20261216_110845-840amgc8`
- **V8 Qwen4**　`v0-20261216-195332` 的 0–500 步接 `v3-20261217-074712` 的 501–3,000 步。SwanLab 为 `run-20261216_195748-cj3huy9d`、`run-20261216_234711-cj3huy9d`、`run-20261217_075229-cj3huy9d`。中间的 `v2-20261216-234226` 运行到 694 步，最后一次仍从 v0 的 500 步恢复。表中 500 步 VQA 取 v3 复评，避免把 v2 的结果算进最终轨迹。
- **V9 Qwen4**　`v0-20261218-080900` · `run-20261218_081215-zq7jwi9o`
- **V10 Qwen4**　首跑 `v0-20261219-100535` 对应 `run-20261219_100931-eifdly9w`。从千步复跑的 `v1-20261220-093404` 对应 `run-20261220_094034-eifdly9w`。从 2,000 步恢复的 `v2-20261221-095530` 对应 `run-20261221_100031-eifdly9w`。

V2 续训沿用同一实验 ID，0–300 步记录在 `v4-20261212-122751`，400–1,600 步记录在 `v7-20261212-165956`。目录前缀是 Swift 启动序号。新增实验按 `swanlab_run_id`、目录时间和评测的 checkpoint 路径核对归属。

闭环报告在 `$WM_RUNTIME/eval/runs/`。统一配对结果在 `fast_action_paired100_20261219/`。最新完整批次见 `latest.json`，`comparison.md` 为合并主表，`pairs.csv` 记录同场增失。本轮 `verified-1400/evidence.zip` 可用同目录 `metrics_tools.zip` 独立复算。共比较 105 对，首轮输入一致，有记录的初始目标位置也一致。10 条记录的辅助场景元数据有差异，明细见 `checks.json`。`training/speed.html` 可查看首千步耗时差额、切换时段和固定验证分段，`training/vqa-3000.json` 记录末步同题增失，`training/vqa-2000-local/` 保留补测参数和逐题预测，`training/timing-3000.json` 记录 48 组回答偏好。`training/reopen-3000.csv` 记录六个断点的 360 局开合对照，同目录 `reopen-replay-3000.py` 可从归档复算。历史目录的 `comparison.md` 可查数字，`review.html` 可看原图、回复和执行过程。

V10 末步诊断在同一归档的 `training/v10-final/`。查分阶段轨迹用 `phase.csv`，远距离合爪后的动作见 `late.csv`，目标指令对照见 `probe.csv`，原数据再开见 `release.json` 和 `relative.json`，候选配对索引见 `matched.csv`。行号从 1 开始，每版各一份。逐条回复和复算脚本在 `diagnostics.zip`。

- 基线至 V3 使用 `qwen3_5_9b_semantic_3000_20261213/`。V2 另有 `qwen3_5_9b_step1600_20261213/`。
- V4 与 V5 使用 `qwen3_5_9b_recovery_1000_2000_20261215/` 的原版流程，权重清单为 `checkpoint.json`。标定后结果单列在 `calibrated.html`。V4 的指令对照见 `qwen3_5_9b_closed_loop_1000_20261214/`。
- V5、V6 第 1,000 步的对照在 `qwen3_5_9b_arm_frame_1000_20261215/`。首轮方向见 `first_turn.json`，逐轮距离见 `approach.json`，坐标旋转对照见 `rotation_pairs.json`。
- V7 与 V6 的对照在 `qwen3_5_9b_hy_umi_1000_20261215/`。HY-UMI 抽样结果见 `hy.json`，有无历史动作的对照见 `subgroups.json`。数据处理审计保存在 `$DATA_DIR/processed/llm_wm/hy_umi/audit/`。[本地 LoRA 测速](qwen3_5_9b_fsdp2_megatron.md#v7-本地-lora-测速) 单列。
- V7 加训对照和 V8 数据验收在 `qwen3_5_9b_v7_3000_v8_events_20261216/comparison.md`。之前的动作拆解在 `qwen3_5_9b_action_horizon_1000_2000_20261215/diagnosis.md`。
- V8 的 500、1,000 步对照在 `qwen3_5_9b_v8_events_500_1000_20261216/`。逐轮页面可看种子 100001 的第 1–3 轮，同图换标签对照见 `matched_labels.json`。
- V8 加训到 1,500、2,000 步的报告在 `qwen3_5_9b_v8_events_1500_2000_20261216/comparison.md`。同目录的 `review.html` 可切换四个 V8 断点和 nanoAstra。
- V8 两种模型的 1,500 步放杯对照在 `qwen4_35b_a3b_v8_events_1500_20261217/`。Qwen4 原始权重与 1,500 步的 50 项对照在 `qwen4_35b_a3b_v8_base_1500_paired50_20261217/`。
- V8 两种模型的末步原始结果在 `qwen_v8_3000_paired50_20261217/`。查看 `review.html` 可切换到逐轮回放。任务分数在 `tasks.csv`，物体和手的过程在 `process.csv`，跨断点比较在 `stages.json`、`probes.json`，训练来源、分片校验和抽样清单见 `training.json`、`models.json`、`plan.json`。在该目录执行 `sha256sum -c SHA256SUMS` 核验完整性。解压 `analysis.zip`，在可导入上述 nanoAstra 的环境里运行 `python recalculate.py <评测目录> <全新工作目录>`，从 `episodes.zip`、`scene.zip`、`probes.zip` 重算 3,000 步配对与各断点固定验证。
- V9 的三组 50 局位于 `qwen4_35b_a3b_v9_{1000,2000,3000}_20261218/`。打开各自的 `review.html` 对照 V8 与 V9。后两目录的 `iterations.csv` 含同一份 V8 末步和 V9 千步，按 checkpoint、任务、种子去重。`iterations.json` 汇总配对差异，`post.json` 统计抬升与放置，`grip.json` 记录首次合爪。各目录均可按上一条重算。
- V10 第 500 步的首批复核在 `qwen4_35b_a3b_v10_500_20261219/`。`review.html` 回看逐轮动作，`speed.html` 对照逐步耗时和主节点遥测，`timing-paired.json` 记录 48 条时序对照。

### 验证范围

**V8 流程验收**　4 卡 9B 全参，批量 16，训练 6 步。第 3、6 步保存并换权，8 个 HF 分片的哈希均变化。训练前及两次换权各用 5 题验证流程。云侧两份配置均用六节点 48 卡，单卡批量 1，梯度累积 4 次，完成 3,000 步。Qwen3.5 首千步剔除前 20 步、百步及紧接一步，普通步耗时中位数 6.18 秒，数据等待中位数 0.024 秒。第二个千步按相同口径统计，普通步耗时中位数 6.09 秒，数据等待中位数 0.023 秒。第 2,001–3,000 步相同口径的中位数为 7.80 和 0.024 秒。Qwen4 同期为 14.49 和 0.149 秒，前后向中位数为 14.20 秒。每个模型训练前和每 500 步共 7 个完整评测点，每次 3,938 题。两源共 493,840 条记录从数值轨迹重算动作一致。详细记录见同一评测目录的 `smoke.json` 和 `mix.json`。

**云侧 Semantic**　FineART、Honey 和验证集统一并发预取。六节点完成 3000 步，普通训练步平均 9.59 秒，含保存与评测平均 11.28 秒。30 轮验证 loss 从 1.0278 降至 0.8774，三轮 VQA 各 3938 题。

**闭环适配**　修复旧版 Arrow 丢失 `loss: false` 的问题，614 条历史验证样本仅监督当前回答。本机八卡 9B 完成 3 次换权。云侧六节点普通训练步平均 8.24 秒，1000 步完成 3938 题 VQA 并恢复训练。

**纠错版数据**　全量核对 1,808,422 个图像引用，按轨迹编号隔离。完整序列复核见上文。独立回放 4096 条训练与 1920 条验证窗口。Swift 实际编码训练前 1920 条和全部验证，最长分别为 4437 和 4571 tokens，历史与数字掩码通过。

**纠错版验收**　本机 8 张 H800 完成 9B 全参训练 9 步，批量 32。第 3、6、9 步验证、保存、换权，含训练前评测共 4 轮，每轮 5 题仅验流程。普通步取批次含分发平均 0.30 秒，占步时 6.35%。32 / 64 路含解码、模板和标签核验各约 28.9 / 30.2 条每秒，不同片段单次测量，保留 32 路。详见 `$WM_RUNTIME/eval/runs/qwen3_5_9b_recovery_20261214/comparison.md`。

**V6 训练验收**　四卡 9B 去重前实训 9 步，三次保存、换权和恢复通过。去重后 60 万条记录、1,808,107 个图像引用通过检查，另跑 3 步训练和 3 轮验证。云侧六节点第 1,000 步完成验证、保存和 3,938 题 VQA 后恢复训练。

**V4 / V5 步时**　同机四卡，历史闭环版 `f639afa` 为 3.69 秒/步，纠错版为 3.73 秒/步。云端六节点第 21–95 步为 9.29 和 14.51 秒/步，单机未复现差距。

**验证分片**　云端第 100 步验证耗时从 68 秒增至 916 秒。两版原先每卡都编码 1,920 条。改用 Swift 延迟编码，Accelerate 先分配索引。48 路 CPU 回放每路 40 条，输入和标签逐条一致。四卡实训完成两轮全量验证，云端耗时待复测。

**闭环口径**　使用 nanoAstra `place_empty_cup`、paused、三视角、种子 100000–100009，每局最多 45 轮。原始 9B 为 0/10，nanoAstra 权重为 3/10。有效动作要求解析通过且有手臂动作。典型平移取每轮最大单步单臂位移的中位数。跟踪误差取整轮执行通过且有下一帧的活动臂实际位移与指令位移之差的模长中位数。单任务结果不能代表整个 RoboTwin，现有对照也不足以判定数字损失或模型容量的独立作用。

**复核**　[训练日志](training_log.jsonl) · [训练后端测速](qwen3_5_9b_fsdp2_megatron.md) · [数据构造](../../../tools/data/README.md#v6-单臂朝前的坐标增强)。`$DATA_DIR/processed/llm_wm/` 下的 `fineart_fast`、`fineart_semantic`、`fineart_closed_loop`、`fineart_recovery`、`fineart_arm_frame`、`hy_umi` 各有 `实验记录.md`。在 `$WM_RUNTIME/eval/runs/` 下查 `qwen3_5_9b_semantic_3000_20261213` 与 `qwen3_5_9b_closed_loop_1000_20261214` 的 `comparison.md` 及 `review.html`。

## 附录 · 闭环结果与逐版分析

### 全部断点的闭环结果

**RoboTwin · paused**　下表的接触、抬升和持续抓持按各自可核验的轨迹统计。持续抓持要求连续两步接触目标且物体升高至少 20 毫米。成功率用于比较版本，过程指标用于排查失败。每个版本和步数只列一行。除特别标明外均为 Qwen4-35B-A3B。每项任务从 nanoAstra 的 10 个种子中固定抽取 2 个，共 50 项、100 局。13 组各有 100 局，另 2 组各有 50 局，共 1,400 局。单独放杯的 10 局不计入。主表保留环境判定的成败，另在双方都没有专家回放警告的场景上复核。

| 模型 · 步数 | 成功 / 局数 | 接触目标 | 抬升 | 持续抓持 | 同手再开指令 | 动作执行通过率 | 失败后恢复 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始 Qwen4 | 9/100 | 61/78 | 16/78 | 9/78 | 30/60 | 40.7% | 616/2333 |
| 原始 Qwen3.5-9B | 4/100 | 30/100 | 5/100 | 1/100 | 45/60 | 40.2% | 485/2189 |
| V8 Qwen3.5 · 3,000 | 5/100 | 90/100 | 29/100 | 26/100 | 25/60 | 83.1% | 311/710 |
| V8 · 500 | 4/100 | 48/100 | 6/100 | 3/100 | 0/60 | 90.3% | 162/410 |
| V8 · 1,500 | 5/50 | 47/49 | 16/49 | 14/49 | 8/30 | 63.8% | 235/742 |
| V8 · 3,000 | 11/100 | 96/100 | 41/100 | 39/100 | 20/60 | 59.5% | 427/1620 |
| V9 · 1,000 | 3/50 | 39/50 | 6/50 | 4/50 | 12/30 | 88.8% | 108/225 |
| V9 · 2,000 | 6/100 | 84/100 | 29/100 | 23/100 | 19/60 | 86.5% | 256/565 |
| V9 · 3,000 | 12/100 | 94/100 | 35/100 | 30/100 | 23/60 | 80.5% | 276/777 |
| V10 · 500 | 3/100 | 58/100 | 9/100 | 5/100 | 2/60 | 85.5% | 232/611 |
| V10 · 1,000 | 6/100 | 83/100 | 21/100 | 16/100 | 25/60 | 74.4% | 423/1059 |
| V10 · 1,500 | 8/100 | 92/100 | 28/100 | 25/100 | 8/60 | 72.1% | 338/1140 |
| V10 · 2,000 | 6/100 | 89/100 | 19/100 | 18/100 | 22/60 | 82.0% | 298/753 |
| V10 · 2,500 | 8/100 | 95/100 | 33/100 | 24/100 | 21/60 | 79.1% | 287/854 |
| V10 · 3,000 | 7/100 | 88/100 | 30/100 | 23/100 | 22/60 | 80.2% | 287/809 |

抬升要求接触目标且升高至少 20 mm，连续两步满足计为持续抓持。同手再开按执行过的开度指令统计，只看需要张爪的任务。实测开度另看传感器反馈。单轮通过要求动作有效、有执行记录且全部返回成功。V10 的 4,272 轮中有 3,428 轮通过。挂杯任务的种子 100018 中，45 轮全部通过，机械臂却没碰到杯子。恢复按规划被拒后仍有下一轮的情况统计。原始 Qwen4 和 V8 第 1,500 步各有 22 局和 1 局缺乏可信物体轨迹，官方成败仍保留。

**覆盖范围**　V8 与 V9 的验证标签不同。V8 第 1,500 步与 V9 第 1,000 步仅找到首批结果，权重已轮换，不能用相邻断点代替。

**训练步数**　同一批 100 局中，V9 从 2,000 到 3,000 步的成功数从 6 增至 12，新增 7 局、失去 1 局。持续抓持从 23 局增至 30 局，动作执行通过率从 86.5% 降至 80.5%。仅凭单个过程指标很容易错判训练趋势。

**训练有没有超过初始权重**　原始 Qwen4 成功 9/100。第 3,000 步的 V8 和 V9 都新增 4 局成功，分别失去 2 局和 1 局。V10 新增 1 局，失去 3 局。相对原始 Qwen4，V8、V9、V10 成功率差的 95% 区间依次为 [−3, +7]、[0, +7]、[−6, +2] 个百分点，均包含 0。对齐有可信轨迹的 78 局，原始、V8、V9、V10 持续抓持分别为 9、26、19、18 局。

**原始 9B 与 V8**　原始权重的 100 局中，4 局成功，92 局达到 45 轮上限，4 局连续 4 轮未能解析回复，按 nanoAstra 规则提前结束并计入失败。V8 相比原始权重，动作执行通过率从 40.2% 变为 83.1%，成功率从 4% 变为 5%。V8 新增 5 局成功、失去 4 局。只看两边均无专家回放警告的 90 局，原始权重成功 4 局，V8 成功 3 局。在 `pairs.csv` 按 `raw_q35` → `v8_q35_3000` 查找逐局增失。

**模型选择**　同为 V8、3,000 步。Qwen4 相对 Qwen3.5 新增 7 局成功、失去 1 局。剔除任一方有警告的场景后，Qwen4 成功 10/90，Qwen3.5 为 3/90。Qwen4 的持续抓持多 13 局，动作执行通过率却低 23.6 个百分点。后续数据对照优先沿用 Qwen4。两份训练配方不同，差异不能只归因于模型代际。

**版本选择**　同为 Qwen4、3,000 步。V9 相对 V8 保留 9 局成功、新增 3 局、失去 2 局。成功率差为 +1 个百分点，按任务重采样的 95% 区间为 −3 至 +5 个百分点，共同无警告的 90 局各成功 10 局。V9 动作执行通过率高 21.0 个百分点，持续抓持少 9 局。40 局有平面目标的场景里，结束时比起点接近目标超过 10 mm 的从 10 局降至 5 局。执行更顺，搬运与放置仍需改进。

### V11 历史图像

**V11 沿用 V9 的指令和动作，给有历史的 260,030 条训练样本补上上一轮起点的同视角图。** 历史回答只作上下文，模型仍只学习当前回答。搬放配对采样留给独立对照。

| 数据源 | 训练样本 | 其中含历史图 | 验证样本 | 采样占比 |
|---|---:|---:|---:|---:|
| FineART | 359,579 | 201,967 | 1,920 | 60% |
| HY-UMI | 129,472 | 58,063 | 1,920 | 20% |
| Honey VQA | 原训练集按需读取 | — | — | 20% |

[Qwen4-35B-A3B 训练配置](../../../configs/training/sft/fast_action/v11_qwen4_35b_a3b_fsdp2_ep_bf16_action_history_honey_vqa_num_loss.yaml)采用 BF16 和 FSDP2，每 16 卡组成一个专家并行组，每卡持有每层 16 个路由专家。每卡每次前后向处理 1 条样本，按总卡数计算梯度累积，使全局批量尽可能接近且不超过 192。总卡数须为 EP 的整数倍。单机八卡在启动命令后加 `--parallel.ep=8`。其他参数见[训练并行配置](../../../wmllm/trainer/README.md#训练并行配置)。

```bash
bash scripts/train/run_sft.sh --TRAIN_CONFIG=configs/training/sft/fast_action/v11_qwen4_35b_a3b_fsdp2_ep_bf16_action_history_honey_vqa_num_loss.yaml
```

**训后评测**　训练 3,000 步，每 100 步验证两源损失，每 500 步保存断点。结束后用最终权重跑 RoboTwin 全部 500 局、LIBERO Spatial 10 局、ERQA 400 题、CV-Bench 2,638 题和 MMMU 验证集 900 题。五项使用各自的标准输入。下文固定 100 局的历史图对照需要另跑。

**选择 V9 作为基线的依据**

下表来自 `verified-1400/summary.csv`，使用 Qwen4 各版末步在 50 项任务、每项 2 个固定种子下的配对结果。执行率按轮，抓持和成功按局，分母不同。

| 版本 | 整轮通过 | 接触 / 100 | 抬升 / 100 | 持续抓持 / 100 | 抓持中靠近 >10 mm / 40 | 实测再张开 / 60 | 成功 / 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V8 | 2,444/4,110 | 96 | 41 | 39 | 13 | 14 | 11 |
| V9 | 3,317/4,122 | 94 | 35 | 30 | 10 | 17 | 12 |
| V10 | 3,428/4,272 | 88 | 30 | 23 | 3 | 20 | 7 |

V7 的离线误差下降，闭环接近目标的表现却退步了。保留 V8 的分段思路，采用 V9 的慢开合、去回弹与实测历史。V10 增加了实测再开，却未改善抓后靠近。暂不沿用其全局时机校准，也没有证据认定历史缺图是唯一原因。

| 对照 | 唯一改变 | 要回答的问题 |
|---|---|---|
| H0 · V9 | 历史文字，历史回答不监督 | 复核已知基线 |
| H1 · V11 主跑 | 已有上一轮的样本补对应时刻同视角图。无历史不补，历史回答继续关 loss | 看到物体是否随手移动，能否帮助决策 |
| P1 · 独立对照 | 保持 H0 输入，只等量换入经核验的途中继续搬、到位后松手示范 | 改变决策样本是否有用 |
| H1 + P1 | 前两项单独验完后再组合 | 两者是否互补 |

FineART 按源视频时间戳取帧，HY-UMI 按源表的轨迹号和帧号核对。按 Qwen4 模板和各视角图像尺寸统计，动作样本最长 3,773 个 token，均在 8,192 上限内。[数据生成与迁移说明](../../../tools/data/README.md#v11-历史图像)列出所需文件。对比时，两版权重都用兼容有图和无图历史的同一模板，分别切换历史图，区分训练与推理输入的影响。P1 已复核索引共 FineART 21,916 对、HY-UMI 2,651 对，覆盖 278 和 471 个不同任务文本，尚未核图。

验收维持固定 100 局配对成功率。40 局中先看是否完成搬放、到位后物体是否留在目标处，同时防止持续抓持、按压任务与执行率退化。

**抓后接管评测**　在有明确平面目标的 40 局中，用同一参考策略抓取，保存物体、机器人与控制器状态，复核恢复后的传感器读数和画面。各模型从相同快照接管，只提供当时可见的历史。分别记录可恢复覆盖率、缺失原因、朝目标移动、到位释放、放稳和剩余任务完成率。无法可靠恢复时，单列固定输入下的动作评测。

**P1 核图**　从 `$WM_RUNTIME/eval/runs/fast_action_paired100_20261219/training/v10-final/matched.csv` 只取 V9 的 `variant=transitions`，共 24,567 对。按数据源和任务分层抽样，用 `open_line` 和 `move_line` 回查 `$DATA_DIR/processed/llm_wm/{source}_transitions/train/train.jsonl`（行号从 1 开始），先看相邻画面确认抓持、移动和释放，再决定是否扩大筛选范围。

**问题**　抓住之后，何时继续移动、何时松爪？V9 与 V10 末步在有明确平面目标的 40 局中都没有成功，单纯把张爪次数调高无法验证放置能力。

**目标有没有说清**　逐条核对 210 个原始分片的时间戳。FineART 的 359,579 条训练样本都能在当前观测时找到相同的子目标标注，角色为 `assistant`。其中 273,789 条符合“把物体放到指定位置”的英文句式。固定输入指令、物体短语和介词后，227,321 条所属的组仍有多种目的地。比如同一句 `Sort soda cans`、同样的红罐，有 69 条放进右侧透明箱，63 条放进左侧。图像仍可能提示应该选哪边。

**只改指令会怎样**　从 FineART 隔离验证集选出 33 对、66 条不同轨迹，覆盖 29 项任务。每对物体相同，目的地只改颜色或方位。按原指令、明确目标、换成另一方目标、重复原指令各生成一次。每条固定四张图、状态和上轮回复，所有用户轮次采用相同改写。此项使用贪心解码，未执行动作。

| 输入 | 进度文字提到原目的地 | 示范中移动较多那只手的净平移误差均值 |
|---|---:|---:|
| 原指令 | 44/66 | 11.80 cm |
| 明确目标 | 64/66 | 11.04 cm |
| 换成另一方目标 | 19/66 | 13.14 cm |
| 重复原指令 | 44/66 | 11.98 cm |

按整轮各轴平移指令之和计算与示范的欧氏距离。明确目标相对原指令的平均误差差值为 −0.76 cm，按任务重采样的 95% 区间为 −2.75 至 +1.02 cm。与调换目标相比为 −2.10 cm，区间为 −4.18 至 −0.29 cm。重复原指令时，两手中较大的净平移变化中位数也有 1.60 cm。目的地写得更准，动作能否稳定改善仍待验证。SGLang 记录了多模态输入重新分词的警告，264 次输入长度与本地处理器逐条一致，未逐词元比对。

**闭环输入缺什么**　两源共 489,051 条训练输入没有上轮执行回执，控制器指令开度均为不可用。RoboTwin 末步 4,272 轮均有指令开度，除 100 个首轮外均有回执。真实示范记录的是实测开度。仅凭重建的历史动作，不能补写“执行成功”或虚构失败。

**在原数据中能否决定何时松爪**　筛出两份 V10 隔离验证副本中，上一轮有目标开度低于 0.2 的全部 724 条输入。保持原始图像、状态、指令和历史，贪心生成下一轮。按手统计，双手都满足条件时计两次。大幅张开指同手目标开度超过 0.8，相对张开指目标比输入里的实测开度大至少 0.2。分母分别是示范满足和不满足该条件的次数。

| 来源 | 样本 / 手次 | 大幅张开命中 | 大幅张开误报 | 相对张开命中 | 相对张开误报 |
|---|---:|---:|---:|---:|---:|
| FineART | 416 / 424 | 0/2 | 0/422 | 99/174 | 42/250 |
| HY-UMI | 308 / 319 | 14/47 | 45/272 | 38/108 | 40/211 |

FineART 训练中相同条件下有 84,790 手次，其中 1,740 次目标开度超过 0.8。HY-UMI 有 18,674 手次，其中 6,518 次超过 0.8。开度分布不同，不能把小幅松爪都判为失败。HY-UMI 中漏开和误开同时出现，说明在原数据上触发时机就有偏差。单轮命令匹配也不能确定物体是否已安全放下。

**P1 配对对照**　沿用 V9 分段、Qwen4、训练步数、总批量和 60/20/20 混合比例，先补同一目标下“继续搬”和“到位后松爪”的连续示范。保持通用任务指令和动作格式不变，单独评估这一项。明确目的地的指令改写留作独立对照。

1. **从训练轨迹选窗。** 先查 `matched.csv`。固定数据源、任务指令、手、相机组合与起始开度区间。上一轮仅一手指令低于 0.2，本轮该手实测也低于 0.2。一侧实测和目标开度均增加至少 0.2，另一侧无同手夹爪指令、净平移至少 4 cm。不同轨迹无放回配对，FineART 21,916 对、HY-UMI 2,651 对。V9 与 V10 行号完全一致，只作为定位索引。
2. **查物体运动。** 在索引定位的轨迹里回查相邻画面，确认先抓稳、随手移动、接近目标、松开后留在目标处。保留途中未到位的对照和真实失败重试。新窗口只用历史和当前画面作输入，后续画面只用于离线核验。无法确认物体状态的片段不标为成功抓放。用新窗口等量替换同源同任务的重复片段，保留验证轨迹隔离。
3. **按同一步数验收。** 用固定 100 局的任务成功率对比 V9。先看 1,000 步趋势，3,000 步报告成功率差和按任务重采样的区间。逐局检查新增和丢失的成功场景，再用接触、合爪、搬运、恢复等记录排查原因。

**仿真数据另设对照**　本地 Fast-RUA-SFT-Action 训练部分覆盖相同 50 个任务，482 条成功轨迹与 nanoAstra 种子编号未重合。4,341 轮均为 Python 工具调用，其中 1,711 轮含 `robot.measure`。若引入，需重新采集或回放为相同三视图、末端动作及真实回执，并分开报告见过任务的结果。当前主对照继续隔离 RoboTwin 任务。

### V10 夹爪时序校准

**改了什么**　V10 保留了收爪后再张开的示范，只调整指令出现的时机。训练图像、轨迹、顺序、目标开度、动作步数和混合权重都未变。验证 loss 仍用 V9 的 3,840 条样本。

**训练记录**　[云侧 V10](https://swanlab.cn/@ag666/wmLLM/runs/eifdly9w) 从 Qwen4 初始权重开始。下表对比同一步的 V9 和 V10。VQA 按题目和答案匹配 3,938 题，无上下文溢出。四项分差为 V10 减 V9，单位为百分点。

| 步数 | V9 验证 loss | V10 验证 loss | MMMU | ERQA | CV 2D | CV 3D |
|---|---:|---:|---:|---:|---:|---:|
| 500 | 1.3480 | 1.3487 | −0.67 | −0.75 | +1.14 | −0.75 |
| 1,000 | 1.3042 | 1.2998 | +1.00 | −3.75 | −0.89 | −0.58 |
| 1,500 | 1.2666 | 1.2697 | −1.11 | −2.50 | +0.03 | +0.75 |
| 2,000 | 1.2521 | 1.2501 | −1.00 | −4.25 | +0.89 | −0.33 |
| 2,500 | 1.2367 | 1.2364 | −2.67 | −1.50 | +0.43 | −1.25 |
| 3,000 | 1.2339 | 1.2332 | −1.33 | −1.25 | +0.94 | −0.75 |

V10 的验证 num_loss 从第 1,000 步的 2.3247 降到第 3,000 步的 2.1609。六次对照中，V10 的验证 loss 与同一步的 V9 相差不到 0.005，ERQA 均低于 V9。末步 V10 相对 V9 在 MMMU 上新答对 46 题、失去 58 题，ERQA 新答对 22 题、失去 27 题。

**第 2,000 步的 VQA 在本机补测。** 云侧在推理换权期间重启。按云侧 SGLang 参数在单机 8 卡运行，TP 4、DP 2、并发 24，lmms-eval 0.7.4。与 V9 对齐全部 3,938 道题。验证 loss 取云侧训练日志，补测分数单独归档，未回写 SwanLab。

**任务成功**　V10 每 500 步依次成功 3、6、8、6、8、7 局。末步 4,272 轮输出全部可解析，没有空动作。相比 2,500 步，新增 1 局打开微波炉的成功，失去各 1 局按闹钟和按铃的成功。成功率差的 95% 区间为 −4 至 +2 个百分点。

**首次合爪**　在需要张爪、且 V9 与 V10 末步都执行过合爪的 59 局中，首次合爪前或当步已有目标接触的从 49 局降至 36 局。接触可来自任一只手。尚未接触且合爪手距目标超过 100 mm 的从 7 局增至 17 局，差值的 95% 区间为 +5.1 至 +30.5 个百分点。阈值换为 75 mm 是 10 对 23，换为 150 mm 是 4 对 7。

**再开问题出现在哪一步**　固定看需要张爪的 60 局。生成和执行分别查同一只手的开度指令是否先低于 0.2、随后高于 0.8。最后一列对传感器反馈应用相同阈值。各列独立统计。

| 训练步数 | 模型给出先合后开 | 执行过合爪 | 已合爪后，后续轮再要求张开 | 执行先合后开 | 实测先合后开 |
|---|---:|---:|---:|---:|---:|
| 500 | 2 | 60 | 2 | 2 | 2 |
| 1,000 | 27 | 60 | 26 | 25 | 25 |
| 1,500 | 13 | 57 | 9 | 8 | 6 |
| 2,000 | 27 | 59 | 23 | 22 | 20 |
| 2,500 | 25 | 59 | 22 | 21 | 17 |
| 3,000 | 25 | 59 | 23 | 22 | 20 |

**能否搬到目标**　在有明确平面目标的 40 局中，末步 V10 接触了 36 局。下表每列单独计数。“抓持中靠近”指连续抬升同一物体时，平面距离比该段开始时缩短超过 10 mm。“结束时更近”相对全局起点，阈值也为 10 mm。两者都不等于放置成功。

| 版本与步数 | 抬升 | 持续抓持 | 抓持中靠近 | 结束时更近 | 成功 |
|---|---:|---:|---:|---:|---:|
| V8 · 3,000 | 20 | 20 | 13 | 10 | 1 |
| V9 · 3,000 | 16 | 13 | 10 | 5 | 0 |
| V10 · 2,500 | 20 | 16 | 9 | 8 | 0 |
| V10 · 3,000 | 12 | 11 | 3 | 1 | 0 |

**再开与放置**　40 局中有 34 局要求张爪。V10 末步在这 34 局中有 9 局持续抓持，3 局在抓持中靠近目标。其中 2 局随后出现同手先合后开的实测记录，张开时平面距离均超过 100 mm。实际接触的手未单独标注，无法仅靠开度确定物体何时脱手。

**失败后恢复**　末步 844 轮出现规划拒绝，其中 809 轮后还有下一轮，287 轮恢复。37 局出现过至少连续 5 轮拒绝，合计占 365/844 轮。相邻两轮没有逐字相同的被拒动作。V9 末步也有 36 局连续拒绝，两版都有恢复困难。

**同一步数的版本对照**　V9 与 V10 在 2,000 步都有完整的 100 局。V10 保留 3 局成功，另有 3 局新增、3 局失去。两版成功率差的 95% 区间为 −4 至 +4 个百分点。共同无警告的 91 局中分别成功 6 和 5 局。V10 的持续抓持从 V9 的 23 局降到 18 局，实测再开从 16/60 增至 20/60。现有结果不支持把时序修改判为整体提升。

**按铃复核**　`click_bell` 的种子 100004 中，铃位于右侧。环境要求右夹爪指令开度小于 0.2，且接触点落在铃顶部的规定范围。V10 第 3–9 轮有接触记录，这段时间内右夹爪指令开度最低为 0.54。第 21 轮才执行完全合爪，之后的步末记录均无接触。这一局提示要复核按压前的夹爪状态，尚不能据此推断全部按压失败都由同一原因造成。

**逐局增失**　V10 新成功的是打开微波炉。V9 成功而 V10 失败的 6 局依次是移开扑克牌、按铃、拨开关、移动罐子、按闹钟和向左放置物体。6 局都有接触记录，均位于 40 局有明确平面目标的诊断子集之外。任务与种子见 `pairs.csv` 的 `gain_cases` 和 `loss_cases`。

**与 V9 末步比较**　V10 保留 6 局成功，新增 1 局、失去 6 局，成功率差为 −5 个百分点，95% 区间为 −10 至 0。共同无专家回放警告的 91 局中，V9 成功 10 局，V10 成功 6 局。V10 远距离合爪的 17 局中，12 局后来接触、4 局抬升、2 局持续抓持，没有成功。V9 成功而 V10 失败的 6 局中只有 1 局符合这项条件。不能把全部差距归因于合爪时机。

**早期对照**　500 步 V8 与 V10 分别成功 4/100、3/100。1,000 步 V9 仅保留 50 局，相同场景中 V10 新增 1 局成功、失去 2 局，持续抓持从 4 局增至 8 局。1,500 步与 V8 的共同 50 局中，V10 成功 4 局，V8 成功 5 局。

**时序是否学到**　两份验证集有 48 条图像和历史相同、只有当前夹爪时序变化的回答。逐条比较新旧参考回答从首个分歧词元到结尾的对数概率之和。给定相同输入，模型偏向新版的条数如下。

| 验证条件 | 500 步 | 1,000 步 | 1,500 步 | 2,000 步 | 2,500 步 | 3,000 步 |
|---|---:|---:|---:|---:| ---: | ---: |
| 全部 | 22/48 | 24/48 | 24/48 | 26/48 | 21/48 | 23/48 |
| 仅等长回答 | 20/45 | 21/45 | 24/45 | 24/45 | 20/45 | 22/45 |
| FineART | 19/36 | 23/36 | 21/36 | 21/36 | 18/36 | 19/36 |
| HY-UMI | 3/12 | 1/12 | 3/12 | 5/12 | 3/12 | 4/12 |
| 提前合爪 | 22/40 | 24/40 | 23/40 | 21/40 | 19/40 | 21/40 |
| 提前张爪 | 0/7 | 0/7 | 1/7 | 4/7 | 2/7 | 2/7 |

各行按不同条件筛选，不能相加。从 2,500 到 3,000 步，7 条转向新版，5 条转回旧版。末步 23 条偏向新版，25 条偏向旧版。等长回答为 22 对 23。六个断点都没有显示出对新版时序的稳定偏好。提前张爪仅 7 条，无法单独预测闭环成功率。另在两源各 128 条固定输入下，500 步模型仅命中 24 次参考张开中的 2 次同手张开。

**训练耗时**　同为 6 节点 × 8 张 H800、全局批量 192、FSDP2 BF16。计到第 1,000 次参数更新结束，含开训评测，不含第 1,000 步的验证和保存。V9 用了 5 小时 1 分 47 秒，V10 用了 13 小时 51 分 24 秒。差额 8 小时 49 分 37 秒中，训练步内占 94.9%，前后向、同步和梯度裁剪合计多用约 8 小时 21 分。取数等待累计仅多 122 秒。

| 单步中位数（秒） | V9 | V10 | V10 取数等待 | V10 前后向、同步与裁剪 |
|---|---:|---:|---:|---:|
| 第 2–600 步 | 14.67 | 28.52 | 0.18 | 28.15 |
| 第 601–648 步 | 14.25 | 20.40 | 0.16 | 20.06 |
| 第 650–1,000 步 | 14.41 | 91.45 | 0.20 | 90.85 |
| 其中第 947–962 步 | 14.52 | 20.19 | 0.14 | 19.95 |

**为什么怀疑同步等待**　第 650–1,000 步有 267 步超过 60 秒，V9 同期为 0 步。按北京时间，主节点 8 卡在慢段的单卡功耗约 170–180 W，显存读写时间占比约 4%，GPU 利用率接近 99%。快段分别约 270 W、20%。从 16:18 左右起，约每 67 分钟出现约 62 分钟慢段。按此前的周期预测 22:56 恢复、23:02 再慢，日志在第 947 步恢复到 21.7 秒，第 963、964 步又升至 65.2、86.9 秒。千步评测结束后，第 1,024 步再次降到 18.5 秒，第 1,041 步又升至 104.4 秒。

**固定验证集也会变速**　同一批 3,840 条分 80 批验证。按周期预计次日 00:04 左右恢复，第 1,000 步验证恰在该时段。主节点功耗在 00:04:02 回升。前 25 批用了 169 秒，后 55 批只用 74 秒。同样是后 55 批，第 700、800、900 步分别用了 415、73、74 秒。分段计时取控制台进度条，不含验证前后的准备和汇总。

**千步后复核**　第 1,001–1,321 步耗时中位数 88.72 秒，其中取数等待 0.20 秒，前后向、同步与裁剪 88.41 秒。以单步低于 40 秒为界，连续 6 次加速分别始于第 1,024、1,080、1,130、1,186、1,236、1,291 步。按 SwanLab 的步结束时间减去单步耗时估算，间隔为 67.24–67.61 分钟。跨过保存、推理换权和恢复训练后，周期仍在。逐步明细见同一评测目录的 `training/follow-up.csv`。

**换主节点复跑**　12 月 20 日从第 1,000 步恢复，数据游标命中。与首次运行重叠的 419 步，逐步 loss 相关系数为 0.993。排除恢复首步，第 1,002–1,419 步的中位耗时从 88.62 升至 94.36 秒，取数等待均为 0.20 秒。V9 同段为 14.30 秒。

用首次运行 8 次提速的起点推算，每隔 67.5 分钟会有约 5 分钟的快段。续训至第 1,539 步观察到 11 个快段，起点与预测最多相差约 55 秒。第 1,500 步换权评测结束后，预计北京时间 22:33:55 提速，实际约 22:34:37–22:39:57。第 1,501–1,523 步中位数为 101.83 秒，第 1,524–1,537 步为 23.02 秒，第 1,539 步回到 107.3 秒。续训时间按日志写入时间和训练耗时估算，详见 `training/restart-v1/intervals.json` 和 `paired-restart.csv`。

| 同一训练步段 | 首跑中位数 | 续训中位数 | 续训取数等待 |
|---|---:|---:|---:|
| 1,002–1,015 | 95.32 秒 | 109.25 秒 | 0.25 秒 |
| 1,017–1,023 | 89.59 秒 | 16.61 秒 | 0.14 秒 |
| 1,037–1,039 | 19.43 秒 | 103.70 秒 | 0.25 秒 |

**本机换序复测**　同一台 8 卡 H800，分成两个 4 卡进程组，先跑 V9、V10，再反序复测。每次从相同基础权重开始，跑前 8 步，剔除前 2 步后取中位数。每卡 1 条，累积 24 次，全局批量 192。为隔离前后向差异并节省显存，使用零学习率 SGD，保留全参梯度，关闭验证和保存。详细记录见 `training/local-eight/steps.csv`。

| 单步中位数（秒） | 第一轮 | 反序复测 | 合并 | 取数等待 | 前后向、同步与裁剪 |
|---|---:|---:|---:|---:|---:|
| V9 | 42.46 | 41.75 | 41.95 | 0.42 | 41.42 |
| V10 | 41.73 | 40.76 | 41.12 | 0.40 | 40.62 |

每轮第 3–8 步的图像块数相同，约 213 万个输入位置仅差 6 个。4 次运行均在第 8 步的 rank 2 记录 1 次显存分配重试，未发生 OOM。两轮都未复现云侧的大幅降速。重复的是同一批数据，无法据此推断全程快慢，也没有覆盖跨机通信和 AdamW 状态。

**旧版代码对照**　取 Git 提交 `8aa8952` 的训练源码和 V9 配置，逐文件校验。配置 SHA-256 与云侧 V9 启动记录相同。运行环境、起始权重、AdamW、全局批量 192 和单卡批量 1 保持一致。本机 8 卡累积 24 次，云侧 48 卡累积 4 次。本机仅训练 8 步，关闭外部上报、保存和生成评测，末步仍验证 3,840 条。表中耗时取第 3–8 步中位数，分配重试为 8 步、8 卡累计。

| 本机全参 AdamW | 单步（秒） | 取数（秒） | 前后向含同步（秒） | 分配重试 | 验证 loss |
|---|---:|---:|---:|---:|---:|
| 旧代码，V9 | 109.34 | 0.54 | 108.56 | 未记录 | 2.2958 |
| 当前代码，V9 | 106.37 | 0.46 | 105.83 | 34,376 | 2.2920 |
| 当前代码，V10 | 112.36 | 0.51 | 111.82 | 34,979 | 2.2939 |
| 当前代码，V9 开启可扩展显存段 | 81.06 | 0.45 | 80.53 | 3,017 | 2.2947 |

**本机结论**　换回旧代码未提速。相同代码下 V10 比 V9 多用 5.6% 时间。V9 单独开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后，耗时缩短 23.8%，仍有分配重试。另用零学习率 SGD 将每卡累积减到 4 次，全局批量随之降至 32，第 13–48 步 V9、V10 分别为 7.29、7.33 秒。这两项均为诊断实验。明细见 `training/local-optimizer/`。

**云侧判断**　第 1,002–1,500 步，V9 与 V10 续训分别为 14.21、94.55 秒。相同样本复跑时快慢可反转，且提速跟随实际时间。V9 和 V10 首跑第 650–1,000 步的预留显存历史峰值逐步一致，旧日志缺各卡分配重试计数。仅凭本机八卡结果无法判断跨机通信、个别慢卡或主机查表缺页各占多少。

**从 2,000 步恢复后**　6 个节点、48 张 H800 全部匹配到训练进程，NCCL 均使用 IB 传输。选取第 2,100 步验证前后各段普通训练步，剔除验证与切换边界。每段取 11 步的中位数。RDMA 按节点对所有端口求和，仅使用完整落在该段内的采样区间。

| 步数 | 单步（秒） | 取数（秒） | 前后向含同步（秒） | 每节点 RDMA 发送（GB/s） |
|---|---:|---:|---:|---:|
| 2,089–2,099 | 29.88 | 0.14 | 29.67 | 30.7 |
| 2,101–2,111 | 20.42 | 0.15 | 19.98 | 47.5 |
| 2,113–2,123 | 28.98 | 0.18 | 28.76 | 32.8 |

三段均未发生显存分配重试或 OOM。提速时 6 个节点的 RDMA 发送速率一起上升，未见单个节点持续落后。吞吐随工作进度变化，无法据此单独认定网络拥塞。计数明细见 `training/restart-v2/`，采集方法见[多节点排查](../../../wmllm/trainer/README.md#多节点排查)。

**提速周期是否复现**　第 2,002–2,500 步，V9 和 V10 单步中位数分别为 14.22、30.00 秒。V10 取数等待 0.17 秒，前后向含同步 29.69 秒，48 卡未记录 OOM。按连续 5 步中位数低于 26 秒标记快段，4 段起点约为北京时间 10:57、11:52、12:49、13:47。间隔约 55–58 分钟，旧作业的 67.5 分钟规律未持续。逐步对照和节点统计见 `training/speed-2500.csv` 与 `training/window-summary-2500.json`。

| 在同一条训练样本中检查同一只手 | V9 | V10 | V10 调整本轮张开时机 |
|---|---:|---:|---:|
| 上轮收窄，本轮放宽 | 53,880 | 53,880 | 202 |
| 其中上轮目标全闭、本轮目标全开 | 7,846 | 7,846 | 56 |

表中第二行是第一行的子集。按训练行计，双手满足条件只计一次。用两源 `audit/train.jsonl` 的 `history_grips` 和 `grips` 比较同手目标与起始开度，再查该手是否出现在 `alignment.current` 中。开合序列只能说明发过指令，无法确认当时是否抓稳、到达目标或放手成功。

**部分标签为什么迟发**　V9 恢复慢开合时，最多向后 60 帧寻找回弹前的峰值。末端仍在轻微收窄时，峰值会落到抬手之后。编码器把指令放在峰值所在步，因而可能先抬手再合爪，位姿回放仍能通过。HY-UMI 训练第 2,041 行左手在帧 335–343 从 0.642 收到 0.060，手移约 5 mm。V9 先上移 11.6 cm，到帧 364–395 才发令。V10 移回帧 335–343。FineART 第 267,150 行右手同样从帧 1475–1494 移回 1434–1449。

**分布缺口**　50 个首帧两手的指令开度均为 1.00，V9 示范只有实测值，指令开度留空。筛选无历史、三视图、两手开度 >0.8 且朝前分量 >0.9 的示范，只剩 449/489,051 行，全部来自 HY-UMI。阈值收紧至 0.9 和 0.97 后只剩 42 行。近似起姿和真实物体位置仍不同。这组样本未发现上述大幅迟发的低目标收窄，无法把千步早合归因于这个标签问题。V10 也未增加起姿覆盖。

**改动边界**　只用原有动作步。该步须在同一事件内，指令目标不变，当步实测行程至少一半且超过旧步，到半程不超过 30 帧，手相对步起点的最大位移不超过 12 mm。在事件内反复跨越半程、跨事件或会留下空步时保留原标签。首版尝试新增了 10 次局部反向，已弃用。校准在离线构建时执行，训练读取链路未改。

| 来源 | 训练行 | 本轮改动 | 历史改动 | 去重改动 |
|---|---:|---:|---:|---:|
| FineART | 359,579 | 5,365 | 7,031 | 12,296 |
| HY-UMI | 129,472 | 1,128 | 749 | 1,867 |
| 合计 | 489,051 | 6,493 | 7,780 | 14,163 |

**独立检查**　从相同观察窗的原始开度求最大变化方向及半程，独立于编码器的事件终点。发令步起点比实测半程晚至少 6 帧且同手相距至少 40 mm 计作大幅迟发。下表按单手指令计，历史仅作为上下文。目标和指令数未变。

| 检查项 | 训练本轮 V9 → V10 | 训练历史 V9 → V10 |
|---|---:|---:|
| 指令总数 | 360,789 | 229,087 |
| 当步覆盖至少一半实测行程 | 301,361 → 307,867 | 167,032 → 174,842 |
| 大幅迟发 | 3,212 → 2,847 | 3,691 → 3,085 |
| 其中相距至少 100 mm | 744 → 635 | 570 → 493 |
| 当步实测反向至少 0.05 | 390 → 296 | 533 → 442 |

逐条比较未新增大幅早启、迟发或当步反向。14 次折返让新步终点距半程更远，仍存在开合与移动同时执行的风险。单独追踪 V9 相对 V8 新增的 2,652 次低目标收窄，以首帧到原发令步末的净行程为准，902 次大幅迟发只校正了 152 次。已过九成且相距至少 100 mm 的 417 次中校正 89 次。修订验证副本的本轮迟发从 24 降至 21，历史从 17 降至 15。验证样本少，不能据此估计闭环收益。

**验收与复现**　训练和隔离验证共 492,891 行全部重放。第二次沿用数值缓存重建，清单、6 张配套图片及独立统计均一致。全量核对图像引用，Qwen4 抽检 512 条实图样本的回复、历史掩码和数字监督，复核双源流式续读。共享路径另抽 64 条实图，实测两路断点读取。两源各 1,920 条的 V10 验证副本仅用于离线检查。保留原图目录和 V9 的 test 文件。

- [Qwen4 全参配置](../../../configs/training/sft/fast_action/v10_qwen4_35b_a3b_fsdp2_bf16_action_aligned_honey_vqa_num_loss.yaml)使用 FSDP2 BF16，6 节点 × 8 卡时单卡 1，累积 4，全局 192。每 100 步验证 loss，每 500 步保存和做 VQA。
- 数据在 `$DATA_DIR/processed/llm_wm/{fineart_aligned,hy_umi_aligned}`。目录内执行 `sha256sum -c audit/SHA256SUMS`。查看 `audit/changes.json`、`audit/verification.json` 及 FineART 的 `audit/metrics/`。从仓库根目录执行 `bash "$DATA_DIR/processed/llm_wm/fineart_aligned/audit/reproduce.sh" /scratch/v10-rebuild`，工作目录须全新。

#### 如何判断训练趋势

1. **固定预算**　沿用 Qwen4 全参配方、全局批量 192 和相同评测场景。1,000 步检查明显退化，2,000 步观察变化，3,000 步再与 V8、V9 的同一步数比较。三个断点来自同一条训练曲线。
2. **看任务得失**　先列每个版本新完成、保留和失去的任务。抓放任务沿同一局检查是否选对手和物体、抓稳后搬运、到位释放、结束时保持。非抓放任务按各自成功条件和对应动作检查。同步核对无效动作、规划失败后的恢复和四项 VQA，保留退步项。
3. **决定是否继续**　若多项任务在连续断点表现出相同方向的改善，且原有能力没有明显退步，优先用新场景复核。若只看到 loss、开合或执行通过率改善，保留为局部结论。若仍在搬运、释放阶段失败，下一轮优先补充可核验物体状态的完整示范。

**固定场景与扩充**　保留第 1 组的 50 项任务顺序与种子。第 n 组（n 从 2 至 10）初始化一次 `random.Random(20261216 + n)`，对每项从 0–9 里排除已用编号，按升序列出剩余编号，调用一次 `choice`。本轮已固定前两组。后续补测直接追加，不回抽原来的场景。下文历史专项复盘保留当时的样本范围。

### V9 闭环对照

以下保留首批 50 局的逐步排查，便于复现当时选择 V10 的依据。合并后的结论以[实验总对比表](#实验总对比表)为准。

**先分清两种变化**　V9 从 1,000 步到 3,000 步，接触并抬升新增 15 项，失去 1 项。固定在 3,000 步从 V8 换到 V9，同一指标新增 8 项，失去 12 项。前者是加训趋势，后者检验整套数据改动。两者都无法单独证明某一项改法的因果效果。

**同一局为什么要看完**　以把容器放到盘子上（`place_container_plate`）为例。两个版本均取 3,000 步，容器到盘子的初始平面距离均为 181 mm。V8 第 7 轮以约 53 mm 的距离完成任务。V9 第 3 轮已靠近至 50 mm，第 5 轮容器明显偏离盘子，最终失败。单看最近距离会把这次退步判成进步。

| RoboTwin · paused | V8 · 3,000 步 | V9 · 1,000 步 | V9 · 2,000 步 | V9 · 3,000 步 |
|---|---:|---:|---:|---:|
| **成功 / 50** | 5 | 3 | 3 | 4 |
| 去掉专家回放告警后成功 / 45 | 5 | 3 | 3 | 4 |
| 有效动作轮数 | 2,052/2,052 | 2,141/2,141 | 2,149/2,149 | 2,102/2,102 |
| 整轮动作全部通过 | 1,255/2,052（61.2%） | 1,901/2,141（88.8%） | 1,856/2,149（86.4%） | 1,678/2,102（79.8%） |
| 规划被拒后下一轮恢复 | 207/776 | 108/225 | 122/284 | 143/411 |
| 前 5 轮最近距离中位数（mm） | 59.0 | 112.3 | 67.3 | 57.7 |
| 前 5 个动作步最近距离中位数（mm） | 127.1 | 145.3 | 95.8 | 97.5 |
| 接触目标 / 50 | 49 | 39 | 42 | 47 |
| 接触且目标抬升 ≥20 mm / 50 | 24 | 6 | 12 | 20 |
| 连续两步接触并抬升同一目标 / 50 | 23 | 4 | 11 | 18 |
| 需要张爪的任务中，同手合后再开 / 30 | 11 | 12 | 11 | 12 |
| 共同合爪子集首次合爪轮次中位数（24 项） | 10.5 | 2.5 | 4.5 | 7 |
| 截至首次合爪已接触目标 / 24 | 22 | 9 | 17 | 20 |
| 首次合爪未接触且距离 >100 mm / 24 | 2 | 11 | 6 | 3 |
| 有平面目标的任务中接触并抬升 / 20 | 10 | 1 | 4 | 8 |
| 抬升时距平面目标比初始缩短 >10 mm / 20 | 6 | 0 | 3 | 6 |
| 结束时距平面目标仍缩短 >10 mm / 20 | 4 | 0 | 1 | 3 |
| 有平面目标的任务成功 / 20 | 1 | 0 | 0 | 0 |

**对照初始权重**　原始 Qwen4 和 V9 第 3,000 步均成功 4/50，共同完成移开扑克牌、按订书机和摇瓶。V9 多完成了按铃，失去了移动罐子的任务。原始权重的物体轨迹只在 28 项上可核验，这里仅比较任务结果。

**V8 与 V9 的差异**　3,000 步两版都完成摇瓶、按订书机和按铃。V8 另完成放容器、水平摇瓶，V9 另完成移开扑克牌。成功数的双侧精确 McNemar 检验 p = 1.00。V9 千步至末步的接触抬升 p = 0.00052，属于探索性过程比较，未做多重检验校正。每任务一个种子，无法据此排名。

**训练步数**　V9 三个断点的首次远距离合爪依次为 11、6、3 项。去掉 5 项专家回放告警，抬升仍从 5/45 升至 12/45、19/45。2,000 到 3,000 步新增 12 项抬升，失去 4 项，配对 p = 0.077。末步所有回复都有可解析动作，仍有 424 轮出现规划拒绝。

**合爪与放置**　首次合爪以反馈的目标开度小于 0.2 为准，只看需张爪且各断点都发过该目标的共同子集。接触取任一手，距离取指令手到目标接触点的最短距离，无接触点时取物体中心。能计算目标平面距离的 20 项还包括盖章、交接等操作。V9 末步只有 8 项接触并抬升，只有 5 项在连续抬升同一目标期间向平面目标推进超过 10 mm。发出张开目标也不保证在正确的位置松爪。单次接触或升高不足以确认稳定抓取。

**相同输入复核**　依表中列顺序，沿用 V8 两源各 128 条验证样本，首步位移误差 FineART 为 42.55 / 46.49 / 43.56 / 44.12 mm，HY-UMI 为 22.23 / 23.61 / 21.70 / 22.04 mm。放杯 10 个场景与 10 条指令交叉，首轮只选对目标侧 96 / 90 / 97 / 99 次，向目标侧发出低开度目标（<0.3）0 / 47 / 0 / 0 次。这里用贪心解码，100 次首轮预测不计闭环成功。

**可比范围**　复用 V8 和 V9 千步的逐轮记录。两个新增断点各跑 50 局，用随机种子 20261217 打乱任务顺序，事先从每项 nanoAstra paused 前 10 个种子中均匀抽 1 个，最多 45 轮。逐局核对种子、指令、首轮提示、双手状态和三张图，均一致。闭环温度 0.6，top_p 0.95，top_k 20。这里的 V8 和 V9 断点均用 TP2。采样顺序和数值细节会带来波动。四组中有任一组出现专家回放告警的 5 项均保留在主结果中，单列去除后的结果。

### V9 数据验收

Qwen4 用仓库中的 V9 配置训练。第 100 至 3,000 步，双源验证 loss 从 1.4767 降至 1.2339，数字损失从 2.7444 降至 2.1632。7 轮 VQA 每轮 3,938 题，未记录上下文溢出。旧版验证标签不同，跨版比较采用固定输入与同种子闭环。表中历史与标签修正的数量均只计训练样本。

| 数据源 | 训练 | 隔离验证 | 带历史 | 历史含开合 | 修正本轮标签 |
|---|---:|---:|---:|---:|---:|
| FineART（145 项） | 359,579 | 1,920 | 201,967 | 167,273 | 10,094 |
| HY-UMI（989 项） | 129,472 | 1,920 | 58,063 | 41,709 | 9,843 |
| 合计 | 489,051 | 3,840 | 260,030 | 208,982 | 19,937 |

**为什么改**　V8 的 490,000 条训练数据有 79,067 条带历史，前一轮回复均未包含夹爪动作。模型在评测时却能看到自己的开合指令。V9 只从当前观测帧及以前的实测轨迹重建上一轮，保留前轮文字和回复、本轮视图与状态。历史回复标记 `loss: false`。实测记录没有的控制器反馈留空。53,880 条训练样本里同一手先收窄后放宽，前后两轮分别给出全闭和全开目标的有 7,846 条。

**哪些标签变了**　V8 的短时变化检测会漏掉慢开合，少数片段在开合结束后继续到回弹。把开度归一到 0–1，检查事件结束后极差达到 0.10、事件前或未发令手极差达到 0.20 的片段。训练集补回 9,945 条慢开合，9,203 条截去回弹尾段，1,217 条只保留至少 40 mm 的有效接近，剔除 949 条。部分修整不改变最终回复。验证按同样规则处理，缺少的 4 条 FineART 和 2 条 HY 用原验证轨迹内同任务、同阶段的未用邻窗补齐。

**对照限制**　V9 同时改变历史与部分动作标签，无法单独估计历史的贡献。复用 V8 的固定输入和同种子闭环，分开看动作执行、接触后抬升、需要松爪时能否再张开、最终成功。新验证 loss 覆盖两源同分段标签，与旧表分开比较。HY 拿杯与放杯中，双爪张开、同手累计移动至少 40 mm 后给出低开度目标的示范从 112 降到 103。叠加无历史和双手朝前的起姿后，明确合爪示范仍为 0。要检验起姿泛化，需要另加来自独立任务或布局的示范。

**复核**　复用已有数值缓存重建，9 项输入与 22 项输出的 SHA-256 校验均通过，未对所有复用图片逐张重算哈希。两源训练和验证按轨迹隔离。492,891 条逐条重放，两代模型各用 7,680 条常规样本和 288 条流式训练样本复核实图编码、历史掩码和数字监督，未见超长、历史误监督或数字错位。另有 852 次训练夹爪动作的末帧净开度变化不足 0.10，方向一致，保留实测记录。训练仍按 FineART、HY-UMI、Honey 的 60%、20%、20% 抽取。3,000 步按期望约需 345,600 和 115,200 条动作样本。

**使用与复现**　数据在 `$DATA_DIR/processed/llm_wm/{fineart_transitions,hy_umi_transitions}`。两源各有 `train/train.jsonl`、`test/validation.jsonl` 和 `audit/`。查看 `provenance.json`、`verification.json`、`train_metrics.json` 及 `*_repairs.jsonl` 可追溯来源和逐条处置。复用的图片仍依赖原数据树。复现从仓库根目录运行，指定空闲工作路径。

```bash
audit="$DATA_DIR/processed/llm_wm/fineart_transitions/audit"
bash "$audit/reproduce.sh" /scratch/v9-rebuild
```

**训练配置**　[Qwen3.5-9B](../../../configs/training/sft/fast_action/v9_qwen3_5_9b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml) · [Qwen4-35B-A3B](../../../configs/training/sft/fast_action/v9_qwen4_35b_a3b_fsdp2_bf16_action_transitions_honey_vqa_num_loss.yaml)。与 V1–V8 共用 `configs/training/sft/fast_action/` 目录。将 `TRAIN_CONFIG` 设为所选 YAML 相对仓库根目录的路径。已用六节点、每节点 8 卡的参数执行 `--dry-run`。单卡批量 1，梯度累积 4，输出目录与 V8 隔离。

### V8 模型对照

**相同步数与批量**　Qwen3.5-9B 与 Qwen4-35B-A3B 均采用 FSDP2、BF16、全局批量 192、3,000 步，共 576,000 次样本抽取，含 Honey。两份配置都用 `tuner_type: full`。Qwen4 按配方冻结 indexer 和 PLE ngram 词嵌入。比较的是两份实训配方，模型结构、分词与冻结范围均有差异。

**通用视觉问答**　3,000 步时 Qwen4 在 MMMU、ERQA、CV-Bench 2D、3D 分别领先 5.89、1.50、2.86、2.67 个百分点，差值用原始分数计算。两者的 CV-Bench 成绩都低于各自起点。每轮 3,938 题，按原任务计分。

#### 3,000 步的 50 项闭环

以下为首批 50 局的专项记录。两组场景合并后的结论见[实验总对比表](#实验总对比表)。

**选择建议**　沿用 Qwen4 全参配方以便对照。Qwen3.5 适合快速检查数据和训练流程。两者在用手选择、目标接近和失败恢复上表现不同，不能只凭 9B 的结果决定另一模型是否继续训练。

| 同一任务、同一初始条件 | Qwen3.5-9B | Qwen4-35B-A3B |
|---|---:|---:|
| RoboTwin 判定成功 | 1/50 | 5/50 |
| 两边均无专家回放告警 | 1/45 | 5/45 |
| 有效动作轮数 | 2,211/2,211 | 2,052/2,052 |
| 整轮动作全部执行通过 | 1,845/2,211（83.4%） | 1,255/2,052（61.2%） |
| 规划被拒后，下一轮移动通过且无再次拒绝 | 157/355（44.2%） | 207/776（26.7%） |
| 前 5 轮最近距离中位数 | 95.3 mm | 59.0 mm |
| 前 5 个仿真动作步最近距离中位数 | 147.3 mm | 127.1 mm |
| 接触目标 | 43/50 | 49/50 |
| 接触且目标升高至少 20 mm | 16/50 | 24/50 |
| 连续两个动作步均接触同一目标且升高至少 20 mm | 16/50 | 23/50 |
| 放置点平面距离曾改善超过 10 mm | 6/20 | 12/20 |
| 结束时仍改善超过 10 mm | 2/20 | 4/20 |
| 需要张爪且两边都合过爪，之后同手再下达张开目标 | 12/23 | 10/23 |

**成功差异**　两边都成功的是按订书机。Qwen4 还完成了放容器、两项摇瓶和按铃。独有成功为 0 比 4，双侧精确 McNemar 检验 p = 0.125。当前 50 对支持优先试 Qwen4，尚不足以认定在更多种子下会稳定领先。两项摇瓶只判定瓶高。`shake_bottle` 种子 100007 的末帧瓶子升高 21.2 mm，夹爪已无接触，得分不能证明持续抓持或完成了摇动。

**失效位置**　Qwen4 更容易接近并提起目标，随后规划失败较多，放置改善也常在结束前丢失。固定前 5 个动作步，按 10 mm 容差计，Qwen4 更近 30 项、持平 5 项、更远 15 项。Qwen3.5 更容易执行和恢复，较少把手移动到正确位置。两者都能稳定给出合法动作，单看格式或离线位移会漏掉这些差异。

**计数边界**　距离取任一手到初始目标接触点的最小值，缺少接触点时用物体中心。前 5 轮用初始及前 5 轮执行后可见的观测，动作步按模拟器逐步记录。位置改善只统计有明确平面锚点的 20 项，按初始距离计算。30 项成功条件检查张爪，其中 23 项双方都给出过合爪目标。同手再开按执行反馈中的目标开度从低于 0.2 到高于 0.8 统计。接触、抬升和开度都是诊断指标，不能代替成功判定。

#### Qwen4 加训的收益

同一批 50 项上，原始权重、1,500 步、3,000 步的成功数为 **4、5、5**。从 1,500 到 3,000 步，新增成功的是放容器，失去的是开微波炉。后者有专家回放告警。去掉告警局后三个结果为 4/45、4/45、5/45。

- 前 5 轮最近距离中位数从 125.9 降至 77.6、59.0 mm。逐任务运动指令通过率的中位数从 53.0% 升至 84.6%、86.0%。一次回答可包含多个指令，因此整轮全部通过的要求更高。
- 两个微调断点有 49 对物体轨迹可核验。接触时抬升至少 20 mm 从 16 增至 23 局。按相同动作预算复核，其中 48 对均走满 5 步，3,000 步更近 18 对、持平 8 对、更远 22 对。没有看到稳定的单位动作定位优势。
- [V9 闭环对照](#v9-闭环对照)沿用这 50 项任务，新增首次合爪与目标接触的时序分析。

#### 后期断点的固定动作验证

FineART、HY-UMI 分别从 V8 验证中固定 128 个任务，每个任务 1 条，随机种子 42。逐行核对任务、索引、图像路径、样本哈希和参考动作。使用贪心解码，计算双手平移向量的平均欧氏误差，单位 mm。首步取第一个动作，累计取整段的净位移，无效回复按零位移计。原始 Qwen4 有 15 条无效，表中微调断点的 256 条均有效。

| 模型 | 步数 | FineART 首步 / 累计 | HY-UMI 首步 / 累计 | 只移动杯侧手 | 杯侧手接近量中位数 |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 0 | 83.28 / 147.27 | 68.50 / 86.34 | 81/100 | 0.0 |
| Qwen3.5 | 1,500 | 43.70 / 106.68 | 24.72 / 51.88 | 54/100 | 36.2 |
| Qwen4 | 1,500 | 44.29 / 101.33 | 23.84 / 45.87 | 93/100 | 117.0 |
| Qwen3.5 | 2,000 | 44.50 / 101.78 | 24.02 / 44.77 | 51/100 | 31.4 |
| Qwen4 | 2,000 | 43.02 / 97.40 | 23.45 / 45.03 | 96/100 | 67.85 |
| Qwen3.5 | 2,500 | 42.87 / 100.77 | 22.15 / 43.01 | 55/100 | 32.55 |
| Qwen4 | 2,500 | 43.68 / 101.15 | 22.08 / 43.06 | 96/100 | 41.75 |
| Qwen3.5 | 3,000 | 43.01 / 99.81 | 22.30 / 43.41 | 46/100 | 33.45 |
| Qwen4 | 3,000 | 42.55 / 99.71 | 22.23 / 42.88 | 96/100 | 72.55 |

3,000 步时，每个数据源按任务配对重采样 20,000 次，Qwen4 相对 Qwen3.5 的首步误差降幅在 FineART 的 95% 区间为 −0.94 至 1.84 mm，在 HY-UMI 为 −1.37 至 1.48 mm，均跨 0。两个模型加训后都没在四列误差上持续改善。

最后两列把放杯的 10 组指令与 10 个初始场景交叉，共 100 次首轮推理，只涉及 10 个场景。接近量按指令累计位移推算，不能当作实际轨迹。Qwen4 从 2,000 步起稳定选中杯侧手，但表中各断点都没有在 100 mm 内给杯侧手发出低于 0.3 的开度目标。

#### 单任务对照

**原始 9B、nanoAstra 与 V8 的放杯对照**　固定 10 局，最近距离取同侧手到初始抓取点的逐局最小值再取中位数。再张开指同侧手发出低于 0.3 的开度目标后又给出高于 0.8 的目标。

| 权重 | 成功 | 动作执行通过轮数 | 最近距离 | 合爪后再张开 |
|---|---:|---:|---:|---:|
| 原始 Qwen3.5-9B | 0/10 | 126/416 | — | — |
| nanoAstra-9B | 3/10 | 298/335 | 55.7 mm | 10/10 |
| Qwen3.5 · 1,500 步 | 0/10 | 416/450 | 85.4 mm | 4/10 |
| Qwen4 · 1,500 步 | 0/10 | 368/450 | 57.4 mm | 0/10 |

原始 9B 的 416 轮中，390 轮能解析出有效动作，126 轮执行全部通过。nanoAstra 的 335 轮中，335 轮有有效动作，298 轮执行全部通过。两组均从 `$WM_RUNTIME/eval/runs/qwen3_5_9b_step1000_20261212/evidence.zip` 内的 `robotwin/{base_9b,nanoastra}/episode_*/trace.json` 复算。横线表示缺少同口径的过程统计。

#### 配对方法与复现

- 复用 nanoAstra `5a99fb76664c51df95843fda4fa6cbd69e7edc12` 的 50 个任务。按文件名排序后用 `random.Random(20261217)` 打乱，每项在前 10 个 paused 种子中等概率抽 1 个。每个模型各 50 局。只覆盖每项一个初始条件，不能估计同一任务内的方差。
- 沿用原版 `scripts/eval_robotwin.py`、`paused`、三视角、最多 45 轮。temperature 0.6、top-p 0.95、top-k 20、输出上限 2,048。SGLang BF16 关闭思考，上下文 16,384，服务种子 696727538。Qwen3.5 用 TP1，Qwen4 的原始权重与 1,500 步用 TP4，2,000–3,000 步用 TP2 并卸载 PLE 词嵌入。并行度与并发顺序会影响采样，不能保证输出逐字复现。
- 本机 RoboTwin 与 nanoAstra 指定的 `96c1feab` 有版本差异，41/50 个任务文件相同，逐任务未发现 `check_success` 改动。正式得分保留专家回放告警局，另报去除告警后的结果。只读记录物体和手的状态，不将真值输入模型。

### V8 动作分段对照

**构成**　FineART 36 万条、HY-UMI 13 万条，混合比例沿用 V7。HY 拿杯和放杯中，双爪张开、同手累计移动至少 40 mm 后给出低开度目标的样本从 1 条增至 112 条。

**Qwen3.5 放杯**　500、1,000 步放杯均为 0/10，900 轮均有有效动作。整轮执行通过分别为 426、387 轮。同侧手距初始抓取点的最近距离中位数为 154.0、140.3 mm，V7 全参 1,000 步为 195.8 mm。进入 50 mm 内的局数从 2 降至 0。500 步种子 100001 第 3 轮已经靠近至约 30 mm，但杯子已倒，此时才完全合爪。

**固定输入**　首轮 100 组交叉输入中，只移动杯侧手从 73 组降至 49 组，最大靠近量中位数从 35.2 降至 16.85 mm。两次近处合爪均为 0/100，nanoAstra 为 73/100。60 个固定后续状态中，最大单步平移不足 5 mm 的次数从 V7 全参 3,000 步的 46 次降到 V8 的 7、3 次。原地微动减少，抓取时机仍不稳定。

**验证口径**　旧验证集 1,920 条中有 1,249 条要求输出 5–8 步，V8 只训 1–4 步。固定 21 组相同图片、状态和提示，旧标签下 V7、V8 千步模型的平均 loss 为 1.047、1.628，新标签下为 1.945、1.455。仅将旧平移值改为一位小数，V8 就降至 1.355。旧版首步对照仍有退化，双方均有效的 FineART 137 条误差从 15.80 升到 17.80 mm，HY-UMI 192 条从 13.01 升到 14.40 mm。V8 在 FineART 的另一条回复 JSON 结构错误。

**加训到 1,500 / 2,000 步**　两次放杯均为 0/10。最近距离中位数降到 85.4 / 79.7 mm，进入 50 mm 内的局数增至 3 / 4。21 组同图按 V8 标签计算的 loss 从 1,000 步的 1.455 降至 1.429 / 1.400。固定首轮 100 组中，杯侧手累计平移更大的有 82 / 98 组，仅该手平移的有 54 / 51 组。近处合爪仍均为 0 组。无效的 4 / 1 条均计入分母。

**松爪时机**　两次各有 9 局给杯侧手发出低于 0.3 的开度目标，之后再次给出高于 0.8 目标的只有 4 / 3 局，nanoAstra 为 10/10。2,000 步种子 100007 第 3 轮合爪，第 5 轮杯子已移到杯垫附近，直到第 14 轮才发出完全张开的指令，第 15 轮杯子已倒。仅靠开合时序不能判断是否抓稳。

### V7 数据筛选对照

**数据变化**　补充 1,920 条 HY-UMI 独立验证，校正开合方向，排除快速开合起点与重复视图。无历史、双手朝前且张开的样本仅有 366 条。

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

### V5 失效位置和 V6 对照

- **能读懂指令，动作方向仍易错。** 固定 40 个 Place 输入，首轮回位从 33 次降到 0 次。将 10 条指令与 10 组三视角交叉，V5 两个断点分别有 90、70 次主要用手与杯子同侧，按指令净位移会让同侧手更近的只有 38、25 次。原版最近距离中位数 203、219 mm，nanoAstra 为 56 mm。
- **训练分布。** V5 不带历史的 392,660 条中，同组合三视角 98,021 条，双手同时朝前且张开为 0 条。V6 只改变坐标表达，无法把面对面双臂改成并排。按起点相差小于 15 cm、指尖方向 x 分量大于 0.9 筛选，V6 右手有 8,083 条，再要求开度大于 0.8 就只有 91 条。
- **验证口径。** V5 编号隔离仍有 15 个验证编号与训练关节序列完全相同，涉及 30/1,920 条。V6 从训练计划删除跨集合和训练内的重复编号共 456 个。固定验证保留一对内部重复。首轮姿态覆盖和去重同时变化，不能把差异全部归因于坐标。
- **V6 第 1,000 步**　与 V5 的第 1,000 步相比，首轮实际靠近超过 10 mm 从 2/10 增至 6/10，最近距离中位数从 203.2 降到 163.4 mm。4 局进入初始抓取点 100 mm 内，随后都退远超过 100 mm，最终 0/10。450 轮均有有效动作，392 轮执行全部通过。
- **V6 标定诊断**　恢复 ALOHA 基座标定后，执行通过样本的跟踪误差中位数从 20.19 降至 5.33 mm，但整轮执行通过数降至 328/450。4 局接近后仍退远，成功数仍为 0/10。
- **坐标对照**　固定 94 条无历史样本，旋转坐标后将预测转回原坐标。前后预测差从 8.38 降至 5.90 mm，旋转后与示范的误差从 17.67 变为 17.88 mm。V7 混入 HY-UMI 后，重点看能否在靠近后继续完成抓取。

### 闭环适配 · 1000 步

对照均为两版的第 1000 步。先区分起手误判和后续坚持错误目标。

| 检查 | Semantic | 闭环适配 | 发现 |
|---|---:|---:|---|
| 闭环版验证首步误差，44 条带示范 | 14.81 mm | 11.17 mm | 有正确历史时平均误差降低 |
| 同批中 94 条无历史 | 16.99 mm | 17.46 mm | 起手未见改善 |
| 放杯子首轮误选回位，原始 Place 指令 | 0/40 | 33/40 | 固定图像、状态和其余措辞，单换成 Put 后两版均为 0/40 |
| 只把上轮进度改成回位，下一轮也写回位 | 10/10 | 10/10 | 两版均受错误文字影响 |

动词对照将 4 条指令与 10 个初态交叉配对，贪心解码仅检查进度文字。原版仿真保留原始指令和采样参数，恢复基座标定后仍为 0/10。**不能把改写指令后的文字改善当作成功率。**

闭环版训练共 33,333 条回位相关目标，其中 32,444 条完全匹配 `Return to Home Position`。带历史样本中 98.43% 上下轮进度相同。纠错版替换 97,427 条历史进度，同文占比降到 47.16%。复测时保留原始指令与同一批种子，分别看回位、仅操作夹爪和成功局数。多项数据调整同时生效，独立贡献仍需消融。

### Semantic · 3000 步排查

V3 按双臂运动切分最长 45 帧的示范。四视角首步误差从 16.21 降至 14.94 mm。固定同一权重和 10 个初态，每组 450 轮。首轮输入相同，解码有随机性。仅当前轮组同时去掉历史与执行反馈，轮次重置为 1。

| 设置 | 后续典型平移 | 跟踪误差 | 双手均退至桌沿外 | 动作执行通过轮数 | 成功 |
|---|---:|---:|---:|---:|---:|
| nanoAstra 原版流程 | 1.37 mm | 17.56 mm | 161 | 373 | 0/10 |
| 仅当前轮 | 18.84 mm | 16.11 mm | 220 | 271 | 0/10 |
| 仅恢复基座标定 | 1.09 mm | 3.03 mm | 5 | 397 | 0/10 |
| 标定与仅当前轮 | 19.23 mm | 3.60 mm | 96 | 250 | 0/10 |

- **基座标定缺失会放大执行偏差。** nanoAstra 的临时目录丢失了 RoboTwin 识别标定所用的 `aloha-agilex` 字样。固定 2000 步模型的同一串回复重放 44 轮，[恢复标定](../../../wmllm/eval/README.md)后跟踪误差从 18.13 降至 1.63 mm。
- **清空历史能放大动作，也让执行失败增多。** 相同 138 条 FineART 输入下，去掉低位相机使首步误差增加 0.14 mm，平移坐标原点增加 1.77 mm。下一版优先检验多轮动作和坐标泛化，保留 9B 与原损失设置，方便对比。
