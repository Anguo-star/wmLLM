# Real2Sim · 离线建模，造数与训练共用

[看效果与误差](../../docs/simulation.html) · [接入新任务](../../docs/simulation.html#onboarding) · [一条 RL 任务怎么用](../../docs/rl.html#rl-task)

<details>
<summary>查建模分布与两批复验</summary>

- [场景规划](../../docs/assets/archive/real2sim_scene_plan.html) · 151 个任务的真实分布与八类操作的建模顺序
- [首批 20 条](../../docs/assets/archive/real2sim_batch_01.html) · [复跑方法](batch_01/README.md)
- [扩展 32 条](../../docs/assets/archive/real2sim_transfer.html) · [其中 12 条带物体复验](../../docs/assets/archive/real2sim_stability.html) · [复跑方法](transfer/README.md)

</details>

**先准备环境，再反复使用。** 一个工位有一套带版本的模型，同一工位上不同时间的观测可以生成多个初态。训练进程只加载任务清单。新机器只有一张图时，缺少机器人几何、尺度或接触记录的部分要先标为未知。

## 一个场景一份 YAML

**换场景，换 `--scene`。同一场景再来一帧，只换 `--observation`。** 在仓库根目录运行下面的例子，需要已安装的 MuJoCo 子环境和机器人资产。样例自带首帧照片和关节读数，无需原始数据集。

```bash
OUT=$(mktemp -d)
python3 -m wmllm.real2sim observe \
  --scene configs/real2sim/scenes/fineart_yellow_bin.yaml \
  --observation examples/real2sim/first_frame/observation.json \
  --out-dir "$OUT/start"
echo "$OUT/start/task.jsonl"
```

打开[黄块入箱的配置](../../configs/real2sim/scenes/fineart_yellow_bin.yaml)，复制一份就能改场景。

| 想改什么 | 填在哪里 |
|---|---|
| 黄块尺寸、质量、颜色 | 在 `yellow_cube` 改 `dimensions_mm`、`mass_kg`、`rgba`。尺寸按 X、Y、Z 填全长，26 毫米的方块写 `[26, 26, 26]` |
| 箱子尺寸、摆放位置 | 箱子填外尺寸和中心 `center_mm`。桌面高度为 −46 毫米，箱高 64 毫米，贴桌放置时中心高度为 −14 毫米。壁厚和底厚可填 `wall_thickness_mm` 和 `floor_thickness_mm` |
| 要抓哪个物体、放进哪个箱子 | 在 `task` 同时改指令和 `goal`，名称要与物体列表一致 |
| 手臂姿态、黄块当前位姿、可用视角 | 每次随[观测](first_frame/observation.json)传入。可提供同步照片，或直接传[已有位姿](fineart_yellow_bin/observation.json) |

**保存和复用**　FineART 真机回放的 `build`、`variant` 和 `calibrate` 会导出 `scene.yaml`。保留这一份就能用同一套代码和资产重新生成初态。通过 YAML 执行 `observe`，同时得到带版本的 `model.json` 和可直接重置的 `task.jsonl`。造数和 RL 读取任务清单，执行动作时不解析 YAML。旧的 `--model model.json` 入口仍可用。

**只回放机器人状态**　[场景目录](../../configs/real2sim/scenes/)中的 `fineart_trossen.yaml`、`droid_panda.yaml`、`bridge_widowx.yaml` 和 `hy_umi.yaml` 只需指定程序、机型和帧率。配合下方 `sample` 生成的对应机型观测使用。它们不计算接触或抓放奖励。

## 看一次完整回放

打开[真机与仿真逐步对照](../../docs/assets/archive/real2sim_ep08691.html)，可离线切换顶视、右腕、校正前后、执行时钟、位置扰动和属性变体。页面里有建模过程、目录分工和原始动作。

**换数据源或机械臂，先用 [sample](#切换真机数据与机械臂)。** 关节和末端回放已验证四种数据。完整的抓放、定位与判分流程用第 8691 段演示，另有两批带物回放用于排查误差。该例[末端航点通过，夹爪和画面仍需核实](../../docs/assets/archive/real2sim_ep08691_audit.md)。使用辅助搬运，请勿用它给真机策略排名。

```bash
OUT=$(mktemp -d)
python3 -m wmllm.real2sim demo --out-dir "$OUT/local"
# 可选。需要真实数据，重新拟合黄块并生成完整对照页
python3 -m wmllm.real2sim demo --rebuild --out-dir "$OUT/rebuilt"
```

分别打开输出目录下的 `index.html`，每一步的物体中心和判定保存在 `run.json`。默认模式只需要共享环境与机器人资产。完整重建需要原始 Parquet 和对应的两路真机照片，可用 `--images` 指定照片目录。重建会从四帧右腕图重新估计黄块几何并核对配置，再比较四个导出文件。原始照片和诊断页面仅供离线复查。

页面把两种初态分开对照。离线重建用第 443、455、464、473 帧共同拟合尺寸和位姿。首帧定位复用已建模的尺寸，位置和朝向只从第 443 帧恢复。两者共用一段记录，评估泛化要换未参与建模的轨迹。

## 切换真机数据与机械臂

在仓库根目录执行。默认从 `$DATA_DIR` 下定位数据。用 `--root` 可直接指定包含 `meta/` 的目录。每次输出到新目录。

```bash
OUT=$(mktemp -d)
python3 -m wmllm.real2sim sample --source fineart --episode 8691 --frame 443 --out-dir "$OUT/fineart"
python3 -m wmllm.real2sim sample --source droid --subset success --count 30 --out-dir "$OUT/droid"
python3 -m wmllm.real2sim sample --source bridge --out-dir "$OUT/bridge"
python3 -m wmllm.real2sim sample --source hy --subset table_000 --out-dir "$OUT/hy"
```

| 数据源 | 实际记录 | 重置与回放 |
|---|---|---|
| Nero | 两套倒米示教，每臂 7 个关节角和夹爪开口（米），20 Hz | 用拟合的 URDF 计算各臂法兰位姿，与双臂实录对照。可按子任务生成 RUA 策略 |
| FineART | Trossen，每臂 6 个关节角和 1 个滑块读数 | 双臂 URDF 正运动学。滑块单位米。另有带物体的专用场景 |
| DROID | Franka Panda，7 个关节角，夹爪单独一列 | 单臂 URDF 正运动学。按[采集端定义](https://github.com/droid-dataset/droid/blob/main/droid/franka/robot.py)将闭合比例映射到手指行程，0 全开、1 全闭。用记录的末端位姿复核 |
| BridgeData2 | WidowX，单臂 XYZ、滚转、俯仰、偏航和夹爪读数 | 按[数据布局](https://openreview.net/pdf/dc862045d18a9d8b9fbe2a222b07f689d60fab73.pdf#page=22)恢复末端位姿。保留原始夹爪值，包括大于 1 的测量 |
| Hy | 双手 UMI，每侧 XYZ、四元数 XYZW、夹爪读数 | 双末端位姿回放。Lance 实列为 `observation_state`，两维 `action` 仅表示夹爪 |

**通用回放环境 `kinematic_replay`** 接收按臂名组织的绝对目标，返回末端位姿和可用的关节读数。Bridge 和 Hy 没有实测关节角，`qpos` 和未标定的 `carriage_mm` 保持空值，原始夹爪保存在 `obs.extra["gripper"]`。运动学回放不模拟力、碰撞或抓放，`success` 为 `None`。它可用于状态转换和轨迹校核，不能作为接触奖励。

`sample` 只读状态、索引、时间及可选的对照位姿。默认只取一帧。输出 `scene.yaml`、`model.json`、`observation.json`、`task.jsonl` 和 `check.json`。`--count` 大于 1 时额外回放并单独保存后续目标 `reference.jsonl`。

**带走自定义机型**　预设 YAML 按名字查找机型。`sample` 导出的 YAML 已包含关节顺序、末端连杆、夹爪单位和可用的 URDF 校验值。换到另一台已配好资产的机器，无需原数据集或自定义机型表。

```bash
python3 -m wmllm.real2sim observe --scene "$OUT/droid/scene.yaml" \
  --observation "$OUT/droid/observation.json" --out-dir "$OUT/reset"
```

下面用 DROID 的第一个后续目标演示交互接口，可在已配置的 wmLLM 环境运行。

```bash
.venv-real2sim/bin/python - "$OUT/droid" <<'PY'
import json, sys
from pathlib import Path
from wmllm.api.types import ActionChunk, ActionSpace, TaskSpec
from wmllm.env import create_env

folder = Path(sys.argv[1])
task = TaskSpec.from_dict(json.loads((folder / "task.jsonl").read_text()))
space = ActionSpace(json.loads((folder / "check.json").read_text())["action_space"])
with (folder / "reference.jsonl").open() as stream:
    target = json.loads(next(stream))["arms"]
env = create_env(task.env_name)
try:
    initial = env.reset(task)
    result = env.step(ActionChunk.from_arm_targets([target], space=space))
    print(initial.arms, result.observation.arms)
finally:
    env.close()
PY
```

**换数据格式**　在 [profiles.json](../../configs/real2sim/profiles.json) 的 `sources` 增加一条配置，声明数据目录、列名与宽度、表示方式、臂顺序和机器人 ID。可用 `indices` 从按列拼接的向量中选取或重排通道。关节角单位弧度，XYZ 单位米。用 `--profiles` 可加载自己的配置文件。

**换机械臂**　在 `robots` 填写每臂的关节名顺序、末端连杆、可选对称手指和夹爪单位。URDF 路径相对 `$WM_RUNTIME/assets`。适用固定基座、旋转关节和可选平移手指，所有活动关节均需显式映射。运行时校验 URDF 哈希。运动学只加载关节树，同一机型连续重置可复用。新机型如需带物体仿真，还要提供碰撞体、控制器、相机和工位标定，再做独立接触验证。

**本地复验**　10 个窗口共 1,040 帧。FineART 第 8691 段从 443 帧起取 182 帧，DROID 两个分区分别 471、220 帧，Bridge 23 帧，Hy 六张表各 24 帧。Hy 的 `table_001` 第 0 段首帧全零，显式指定 `--frame 1`。`table_005` 本地分片不全，使用 `--episode 123`。读取器会拒绝无效姿态、缺失分片和跨段窗口。DROID 两段的末端位置与记录相差小于 0.00004 mm，反映同一运动学约定下的数值一致性，不能代表真机物理精度。

**依赖**　读取进程优先使用 `REAL2SIM_DATA_PYTHON`，其次为仓库下的 `.venv-real2sim/bin/python`，最后尝试已有的 swift-py311。MuJoCo 继续由独立环境运行。需要新装读取环境时执行下列命令。只读 Parquet 时可省略 pylance。

```bash
uv venv --python 3.11 .venv-real2sim
uv pip install --python .venv-real2sim/bin/python numpy pyarrow msgpack pyyaml pylance
```

## Nero 倒米物理仿真

**从指令到现场试验**　在「Nero · 按指令生成真机试验包」输入「把蓝杯里的米倒入红杯」或「蓝→红→黄→绿」。与 CLI 的 `python -m wmllm.real2sim trial --bundle "$BUILD" --instruction '蓝杯→红杯' --out-dir "$ONE"` 共用后端。可下载分段轨迹、参考图和报告，并按版本复核现场记录。[设备端接入与试验步骤](../real_robot/nero.md)包含仅相机对齐、无运动探测和受监护执行。当前只支持复摆训练示教。12 条留出数据中 9 条指令能匹配，0 条通过初态检查。尚未验证真机倒米效果。

「题库与数据 → Real2Sim → Nero · 倒米物理仿真」可以选一条初态或整组，切换控制方式、俯视或侧视，拖动时间轴复核滑落、倾倒和放置。原有模型从「Nero · 构建与验证 RUA 代码」生成。操作台与 CLI 共用[倒米评估器](../../tools/sim/nero_pour.py)，均不会向硬件发送命令。

在仓库根目录运行以下命令。若已有冻结目录，直接指定 `BUILD`。采集进程使用 `NERO_PYTHON` 或默认的 swift-py311，依赖 NumPy、SciPy、OpenCV 和 PyAV。隔离的物理进程使用 `NERO_PHYSICS_PYTHON` 或默认的 inspatio-py312，依赖 MuJoCo、NumPy 和 SciPy。

```bash
RUNTIME=$(python -c 'from wmllm.real2sim import inspatio_runtime; print(inspatio_runtime())')
RUN="$RUNTIME/outputs/native/pour_$(date +%Y%m%d_%H%M%S)"
BUILD="${RUN}_build"
python -m wmllm.real2sim nero build --out-dir "$BUILD"
python -m wmllm.real2sim pour --bundle "$BUILD" --fold dev --episode replay_both_pick103 \
  --mode ik --out-dir "${RUN}_single"
python -m wmllm.real2sim pour --bundle "$BUILD" --fold test --mode compare \
  --workers 4 --out-dir "${RUN}_test"
```

| 控制方式 | 输入和反馈 | 用途 |
|---|---|---|
| `recorded` | 原始真机指令经已拟合的伺服响应和双臂正运动学驱动夹指 | 对照实录末帧和可选称重 |
| `learned` | 冻结的多示教关节 RUA，使用首帧、任务颜色、关节反馈与副本试算 | 评估原策略在物理场景里的表现 |
| `cartesian` | 仿真杯位、阶段式夹爪目标和几何逆解检查 | 评估理想夹爪控制 |
| `ik` | 同一夹爪程序，解双臂关节目标，按实测速率重采样，经过伺服模型和正运动学再执行 | 检查运动响应引入的偏差 |
| `compare` | 四组使用同一个重建初态，各自重新初始化 MuJoCo | 分开比较各项通过数 |

**标定过程**　[桌面标定](../../tools/sim/nero_table.py)使用训练组内评分至少 4 分的记录。用杯口椭圆边缘和杯身颜色匹配任务顺序，从夹爪开口跨过 70 mm 的时刻提取闭合和松开附近的法兰位姿。联合估计桌面平面投影、双臂基座平移和偏航，以及沿工具 X 轴的有效夹持距离。假设两臂基座均水平，初始杯子直立，供米杯在右侧、四个杯垫槽位固定。用松开时刻估计各槽位中心。训练中 57 条可用，1 条定位不明确，164 对杯位中 160 对进入最终内点集。有效夹持距离约 143 mm。上述量是数据拟合值。换相机、基座或夹具后要重新标定。CLI 加 `--refit` 可在当前冻结训练集重算，结果写入输出目录的 `calibration.json`，[默认标定](../../configs/real2sim/nero_camera.json)带训练来源摘要。

**接触与颗粒**　[MuJoCo 模型](../../wmllm/env/nero_pour.py)以 2 ms 积分，20 Hz 控制，10 Hz 保存轨迹。夹指由运动目标驱动。杯体和 56 个等效颗粒均有自由关节，靠碰撞、重力和摩擦运动。夹指和杯子之间没有固定约束。每只杯子具有底面和 16 段杯壁，杯口开放。用杯体局部坐标逐帧统计颗粒，最终稳定 0.75 秒后结算，杯外颗粒计为洒落。仿真使用水平无限桌面，不能评价掉落桌边的风险。

[物理配方](../../configs/real2sim/nero_pour.json)中的杯子半径 34 mm、高度 85 mm、质量 12 g，等效颗粒半径 6 mm、质量 0.7 g，摩擦、浅 V 形指面和最小夹距 62 mm 都是建模假设。开发中平指面长时间夹持出现横滑，改成浅 V 形。固定横向抓取曾超出臂展，现用 75° 和 105° 的工具偏航。三杯依次使用 90°、94°、118° 倾角，单杯使用 118°。不同尺寸、摩擦、装填量下可能需要重调。

**通过条件**　各杯要有对应双侧夹指接触、抬升超过 35 mm、最终松开，杯身倾斜低于 20°，杯心距杯垫中心小于 42 mm，高度误差小于 8 mm。每个接收杯至少收到初始总量的 10%，合计至少 60%，洒落不超过 10%。这组阈值用于筛选仿真结果。定位失败保留在分母中。

**能力边界**　[夹爪程序](../../wmllm/agent/rua/nero_transfer.py)使用仿真杯位反馈，起步时两爪已在各自杯口上方。[几何逆解](../../wmllm/env/nero_ik.py)检查腕点臂展和 URDF 正解一致性，未知真实关节限位、从真机初态到预抓取姿态的路径、整臂自碰撞与环境碰撞。部分关节目标超出训练数据覆盖的角度范围，伺服预测存在外推。仿真通过不能作为真机执行许可。

**验证和复用**　`pour.json` 保存模型版本、来源、参数、初态、分项判定和失败。每个 `case_*` 包含场景、MJCF、逐帧轨迹和结果。实录及关节策略额外保留 `tools.npy`，夹爪策略成功求解时保留 `joints.npy`（左右臂各 7 关节角和夹距）。`nero.zip` 包含本次控制和物理代码，可在同版本仓库内用 `python -m tools.sim.nero_physics <解压后的单条 case 目录>` 复跑。复跑会写入该目录，应使用解压副本。

首帧投影与闭合位置的误差用于检查抓取几何。仅在实录指令运行结束后读取末帧，比较中央无遮挡且颜色可辨的杯口中心。视觉核验受遮挡和投影误差影响。末帧不参与控制。

新增独立记录的格式见下一节。用 `--fold fresh --root "$DATA_DIR/nero_validation" --mode recorded` 运行。可在每条采集目录加 `rice_mass.json`，例如下方单杯样例。各字段单位为克，按接收杯颜色列出每只杯子的实测量，合计与初始质量相差不能超过 2%。系统比较剩余量、每杯接收量和洒落量占初始质量的份额，未提供时报告空值。开发、测试和新增验证都不读取预留集的遥测与视频。

```json
{"initial_g": 40, "remaining_g": 3, "received_g": {"green": 35}, "spilled_g": 2}
```

### 本轮复核结果

物理版本 `29f5057b90e5` 使用 12 条留出实录的首帧，单杯、三杯各 6 条。调整臂展后重复使用了这组场景，结果属于工程回归。10 条预留记录仍未在倒米物理流程中解封。

| 控制方式 | 单杯通过 | 三杯通过 | 洒落颗粒合计 |
|---|---:|---:|---:|
| 实录指令 | 2/6 | 0/6 | 259/672 |
| 多示教关节 RUA | 0/6 | 0/6 | 168/672 |
| 夹爪目标 RUA | 6/6 | 6/6 | 12/672 |
| 逆解与伺服 RUA | 6/6 | 6/6 | 0/672 |

48 次仿真共 49,185 个保存时刻，每个时刻的颗粒总数均为 56。逆解与伺服分支有 15,842 步，最小径向余量为 16.59 mm，伺服跟踪最大位置偏差为 11.79 mm。各杯达到最小份额不意味着均分，例如 `replay_both_pick62_2` 三杯分别收到 7、34、15 个颗粒。

36 次抓取的首帧杯位与夹爪闭合点偏差 P95 为 17.23 mm。实录指令分支与 13 只末帧可辨识的杯位相比，中位偏差为 11.76 mm，P95 为 18.72 mm。其余杯位受遮挡等影响未计入。实录指令只有 2 条通过，三杯分配和洒落复现仍不可靠。没有逐杯称重数据，无法估计真实倒米量误差。新程序依赖精确的仿真杯位，其通过率不能用于推断真实成功率。

## Nero 多示教建模与冻结验证

在「题库与数据 → Real2Sim → Nero · 构建与验证 RUA 代码」构建、测试或验证新增记录。在「打开已保存结果」中查看误差表、失败分段和下载包。CLI 和操作台共用 [nero_lab.py](../../tools/sim/nero_lab.py)。这里使用 20 Hz 原始遥测，需 NumPy、SciPy 和 PyAV，默认使用 `$WM_RUNTIME/envs/swift-py311/bin/python`，也可设置 `NERO_PYTHON`。生成和验证都在离线环境执行。

```bash
RUNTIME=$(python -c 'from wmllm.real2sim import inspatio_runtime; print(inspatio_runtime())')
RUN="$RUNTIME/outputs/native/nero_$(date +%Y%m%d_%H%M%S)"
python -m wmllm.real2sim nero build --out-dir "${RUN}_build"
python -m wmllm.real2sim nero test --bundle "${RUN}_build" --out-dir "${RUN}_test"
```

**分组与隔离**　[配方](../../configs/real2sim/nero_lab.json)固定了 101 个 `source_episode_id` 的用途。102 条实录中，简化版 EP 21 和 22 同源，两条均进入训练集。原先用于拟合 URDF 的两套前 10 条也都在训练组。构建按采集头信息核对清单，仅解析训练和开发组的动作、评分、分段和图像。此前的全量示教回放接触过整批数据，因此本次属于回顾性验证。预留是流程隔离，原数据仍可从示教工具读取。

| 分组 | 实录 | 使用范围 |
|---|---:|---|
| train | 68 | 全部拟合控制响应。评分至少 4 的 58 条构建技能，单杯 32 条、三杯 26 条 |
| dev | 12 | 单杯和三杯分别选取使逐条法兰位置 P95 均值最低的颜色权重 |
| test | 12 | 用冻结后的模型、代码和阈值对照真机实录。不得用其误差继续选参后仍称独立测试 |
| reserve | 10 | 日常构建、测试与操作台均不解封。最终复核时才通过 CLI 的 `nero reserve --bundle ... --out-dir ...` 读取，读取后应记录使用情况 |

**建模经验**　[数据适配器](../../tools/sim/nero_records.py)读取 `$DATA_DIR/collected_data/nero_collect_data/replay/<episode>`。从 `telemetry.jsonl` 提取 `command_arms[t]` 和 `arms[t+1]`，同一回合内配对。LeRobot 的 `action` 等于下一帧测量值，不能当作控制输入。每臂按 7 个关节角（rad）和夹爪开口（m）排列，左臂在前。[响应模型](../../wmllm/env/nero_twin.py)用非负最小二乘拟合最近 6 个指令的权重，按大跟踪误差段的实测速率估计饱和速度。开发集上，单用极端分位数限速时姿态 P95 为 3.48°。修正右臂倒米时的限速估计后降至 1.24°。仿真从一次初态开始，不逐帧注入实测值。正运动学沿用同一 URDF，各自相对本臂基座。

**代码生成**　[生成器](../../wmllm/agent/rua/nero.py)从训练事件学得单杯 11 段和三杯 21 段的顺序。每段提取 33 个控制目标节点，用训练时长中位数展开。根据任务中的颜色顺序、头部首帧外观及各颜色的空间分布加权组合 5 条训练示教。部分单杯原始视频缺失，按配方中核对过的 ID 读取裁剪导出视频的首帧。两套任务在开发集均选中 0 的额外颜色不匹配惩罚，仍按任务颜色顺序比较图像。执行期间没有新的视觉跟踪。`rua-sim` 最多每 8 步在独立副本试算一次，按预测残差修正目标。`rua-clean` 逐步根据关节反馈修正。两者均通过 RUA Driver，策略看不到验证集的动作、评分、时长或分段边界。

**读取结果**　[评估器](../../tools/sim/nero_eval.py)合并各时刻与两臂的误差后取 P95，关节列为每臂 7 个关节中绝对误差的最大值。以下为冻结测试组 37,289 次状态转移和 36,054 个策略执行步。阈值是本项目的离线筛选假设，未经过硬件验收。

| 对照 | 法兰 mm | 姿态 ° | 关节 rad | 开口 mm |
|---|---:|---:|---:|---:|
| 实测关节计算法兰 | 1.15 | 0.23 | — | — |
| 指令直接作为下一状态 | 9.39 | 3.90 | 0.0818 | 0.56 |
| 响应仿真 | 2.41 | 1.19 | 0.0199 | 0.44 |
| 响应仿真上限 | 10 | 2 | 0.025 | 5 |
| 策略按子任务对齐 | 151.75 | 17.45 | 0.4623 | 6.43 |
| 对齐后策略上限 | 30 | 10 | 0.15 | 10 |
| 策略按原始时钟 | 318.08 | 45.67 | 0.9471 | 40.99 |

响应仿真达到本轮阈值。策略模仿仍未达标。先完整运行策略，再按实录子任务重采样作诊断。原始时钟从首个子任务起对照到实录结束，策略提前结束时保持末态。换至第二只杯和抓取移动的偏差较大，可从 `replay_both_pick28` 复核。示教路径存在多解，轨迹误差不能换算为倒米成功率。仍缺双臂间外参、夹爪和杯体接触几何、米粒物性与任务结果独立测量，不能据此认定可上机。

**复用与追溯**　`nero.zip` 可解压为验证所需的目录。`bundle.json` 含配方、训练输入摘要、伺服模型和分段技能。`policy.py` 是生成的 Python 入口。`identity.json`、`split.json` 和文件摘要用于核对运行版本、分组及生成代码。验证时会重新生成并比对源码，不直接执行目录中的脚本。`report.json` 保存逐条输入摘要、实际选中的示教与权重、调用统计、各任务和各分段误差。`experience.json` 与 `EXPERIENCE.md` 汇总候选参数、选择依据、误差和最差样例。每次构建使用新目录。保留相应工作区代码和依赖版本，更改后重新构建并使用新的独立数据验收。

在同版本 wmLLM 中用已核对的代码和模型进行离线推演，`first_rgb` 为 720×1280 的 RGB uint8 图像，`initial` 为 16 维初态。以下示例从仓库根目录运行，先校验解压的版本和策略代码。

```python
from pathlib import Path
from tools.sim.nero_lab import frozen
from wmllm.agent.rua.nero import factory, image_feature, rollout

def predict(folder, colors, first_rgb, initial):
    bundle = frozen(Path(folder).resolve())
    make = factory(bundle["tasks"])
    policy = make(bundle, colors, image_feature(first_rgb))
    return rollout(policy, bundle["servo"], initial)
```

**新采集盲测**　先冻结构建，在独立目录 `$DATA_DIR/nero_validation/<episode>/` 放置相同 20 Hz 双臂记录，需 `meta.json`、`events.jsonl`、`telemetry.jsonl`、`labels.json` 和 `videos/rgb/head.mp4`。保持相同的阶段名称与次序，提供新来源 ID 和记录 ID。复用已有来源或与训练、开发遥测完全相同会被拒绝。若是实际策略执行记录，在 `meta.json` 填写 `policy_version` 对应 `identity.json` 的完整 `version`，并由独立人员在 `labels.json` 标记布尔值 `success`。只有版本匹配且有明确标签的记录才计入 `hardware` 的人工判定统计。版本归属由采集端声明，工具不连接真机。

```bash
python -m wmllm.real2sim nero fresh --bundle "${RUN}_build" \
  --root "$DATA_DIR/nero_validation" --out-dir "${RUN}_fresh"
```

## Nero 双臂倒米与 RUA 示教策略

打开「题库与数据 → Real2Sim」。在「回放真机轨迹」选择 Nero 可按任意窗口核对运动。在「从示教生成 RUA 策略」选择单杯或三杯、轨迹编号、执行模式和子任务。结果支持按阶段跳转、左右臂切换和下载策略。已有结果从「打开已保存结果」查看。操作台调用下方同一条命令，不需要模型账号。

默认从 `$DATA_DIR/collected_data` 读取两套 LeRobot v3 导出。单条命令也可用 `--root` 指向含 `meta/` 的分区。以下命令需要上文的读取环境和 MuJoCo 子环境。每次使用新的输出目录。

```bash
OUT=$(mktemp -d)
python -m wmllm.real2sim sample --source nero --subset pour_rice_simplified \
  --episode 0 --frame 831 --count 182 --trace --out-dir "$OUT/measured"
python -m wmllm.real2sim rua --subset pour_rice_simplified --episode 0 \
  --subtask 4 --execution-mode rua-sim --out-dir "$OUT/pour"
python -m wmllm.real2sim rua --subset pour_rice --episode 0 \
  --execution-mode rua-clean --out-dir "$OUT/three"

# 批量生成两套示教，也可追加 --subset 只选一套。操作台可直接打开此目录中的结果。
RUNTIME=$(python -c 'from wmllm.real2sim import inspatio_runtime; print(inspatio_runtime())')
python -m wmllm.real2sim rua --all --out-dir "$RUNTIME/outputs/native/nero_$(date +%Y%m%d_%H%M%S)"
```

**数据对齐**　单杯 `pour_rice_simplified` 有 52 条，每条 11 段。三杯 `pour_rice` 有 50 条，每条 21 段。按 `episode_index` 关联 Parquet、`meta/subtasks.json` 和 `meta/scores.json`，核对样本 ID、评分、帧数及连续性。旧 `nero_manifest.json` 的列表有 99 个位置与分段表不一致。子任务编号从 0 起，起止帧均包含。默认仅使用有标签的帧，因此三杯 EP 0 从第 38 帧开始。示教分数和失误杯序只供复核，低分示教也会按原样拟合。

**运动学标定**　[拟合脚本](fit_nero.py)读取每套第 0 至 9 条的关节角和法兰读数，估计旋转轴、零位方向和连杆偏移。运行 `OPENBLAS_NUM_THREADS=1 python -m examples.real2sim.fit_nero` 可复算，需要 NumPy、SciPy 和 PyArrow。[内置 URDF](../../configs/real2sim/robots/nero_dual.urdf) 供两臂分别做正运动学。其余 82 条合计 477,424 个单臂观测，法兰位置和姿态误差 P95 分别为 1.17 mm 和 0.25°，最大值为 7.00 mm 和 1.11°。这里检验关节和法兰记录的一致性。两臂均用各自基座坐标，不能据此计算跨臂距离。接触和倒米判分还需要双臂外参、夹爪几何、杯与米的物理参数及独立验证。

**策略生成**　[示教控制器](../../wmllm/agent/rua/demonstration.py)保留每段首尾，按线性插值误差递归补关键帧。关节容差 0.001 rad，开口容差 0.25 mm。每步是左右臂各 7 个关节角加 1 个开口（米）的绝对目标。导出数据的 `action` 已经是下一帧状态，生成器只使用实测状态，避免重复移位。默认 `rua-sim` 对每组最多 8 步在独立副本试算，检查终点后再执行，每组只含同一阶段的目标帧。`rua-clean` 逐步调用 `move`。执行偏离目标超过容差时中止。该策略复现单条示教，不随杯子位置变化重新规划，也不会下发真机命令。

**产物与复用**　批次的 `index.json` 汇总每条示教和相对路径。单条结果中，`rua_policy.json` 保存带模型版本的策略，`rua_calls.jsonl` 记录实际工具调用，`trace.json` 记录仿真状态，`reference.jsonl` 单独保存示教目标。`check.json` 的法兰偏差同时包含运动学和插值误差。生成时的评分、未来动作和判分信息都不会进入重置状态。用下面的代码可以脱离采集数据复跑策略。

```bash
.venv-real2sim/bin/python - "$OUT/pour" <<'PY'
import json, sys
from pathlib import Path
from wmllm.agent.rua.demonstration import rollout
from wmllm.api.types import TaskSpec
from wmllm.env import create_env

folder = Path(sys.argv[1])
task = TaskSpec.from_dict(json.loads((folder / "task.jsonl").read_bytes()))
policy = json.loads((folder / "rua_policy.json").read_bytes())
env = create_env(task.env_name)
try:
    print(sum(1 for _ in rollout(env, task, policy)), "frames")
finally:
    env.close()
PY
```

## 只用当前照片和关节生成初态

运行[黄块入箱示例](#一个场景一份-yaml)后，可核对定位结果。

```bash
cat "$OUT/start/localization.json"
```

- **输入**　给 `sample --source fineart` 输出的观测补上同一时刻的 `images`，即可使用上面的桌面模型。旧样例中的 `q14` 也兼容。按相机名提供原始 RGB 图像，路径相对观测 JSON。可用视角按现场提供，键的顺序不影响定位。相机参考内参对应 640 × 360，裁切、缩放或去畸变后的画面不能直接套用。采集端负责时间同步。
- **定位**　[视觉模块](../../wmllm/env/bimanual_code/vision.py) 用当前关节求腕部相机位姿，以桌面、已知半长和物体色相为约束，把候选长方体投回图像，比对 24 个方向的轮廓。恢复中心 XYZ 和绕竖轴的角度。正方形底面每 90° 等价，矩形每 180° 等价。仅适用于平放的 `box` 和 `beam`，高度由支撑面决定。
- **遮挡或同色物体**　可以用实例分割结果代替颜色。把 `images` 换成 `"masks": {"yellow_cube": {"cam_right_wrist": "cube.png"}}`，掩码为同分辨率单通道二值图。也可按物体混合使用掩码、照片和已测位姿。直接调用 `observe(model, obs, diagnostics={})` 时可传 RGB uint8 数组、布尔或 uint8 掩码。颜色相近、反光或局部遮挡仍可能误认，要求可靠身份时传实例掩码或实测位姿。
- **拒绝条件**　视角中没有完整候选、候选不唯一、投影平均宽度小于 20 像素、轮廓平均偏差超过宽度的 10% 等情况会舍弃该视角。多个有效视角按投影宽度平方加权。若中心偏离融合值超过短边的四分之一、对称等价后的角度偏离超过 20°，或没有可靠视角，则停止生成。几何筛选门槛不保证真机精度。
- **输出**　`localization.json` 记录模型版本、输入像素哈希、逐视角依据和位姿。`task.jsonl` 只含重置所需配置和来源摘要。离线生成一次，后续 `env.reset(task)`、`env.step(action)` 不读取照片，不做定位。默认不渲染。

在[抓空对照](../../docs/assets/archive/real2sim_ep08691.html#initial)中查看同一初态的五组结果。完整重建另存 `first_task.jsonl`、`first_audit.json` 和 `refined_actions.json`。补帧只影响离线回放，未改变策略接口和物理判分。

## 直接运行已有环境

在仓库根目录运行。需要共享的 Trossen 资产和已安装的 MuJoCo 子环境。默认使用 `$WM_RUNTIME/envs/fineart-mujoco-py310`，也可通过 `MUJOCO_PY_EXECUTABLE` 指定。入口只用 Python 标准库。以下命令不需要原始 Parquet 或图片。

```bash
P=examples/real2sim/fineart_yellow_bin
OUT=$(mktemp -d)
echo "$OUT"
python3 -m wmllm.real2sim benchmark --episode-dir "$P" --repeats 5
python3 -m wmllm.real2sim observe --model "$P/model.json" \
  --observation "$P/observation.json" --out-dir "$OUT/current"
python3 -m wmllm.real2sim variant --model "$P/model.json" \
  --properties "$P/properties.json" --out-dir "$OUT/variant"
python3 -m wmllm.real2sim observe --model "$OUT/variant/model.json" \
  --observation "$P/observation.json" --out-dir "$OUT/variant/current"
```

同一进程连续 `reset` 时，原初态直接恢复快照。关节或活动物体位姿改变时复用已编译的模型，清空上次接触、快照和首帧。几何、质量或固定布局变化时重新加载。

`benchmark` 分别测首次加载、相同初态和更换观测的耗时。最后一项 `changed_observation_reset` 在两组初态间交替，目标横移 1 毫米、首关节变化 0.001 弧度。如果重建了引擎，检查会失败。正式回放前恢复原初态。加 `--render` 可对比不出图、首步出图和每步出图。计时不含策略推理和 RPC。

| 文件 | 内容 | 谁读取 |
|---|---|---|
| [model.json](fineart_yellow_bin/model.json) | 程序标识、机器人资产校验值、桌面和固定布局、物体属性、任务条件、平面标定、版本 | 离线准备及新观测绑定 |
| [observation.json](fineart_yellow_bin/observation.json) | 当前 14 维关节状态、可用相机和活动物体位姿 | 新场景初始化 |
| [task.jsonl](fineart_yellow_bin/task.jsonl) | 可直接重置的 TaskSpec，包含模型版本和当前初态 | 造数和交互式 RL |
| [replay_twin_episode.json](fineart_yellow_bin/replay_twin_episode.json) | 示范动作、时间戳和参考终态 | 仅限离线回放及核对 |
| [properties.json](fineart_yellow_bin/properties.json) | 物体属性变化的例子 | 离线生成变体 |

**每个环境保留独立配置，共用代码和大资产。** 建议按工位、模型版本、观测编号分目录保存。日常调用只选一份 `scene.yaml`。为便于复验，可一并归档源码版本、`model.json` 和校核结果。原始[建模配置](../../configs/headless/fineart_real_ep08691_replay.yaml)记录数据来源和示范帧，供离线重建使用。资产哈希不包含资产本体，换机器时仍需安装匹配的运行环境。程序实现见[观测绑定](../../wmllm/env/bimanual_code/model.py)、[回放与判定](../../wmllm/env/bimanual_code/replay.py)和[物理引擎](../../wmllm/env/bimanual_code/engine.py)。程序标识选择仓库里的实现，配置中不执行任意代码。

## 变化应该放在哪里

| 变化 | 应该改哪里 | 需要重验什么 |
|---|---|---|
| 当前关节、目标位置、朝向、可用视角 | 只更新观测，复用已有模型 | 坐标、遮挡、初始碰撞 |
| 形状尺寸、颜色、质量、摩擦、容器壁厚和底厚 | 用 `variant` 修改具名物体属性，生成带父版本的新模型 | 视觉、支撑、抓取、碰撞、落位 |
| 杆端颜色、抽屉行程和阻尼 | 使用对应的几何生成器及其专属参数 | 可见性、运动范围和接触。真实入箱示例不覆盖抽屉任务 |
| 桌高、相机标定、固定布局 | 更新工位配置或重新标定 | 独立点定位、尺度、跨机位一致性 |
| 机器人、夹爪类型、传感器种类、柔性物体 | 新增或切换适配实现及其资产 | 控制、单位、碰撞、观测和独立真机验证 |
| 目标、任务阶段、允许的动作 | 更新任务规则和独立判分，保留物理模型 | 成功、失败、缺步骤、异常松爪和反例 |

改属性时还要检查关联条件。例如，把黄块改成蓝色后，原来的“抓黄块”指令也要改。加厚箱壁会缩小开口，需要重验物体能否放进去。`variant` 只修改指定属性，保留原任务指令和判分规则，不会自动推断这些变化。

**单位**　场景 YAML 填毫米全长。`variant` 的 JSON 和底层模型沿用米制，`size_m` 是三个半长，`wall_thickness_m` 和 `floor_thickness_m` 是完整厚度。摩擦三元组沿用 MuJoCo 的滑动、扭转和滚动参数，具体生效分量依赖接触维数。质量独立指定，改尺寸不会自动推断密度。`variant` 改变活动物体高度后会清空旧平面映射，改变静态容器高度时保持底面高度。直接改 YAML 时要同步调整容器中心。示例参数只说明变体机制，不代表实测值。

## 从已有模型绑定真实观测

已有上游定位结果时，可直接提供机器人坐标系下的 `pos_m`，或校正畸变后的固定相机目标中心 `center_px`。每个活动物体都要有当前测量或可用的视觉估计。缺失目标、未知物体和未标定的像素位置会报错。平面标定只用于 `center_px` 路径。原始 RGB 路径使用 URDF 和相机参考内参，无法从一张图片识别陌生机器的几何与动力学。

固定相机的平面标定使用 JSON，字段为 `camera`、`resolution`、中心高度 `z_m`、`fit` 和可选的 `holdout`。两组每行均为 `[u, v, x_m, y_m]`。拟合至少需要四个不共线的实测点。验收点应独立采集，覆盖实际工作范围。只适合固定相机和同高度目标中心，不能代替移动腕部的手眼标定、相机内外参或动力学辨识。

```bash
python3 -m wmllm.real2sim calibrate --model "$P/model.json" \
  --samples measured_points.json --out-dir "$OUT/calibrated"
```

标定后用 `--scene "$OUT/calibrated/scene.yaml"` 执行 `observe`。若修改桌高、活动物体高度、相机配置或机器人配置，旧平面标定会失效。移除 `planes` 和 `calibration_sha256` 后重新标定。实际移动相机也要重新标定，程序无法发现未记录的位移。

目标可写成 `{"camera":"cam_high","center_px":[u,v],"yaw_rad":0}`，其中 u、v 填数值。按检测顺序提供 `cameras`。默认不渲染，视觉任务在观测 JSON 中开启 `render_init` 或 `render_steps`。只有初始画面可以跨相同重置复用。多轮视觉策略需要新的图像时开启逐轮渲染。

## 共用一个环境做探索

在已有 wmLLM 训练环境运行。以下例子只使用初态，从同一快照分别探索等待和移动。实际训练用策略输出替换候选动作。

```python
import json
from pathlib import Path

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import TaskSpec
from wmllm.env import create_env

task = TaskSpec.from_dict(json.loads(Path("examples/real2sim/fineart_yellow_bin/task.jsonl").read_text()))
env = create_env(task.env_name)
protocol = FineARTEeDeltaProtocol(position_unit="cm", dynamic_views=True)
try:
    obs = env.reset(task)
    for command in ["wait", "move z +1.00"]:
        snapshot = env.snapshot()
        action = {"progress": "probe", "steps": [{"left": ["wait"], "right": [command]}]}
        result = env.step(protocol.parse_response(json.dumps(action)))
        print(command, result.success, result.execution_error)
        env.restore(snapshot)
finally:
    env.close()
```

快照只在本次 reset 内有效，restore 消耗一次快照。造数保存分支、后果和纠错记录。AReaL 使用 `fineart_replay` 环境、`task.jsonl` 任务清单和 `terminal_binary` 判分。无图任务只适合状态调试，视觉训练先准备对应观测。示范、判分状态和未来帧不得放进模型输入。旧的单轮 Swift 评分器不处理此环境。

## 从真机数据重新建模并验收

```bash
SPEC=configs/headless/fineart_real_ep08691_replay.yaml
python3 -m wmllm.real2sim build --spec "$SPEC" --out-dir "$OUT/build"
python3 -m wmllm.real2sim verify --spec "$SPEC" --gates 1,2,3,4 --out-json "$OUT/engineering.json"
python3 -m wmllm.real2sim audit --spec "$SPEC" --out-dir "$OUT/audit" --strict
```

`verify` 检查工程链路。`audit --strict` 只检查配置中的四帧拟合初态。若手选、自动、实录时钟或动作对照失败则返回 1，报告仍保存为 `audit.json`。它按左右臂和双臂合计检查带物体回放的 2 mm、1.5° 门槛及正负对照。首帧定位的独立对照用 `demo --rebuild` 复查。时差、接触穿透和可选视觉测量供诊断。即使这些检查通过，仍需在独立轨迹上验证指定用途。一次回放成功不会把模型标成真机已验收。

设计上参考了 [Code as Worlds](https://arxiv.org/abs/2608.27549) 的可执行世界表示、[AHa-3D](https://arxiv.org/abs/2612.15487) 的数值拟合和 [Real2Gym](https://arxiv.org/abs/2609.37089) 的交互回放与变体复验。当前实现复用仓库内的 MuJoCo 和 RPC，未把这些研究框架引入训练依赖。
