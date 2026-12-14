# Real2Sim · 离线建模，造数与训练共用

**先准备环境，再反复使用。** 一个工位有一套带版本的模型，同一工位上不同时间的观测可以生成多个初态。训练进程只加载任务清单。新机器只有一张图时，缺少机器人几何、尺度或接触记录的部分要先标为未知。

先打开[真机与仿真逐步对照](../../reports/real2sim_ep08691.html)，可离线切换顶视、右腕、校正前后、执行时钟、位置扰动和属性变体。页面里有建模过程、目录分工和原始动作。

当前版本只验证了 FineART Trossen 双臂的一条抓放示范。该例[末端航点通过，夹爪和画面仍需核实](../../reports/real2sim_ep08691_audit.md)。使用辅助搬运，请勿用它给真机策略排名。

```bash
OUT=$(mktemp -d)
python3 -m wmllm.real2sim demo --out-dir "$OUT/local"
# 可选。需要真实数据，重新拟合黄块并生成完整对照页
python3 -m wmllm.real2sim demo --rebuild --out-dir "$OUT/rebuilt"
```

分别打开输出目录下的 `index.html`，每一步的物体中心和判定保存在 `run.json`。默认模式只需要共享环境与机器人资产。完整重建需要原始 Parquet 和对应的两路真机照片，可用 `--images` 指定照片目录。重建会从四帧右腕图重新估计黄块几何并核对配置，再比较四个导出文件。原始照片和诊断页面仅供离线复查。

样例用第 443、455、464、473 帧拟合黄块，回放从第 443 帧开始。适用于离线重建。要测试只看到首帧就行动的策略，应另取未参与建模的轨迹，初态只用当时已能观测到的信息。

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

加 `--render` 可对比不出图、首步出图和每步出图。校核同时比较每一步的关节位置、速度、时间、成功标记和最终判分。计时不含策略推理和 RPC。

| 文件 | 内容 | 谁读取 |
|---|---|---|
| [model.json](fineart_yellow_bin/model.json) | 程序标识、机器人资产校验值、桌面和固定布局、物体属性、任务条件、平面标定、版本 | 离线准备及新观测绑定 |
| [observation.json](fineart_yellow_bin/observation.json) | 当前 14 维关节状态、可用相机和活动物体位姿 | 新场景初始化 |
| [task.jsonl](fineart_yellow_bin/task.jsonl) | 可直接重置的 TaskSpec，包含模型版本和当前初态 | 造数和交互式 RL |
| [replay_twin_episode.json](fineart_yellow_bin/replay_twin_episode.json) | 示范动作、时间戳和参考终态 | 仅限离线回放及核对 |
| [properties.json](fineart_yellow_bin/properties.json) | 物体属性变化的例子 | 离线生成变体 |

**每个环境保留独立配置，共用代码和大资产。** 建议按工位、模型版本、观测编号分目录保存。将对应的源码版本、四段式 YAML、`model.json` 和该版本的校核结果一起存档。资产哈希不包含资产本体，换机器时仍需安装匹配的运行环境。程序实现见[观测绑定](../../wmllm/env/bimanual_code/model.py)、[回放与判定](../../wmllm/env/bimanual_code/replay.py)和[物理引擎](../../wmllm/env/bimanual_code/engine.py)。程序标识选择仓库里的实现，配置中不执行任意代码。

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

尺寸沿用现有协议，`size_m` 是三个半长，单位为米。箱子的 `wall_thickness_m` 和 `floor_thickness_m` 是完整厚度。摩擦三元组沿用 MuJoCo 的滑动、扭转和滚动参数，具体生效分量依赖接触维数。质量独立指定，改尺寸不会自动推断密度。改变活动物体高度后需更新当前中心高度，旧平面映射会清空。静态容器默认保持底面高度。示例参数只说明变体机制，不代表实测值。

## 从已有模型绑定真实观测

上游感知给出与机器人坐标系对齐的 `pos_m`，或者校正畸变后的固定相机目标中心 `center_px`。每个活动物体都要提供当前位姿。缺失目标、未知物体和未标定的像素位置会报错。示例的关节来自真机，黄块尺寸、朝向和位置由四帧右腕照片拟合，桌面和两个箱子来自人工配置。这里没有从一张 RGB 图自动识别陌生机器的能力。

固定相机的平面标定使用 JSON，字段为 `camera`、`resolution`、中心高度 `z_m`、`fit` 和可选的 `holdout`。两组每行均为 `[u, v, x_m, y_m]`。拟合至少需要四个不共线的实测点。验收点应独立采集，覆盖实际工作范围。只适合固定相机和同高度目标中心，不能代替移动腕部的手眼标定、相机内外参或动力学辨识。

```bash
python3 -m wmllm.real2sim calibrate --model "$P/model.json" \
  --samples measured_points.json --out-dir "$OUT/calibrated"
```

更新后用新模型执行 `observe`。目标可写成 `{"camera":"cam_high","center_px":[u,v],"yaw_rad":0}`，其中 u、v 填数值。按检测顺序提供 `cameras`。默认不渲染，视觉任务在观测 JSON 中开启 `render_init` 或 `render_steps`。只有初始画面可以跨相同重置复用。多轮视觉策略需要新的图像时开启逐轮渲染。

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

`verify` 检查工程链路。最后一条命令在新版样例中返回 0。若手选、自动、实录时钟或动作对照失败则返回 1，报告仍保存为 `audit.json`。它按左右臂和双臂合计检查带物体回放的 2 mm、1.5° 门槛及正负对照。时差、接触穿透和可选视觉测量供诊断。即使这些检查通过，仍需在独立轨迹上验证指定用途。一次回放成功不会把模型标成真机已验收。

设计上参考了 [Code as Worlds](https://arxiv.org/abs/2608.27549) 的可执行世界表示、[AHa-3D](https://arxiv.org/abs/2612.15487) 的数值拟合和 [Real2Gym](https://arxiv.org/abs/2609.37089) 的交互回放与变体复验。当前实现复用仓库内的 MuJoCo 和 RPC，未把这些研究框架引入训练依赖。
