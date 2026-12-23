# FineART 第一批 · 黄块入灰箱

[逐条看真机与仿真](../../../docs/assets/archive/real2sim_batch_01.html) · [固定名单和拟合帧](review.yaml) · [离线复验程序](../../../tools/sim/review_real2sim.py)

**先看 [8185](8185/scene.yaml)**。这条左臂记录在两种节拍下都能把黄块放入灰箱。把动作加密到每 3 帧或每帧一次，末端位置和角度仍达标。全批 7 个带物场景都是开发样本，暂不用于真机接触奖励。

## 先启动一个场景

在 wmLLM 根目录运行。使用[现有 MuJoCo 环境](../README.md)和 Trossen 资产，无需 FineART 原始文件。8185 使用 `assisted_v3`。另需同一套 Stationary AI 的碰撞体定义，默认读取 `$WM_RUNTIME/assets/fineart_trossen_mujoco_20261207/stationary_ai/stationary_ai.xml`，也可以用 `WM_TROSSEN_MJCF` 指定文件。[加载器](../../../wmllm/env/bimanual_code/stationary_ai.py)会校验文件摘要。

```bash
OUT=$(mktemp -d)
P=examples/real2sim/batch_01/8185
python3 -m wmllm.real2sim observe --scene "$P/scene.yaml" \
  --observation "$P/observation.json" --out-dir "$OUT/start"
```

`scene.yaml` 描述机器人、尺寸、固定布局和目标。`observation.json` 只给本次关节状态和目标位姿。上面的命令生成 `$OUT/start/task.jsonl`，可用于 [reset、step 和快照](../README.md#共用一个环境做探索)。默认无图。新初态只需再绑定观测。

## 从 20 条记录重建

```bash
python3 -m wmllm.real2sim review \
  --calibration examples/real2sim/batch_01/calibration.yaml \
  --out-dir "$OUT/batch"
python3 -m wmllm.real2sim benchmark --episode-dir "$OUT/batch/8185" --repeats 5
```

最后一条命令按默认节拍检查整段与逐步执行是否一致，另测更换初态和每步耗时。默认无图，不计原始数据读取、进程间通信和模型推理。

[标定表](calibration.yaml)只在离线重建时读取。省略 `--calibration` 可重跑初版，仓库中的 [8508](8508/scene.yaml) 和 [8256](8256/scene.yaml) 仍保留初版配置，便于对照。查看修正后的 7 条记录请用 `$OUT/batch/编号/scene.yaml`。

使用 `$DATA_DIR/lerobot/FineART/data/chunk-000/file-04{1,2,3}.parquet` 和已有的 Arrow 读取环境。未设置 `DATA_DIR` 时沿用项目默认路径。使用新的输出目录，按原始编号生成子目录。只复核部分记录时可把 [review.yaml](review.yaml) 复制到同目录并保留相应条目，通过 `--review 路径` 指定。

| 每条记录的文件 | 用途 |
|---|---|
| `empty.json` | 20 条都有。空场动作跟踪。逐帧代入真机关节，分开记录双臂干涉 `frames` 和同臂自碰撞 `self_frames` |
| `scene.yaml`、`observation.json`、`task.jsonl` | 7 条有抓前轮廓和可用形状先验的单臂记录。可单独启动 |
| `layout.json`、`cadence.json` | 启用标定的 7 条记录另有桌高、箱位、投影残差和三种动作间隔的回放结果 |
| `fit.json`、`loaded.json` | 拟合帧、留出的轮廓检查帧、双臂端点误差、目标接触和判分 |
| `reference.json` | 离线示范、帧号和时钟。仅供复验 |
| `controls.json`、`bin_checks.json` | 默认时钟、等待、半程对照，以及实录时钟下的箱位偏移 |
| `branches.json` | 两个决策点的动作前缀长度、替换指令、参考与分支终态。沿用示范后缀，固定场景，无随机采样 |

## 怎么估计几何

1. 在窗口开始前找一次夹爪闭合，记录指尖最低时的 `floor_frame`。用四个指尖盒的最低点估计桌高。夹爪未触桌或桌面不平时会有偏差。
2. 在初态或更早的俯视图上标出桌面远端两角和箱口四角。固定标称相机位置，用两条射线估计旋转，再将箱口投到估计高度。灰箱按估计外尺寸、与坐标轴平行摆放。这个校正只用于估计箱位，渲染相机保持原样。
3. 用抓前腕图轮廓拟合黄块。8445 根据第一张轮廓将长宽比从 2 调为 3。留出的图只检查误差。每条记录独立拟合，不能用同一条的回放成绩证明跨场景泛化。
4. 使用配套前臂、腕部和三段夹指碰撞体。对盒状物体，指令和实际指尖净开口都能容纳最短边、两侧不再同时接触时才松开。仍检查释放高度和箱底接触。短周期动作补偿伺服阻尼。执行时不读取未来帧。

## 数据边界和误差

- 沿用[事先选定的 20 条](../../../docs/assets/archive/real2sim_scene_plan.html)，每条只用一个窗口，不含 8691。原窗口首尾都计入。观测按第 7 和 14 个数取两侧滑块，仅适用于本批 Trossen。每隔 6 帧编译一个动作，保留末帧。空场用完整窗口，带物回放从最后一帧拟合观测开始，比原标注多看 18 帧以覆盖松爪。
- `mask_编号.png` 是人工复核的目标二值轮廓。按 `silhouettes` 顺序竖排，每帧 640 × 360，来自 `arm` 对应的腕部相机。前 `fit` 帧用于估计平面位置、宽度和朝向，剩余帧仅检查轮廓。初版长宽比 `aspect` 取 1 或 2，高度等于宽度。这些是几何假设。换物体要重选形状和轮廓。新记录应另存清单，配同名轮廓。
- 初版 `bin_xy` 是灰箱中心的人工估计值，启用标定后由投影结果替代。用俯视图箱口中心、参考相机参数和假设的箱沿高度反投影，取整到毫米。8256 初估 X 为 313 毫米，首次回放失败。再用抓前腕图 1083 和 1088 帧的近壁底边估出 X 约 211 毫米，加半长 75 毫米得到 286 毫米。该条用于诊断箱位敏感性，不能作为盲测。
- 未标定的记录使用桌高 −46 毫米。带物回放沿用质量 80 克、默认摩擦和辅助抓持。只放入目标和灰箱，省略已有箱内物与邻近物体。真实质量、开口、手眼标定及接触力尚未独立测量。末端对照使用相同机器人几何，不能代替外部测量。
- `decisions` 选抓取和松爪附近的两个帧号，取不早于它的第一个动作端点。从相同前缀分别改变一次相对指令，X 减或加 30 毫米，或滑块多开 6 毫米。后续相对指令不变，偏移可能持续。结果仅表示仿真敏感性。所有示范与分支跟随父轨迹划分。
