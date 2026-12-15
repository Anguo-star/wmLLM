# FineART 跨场景复验

[抓取精度复验](../../../reports/real2sim_precision.html) · [逐条查看真机与仿真](../../../reports/real2sim_transfer.html) · [轨迹清单](review.yaml) · [标定输入](calibration.yaml)

**当前只用于诊断。** 先看 36782。修复窄开度推扫误判后，历史估高下三种节拍都能搬运骰子，按实录时间只有每 6 帧发一次动作能入箱。环境默认节拍也未入箱。每 3 帧和逐帧回放时，骰子停在箱沿。仅把壁厚改成 8 或 4 毫米就都能落底，无法据此断定真实壁厚。再看 19926。按两种桌高估计都能入箱，但统一桌高降低 10 毫米并同步调整目标大小和位置后，抓前投影平均只变了 0.14 像素，仿真却抓空了。没有独立三维测量，不能用这些结果给真实动作打分。

## 从同一组观测重建

在 wmLLM 根目录运行。需要 [MuJoCo、Trossen 和 Stationary AI 资产](../batch_01/README.md)、FineART 原始 Parquet 和 Arrow 读取环境。已附抽取的抓前轮廓与俯视图标记。重建时不需要读视频。

```bash
P=examples/real2sim/transfer
OUT=$(mktemp -d)
python3 -m wmllm.real2sim review --review "$P/review.yaml" \
  --calibration "$P/calibration.yaml" --checks "$P/checks.yaml" --out-dir "$OUT/shared"
python3 -m wmllm.real2sim review --review "$P/review.yaml" \
  --calibration "$P/calibration.yaml" --checks "$P/checks.yaml" --use-history --out-dir "$OUT/auto"
```

- `shared` 使用首批 7 条估计桌高的中位数 −27.8 毫米。没有使用这 12 条动作的未来帧来定桌高。
- `auto` 是看到第一组结果后的补充对照。每 3 帧检查一次窗口开始前的关节记录，取桌面范围内的最低指尖。没有历史就不能采用此模式。指尖可能悬空或压在软垫上，最低点只是估计。也可以像首批那样取消全局桌高，为每条记录指定更早的 `floor_frame`。
- 两种方式都用原始 640 × 360 俯视图中的桌角和箱口四角校正投影，箱高假设为 64 毫米，长宽由对边均值估计，箱子按坐标轴对齐。已知外尺寸时可给单条记录指定 `bin_size`。腕图前 3 个轮廓拟合盒体，后 2 个只检查误差。所有手工标注都保存在此目录下。

## 怎么核对精度

- 有实测值时，在 `calibration.yaml` 的对应 `episodes` 条目里填 `table_z_mm` 和 `target_size`。前者是机器人世界坐标系里的支撑面高度，覆盖全局估计，不能与 `--use-history` 或 `floor_frame` 混用。后者按长、宽、高填写，单位为毫米，长边沿物体局部 X 轴。此时固定三维尺寸，仅拟合平面位置和朝向。堆叠场景还需要另建支撑物。随附记录没有可靠实测值，因此没有补填。
- 已知物性时可直接用场景 YAML 的字段。`target_physics` 支持 `mass_kg` 和 `friction`，`bin_physics` 支持 `wall_thickness_mm`、`floor_thickness_mm` 和 `friction`。箱子尺寸用外尺寸，摩擦参数按 MuJoCo 的滑动、扭转、滚动顺序填写。本批缺少独立测量，保留模板质量 0.08 千克、壁厚 16 毫米、底厚 8 毫米。
- 腕部相机有单独标定时，在同一条目中填写 `wrist`。可用 YAML 锚点在同一台设备上复用。只影响离线腕图建模，不修改动作时间、在线相机或关节记录。
  - `optical_to_mount_mm` 为 3×4 的刚体变换矩阵，前三列为正交旋转，末列为毫米平移。将相机光学系的点变到相机父刚体坐标系。省略时沿用 URDF 名义安装位姿。
  - `delay_frames` 是图像相对关节记录的非负延迟，允许小数。在图像帧号减去延迟处插值。缺少历史即报错，不读取未来帧。未知时保留原时间戳。
- 可选的 `--checks` 只增加离线检查。每条带物记录在 [checks.yaml](checks.yaml) 中对应抓前、搬运、松手后三个腕部实拍帧。必须与回放采样点严格对齐。`precision.json` 的 `matches` 要求依次为空手、指定手持有目标、空手。只查三个时刻的辅助抓持状态，无法评价接触力或抓空误报。
- `fit.json` 的 `scene_outline_error_px` 使用实际写入场景的参数。`scale_probes` 以拟合帧的平均光心为中心，分别把支撑面升降 10 毫米，调整目标位置和未知尺寸，保持已知尺寸不变。`drift_px` 是相对原模型的轮廓移动，`outline_error_px` 是相对实拍的误差。两者均为每帧 24 个方向的绝对差均值。
- 箱子随桌面升降，动作和节拍保持一致。用 `precision.json` 比较三组抓持和入箱结果，`invalid` 表示初始夹指会穿入桌面，未做该次回放。两组各有 11 条可双向复验，判定改变的分别有 5 条和 6 条。不要用哪组抓得住来选桌高。

## 如何做严格验收

在上面的复验命令末尾添加 `--strict`。程序会先保存报告，再在任一带物记录未通过时以非零退出码结束。随附 12 条没有独立三维测量，预期无法通过。

每个记录可以沿用三个帧号的简写，也可以用下面的完整格式。以下数值仅演示字段，不对应本批真机。标定集与验收集必须分开，不能把仿真输出填回真值。

```yaml
123:
  frames: [106, 130, 166]
  held: [false, true, false]
  target_mm: [[20, 300, 10], [15, 320, 80], [10, 350, 15]]
  tolerance_mm: 3
  success: true
```

- `held` 逐帧标明指定手是否持有目标。简写默认抓前和松手后为空，搬运时持有。真实抓空用三个 `false`。末帧应位于释放动作之后。
- `target_mm` 是同一目标中心在机器人世界坐标系下的三次独立实测 XYZ。`tolerance_mm` 按任务允许的误差预先设定。`success` 是真机的任务结果，与“是否搬运”分别核对。
- `precision.json` 中 `cadence` 按每 6、3、1 帧发动作分列结果。三种节拍均需逐帧持有状态一致、每个位置的欧氏误差在容差内、任务结果一致。`sample_status` 为 `matched` 才通过。已有证据冲突记为 `mismatch`，缺测且无冲突记为 `unverified`。
- 这只验收指定采样点。高度扰动另列，不能代表接触力、连续轨迹、不同工位或反事实动作通过。

## 复用建好的场景

```bash
S="$OUT/auto/19926"
python3 -m wmllm.real2sim observe --scene "$S/scene.yaml" \
  --observation "$S/observation.json" --out-dir "$OUT/start"
python3 -m wmllm.real2sim benchmark --episode-dir "$S" --repeats 5
```

`observe` 不依赖原始数据集，默认无图。新初态可以只换关节和物体位姿。换箱位、桌面、物体或工位后要复核场景。历史、分支答案、接触和判分均只用于离线校核。

## 先定位失败发生在哪一步

1. 看 `empty.json`。直接代入关节仍有干涉时，先核对真实装配、同步和碰撞几何。动作误差用两臂各自和合并统计的最差 P95。
2. 看 `layout.json`、`fit.json` 和 `clearance.json`。把盒子固定在初态，逐帧代入从初态到第二个决策点之前的关节读数。沿盒子三轴投影每个夹指碰撞体，`nearest_mm` 是最近一侧的距离下限，`both_mm` 是同一帧较远一侧的距离下限在所有帧中的最小值。正值可排除采样时刻接触，零不能证明接触。物体会移动时需另验。
3. 看 `loaded.json` 中的 `contacts`。`touched` 记录动作期间接触过目标的手臂，`held` 记录动作结束时辅助抓持的手臂。触碰、夹稳、松开和入箱要分开查。
4. 对照 `controls.json`、`cadence.json`、`bin_checks.json` 和 `branches.json`。先核对默认节拍、实录节拍、等待和半程对照，再看箱位扰动与动作分支。不要按是否成功反推标定值。

## 验证范围

- FineART Recovery 的 `audit/plan.json` 预留记录。按颜色分拣、物品入箱、按尺寸分拣、骰子抓放各 8 条。每条只选一个标注窗口，含首尾。按 8 毫米滑块行程分为左、右、双爪，每个任务各 3、3、2 条。分组只用于选样，不等价于交接标签。未与首批 20 条或 8691 重叠。
- 32 条都查空场，其中 12 条根据目标形状和抓前可见性额外做带物复验。积木和骰子都近似为盒子，未还原堆叠、其他物体、透明材质物理特性和柔性物。每条的两种桌高及其所有分支始终算同一来源。
- 统一桌高和历史估计下每 6 帧发送动作分别有 2 条、5 条仿真入箱。三种节拍均复现搬运的分别有 4 条、6 条。19926 和 20086 还同时通过默认节拍、三档末端跟踪及四次箱位平移。20086 的滑块 P95 仍超过 6 毫米。未验证陌生机器人、独立工位、单帧全自动重建和真机反事实结果。
