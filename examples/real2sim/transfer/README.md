# FineART 跨场景复验

[逐条查看真机与仿真](../../../reports/real2sim_transfer.html) · [轨迹清单](review.yaml) · [标定输入](calibration.yaml)

**先看 19926、8487、36766。** 第一条在两组设定下都能入箱，第二条对桌高和箱位敏感，第三条连骰子都碰不到。当前只用于诊断，不能据此给真实动作打分。

## 从同一组观测重建

在 wmLLM 根目录运行。需要 [MuJoCo、Trossen 和 Stationary AI 资产](../batch_01/README.md)、FineART 原始 Parquet 和 Arrow 读取环境。已附抽取的抓前轮廓与俯视图标记。重建时不需要读视频。

```bash
P=examples/real2sim/transfer
OUT=$(mktemp -d)
python3 -m wmllm.real2sim review --review "$P/review.yaml" \
  --calibration "$P/calibration.yaml" --out-dir "$OUT/shared"
python3 -m wmllm.real2sim review --review "$P/review.yaml" \
  --calibration "$P/calibration.yaml" --use-history --out-dir "$OUT/auto"
```

- `shared` 使用首批 7 条估计桌高的中位数 −27.8 毫米。没有使用这 12 条动作的未来帧来定桌高。
- `auto` 是看到第一组结果后的补充对照。每 3 帧检查一次窗口开始前的关节记录，取桌面范围内的最低指尖。没有历史就不能采用此模式。指尖可能悬空或压在软垫上，最低点只是估计。也可以像首批那样取消全局桌高，为每条记录指定更早的 `floor_frame`。
- 两种方式都用原始 640 × 360 俯视图中的桌角和箱口四角校正投影，箱高假设为 64 毫米，长宽由对边均值估计，箱子按坐标轴对齐。已知外尺寸时可给单条记录指定 `bin_size`。腕图前 3 个轮廓拟合盒体，后 2 个只检查误差。所有手工标注都保存在此目录下。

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
- 统一桌高和历史估计下分别有 2 条、4 条按实录节拍入箱。19926 和 20086 还同时通过默认节拍、三档末端跟踪及四次箱位平移。20086 的滑块 P95 仍超过 6 毫米。未验证陌生机器人、独立工位、单帧全自动重建和真机反事实结果。
