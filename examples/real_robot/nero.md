# Nero 双臂按指令试验

这条路径适用于**复摆同一工位、同一杯型、同一视角的受监护实验**。尚未做实机试验。新摆位不匹配时停止。缺少整臂碰撞检查、抓取确认、倒米量反馈和针对新场景的在线重规划。人员、障碍物、桌面、相机、杯型与装米量均需在现场独立复核。离线误差不代表真机成功率。

## 生成与复核

「题库与数据 → Real2Sim → Nero · 按指令生成真机试验包」和以下命令调用[同一个生成器](../../tools/sim/nero_trial.py)。操作台只生成、下载和复查记录，不开放控制接口。使用[建模环境](../real2sim/README.md#nero-多示教建模与冻结验证)与冻结的开发集构建。已有构建时跳过第一条命令。

```bash
python -m wmllm.real2sim nero build --out-dir "$BUILD"
python -m wmllm.real2sim trial --bundle "$BUILD" --instruction '把蓝杯里的米倒入红杯' --out-dir "$ONE"
python -m wmllm.real2sim trial --bundle "$BUILD" --instruction '蓝→红→黄→绿' --out-dir "$THREE"
```

三个目录变量指向不同的空目录。指令支持中文倒米句式、颜色箭头和采集数据的两种完整英文模板。第一只杯由右臂拿起，左臂按指令顺序处理其余一只或三只杯。重复颜色、未知任务、两个接米杯和否定句均拒绝。CLI 的 `--example` 可固定训练轨迹，例如 `replay_both_pick75`。不会回退到其他颜色或留出记录。

1. 只从冻结训练分组中按固定顺序选择首条颜色顺序完全相同、人工评分 5 分且通过校验的示教。核对输入摘要、固件、控制模式和记录速度。采集指令与测量状态可相差很大，因此沿实测关节路径插值，保留夹持时原始目标开口。每步关节变化不超过 0.012 rad，夹爪不超过 4 mm。路径任一点越界便拒绝整条示教。
2. 用冻结伺服模型执行与设备端相同的 [RUA 单步控制器](../../wmllm/agent/rua/nero_trial.py)。按重定时前的示教索引对比法兰、姿态、关节与开口，检查构建时的策略阈值。这是**训练样本自身复现检查**。这个控制器和跨示教混合策略、仿真杯位逆解策略各自独立。
3. 下载 `nero.zip` 并解压。核对 `reference.png`、`report.json`、`trial.json` 的指令、选中示教、两臂起始姿态、阶段和路径。每步 16 个数，左臂在前，每臂 7 个关节角（rad）和夹爪宽度（m）。包内记录父构建和控制代码摘要。通过可信渠道单独取得操作台展示的 64 位试验版本，核对本地代码版本。摘要用于发现变化，不验证操作者或来源身份。

## 现场先对齐

设备端使用本仓库同一版本，Python 3.11、NumPy、SciPy、PyYAML、带 V4L2 的 OpenCV。以 Linux 双臂 Nero 固件 1.21、AGX 夹爪宽度模式为接入目标。SDK 适配及内存收发测试基于 [pyAgxArm 9be4c68](https://github.com/agilexrobotics/pyAgxArm/tree/9be4c68f0d1978550e4ff1fa4b9df7199049742b)。其中关节反馈分四帧，适配器检查四帧时间戳，依赖该版本的解码器。安装可用 `python -m pip install 'git+https://github.com/agilexrobotics/pyAgxArm.git@9be4c68f0d1978550e4ff1fa4b9df7199049742b'`。参考[官方 CAN 接入说明](https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/nero/first_time_user_guide_can.md)和[运动、状态及电子急停说明](https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/nero/nero_api.md)。

在仓库根目录执行，以下为 Bash。将 `PACKET` 指向解压后的 trial.json，`HEAD_CAM` 指向对应的 1280×720 头部相机。每次运行用新的输出目录。

```bash
common=(--packet "$PACKET" --instruction '蓝杯→红杯')
python -m examples.real_robot.nero_edge align "${common[@]}" --head "$HEAD_CAM" --out-dir align_01
```

也可以把 `--head "$HEAD_CAM"` 换成 `--image head.png`。这一步不加载机械臂 SDK。`alignment.json` 的 `shift_px` 是目标减当前的像素坐标，正方向向右和向下。只在设备处于现场规定的安全状态时复摆。检查每个杯口偏差 ≤6 像素、杯垫槽位一致、杯体颜色采样每通道差 ≤18。相机支架、分辨率、光照变化或遮挡可能误判，需现场核实。

## 设备端探测与执行

**仅限具备现场安全措施、独立硬件急停、清空工作区和合格监护人员的工位。** 软件检查不能替代设备安全系统。程序不会上电使能、回零、复位、解除急停或把双臂移到起点。操作者须按现场规程核实设备状态、通道、限位和整段运动包络。采集批次的左右 CAN 顺序有互换，必须按现场接线填写 `LEFT_CAN` 与 `RIGHT_CAN`。设备需已在匹配起点、保持静止、CAN 关节控制、夹爪和关节驱动状态正常。禁止同时运行其他控制器。

```bash
devices=(--left "$LEFT_CAN" --right "$RIGHT_CAN" --head "$HEAD_CAM")
python -m examples.real_robot.nero_edge probe "${common[@]}" "${devices[@]}" --out-dir probe_01
```

`probe` 发送固件查询，检查相机、双臂和夹爪反馈，不下发运动指令。起点关节容差 0.01 rad，开口容差 4 mm。现场独立完成风险评估、检查全部路径并认可试验版本后，才可由本地人员调用 `execute`。将 `KEYBOARD` 指向本机 Linux 键盘的 evdev 路径，将 `REVIEWED_VERSION` 设为已独立核对的试验版本。切勿从待执行文件自动提取该值。

```bash
python -m examples.real_robot.nero_edge execute "${common[@]}" "${devices[@]}" \
  --approve "$REVIEWED_VERSION" --keyboard "$KEYBOARD" --out-dir run_01
```

按提示在本地按住空格键。每次执行会复查初态。控制频率 20 Hz，速度参数 15%，夹爪目标力 3 N。每步对照上一步指令，任一关节偏差超过 0.045 rad 或开口偏差超过 9 mm 即中止。代码检查反馈新鲜度、控制模式、驱动错误、相机采集和控制周期。运行中检测到松键、错误或超时会停止后续指令并尝试对两臂分别发送电子急停。**电子急停可能导致抬起的臂缓慢下降**。进程失效、总线故障或设备失联可能使软件急停无效。键盘仅是软件运行条件。按现场应急规程处理，禁止自动续跑。

## 如何看效果

每次试验的目录保存 `trial_result.json`、头部相机 JPEG 序列和执行期间的 `steps.jsonl`。记录内有试验版本、阶段、实测关节与开口、目标、夹爪力和对应照片编号。执行结束时成功字段留空。独立复核落杯、倒米和洒落后，可在同目录放置 `labels.json`，含结果文件中的 `version`、`trace` 和布尔值 `success`。中止不能标成成功。勿将试验数据放入训练集或作为父构建的执行结果。

把试验目录放到 `$DATA_DIR/nero_trials/run_01` 后在操作台「打开已保存结果」重新打开对应试验包。也可运行以下命令。只读该版本的执行记录，检查命令、时间顺序、步数、重复轨迹与判定归属。现场证据由采集端声明，不能证明物理结果。

```bash
python -m tools.sim.nero_review --trial "$ONE" --root "$DATA_DIR/nero_trials"
python -m examples.real2sim.check_nero_trials --bundle "$BUILD" --out admission.json
```

第二条命令使用建模环境，复核冻结测试组的指令覆盖和初态匹配。构建 `c39e1108bc1d` 的 12 条测试中有 9 条能选中同序示教，这 9 条杯位或杯垫均与参考不匹配，另外 3 条无合格同序示教。共放行 0 条。10 条预留记录未用于这项评估。此结果说明目前需要复摆工位。没有实机成功率数据。
