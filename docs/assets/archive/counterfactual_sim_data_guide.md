# 反事实样本示例与缺失物体处理

下文保留设计样例。实际数据格式请对照[造数工具](../../../tools/data/README.md)和[训练手册](../../rl.html#sec-sft)，建模与验收见[接入指南](../../simulation.html#onboarding)。

> **针对问题与参考原型**：面向反事实仿真数据构建方案及初步原型 [`yuhaoyan04/Lerobot` · `episodes/36743`](https://github.com/yuhaoyan04/Lerobot/blob/main/episodes/36743/object_1_sample.md)（含 `object_1_sample.md`、`episode.json`、`examples.json`、`real_start_slow_act.md`、`docs/hierarchical-slow.md`）的完整评估与接入 `wmLLM` 训练主干的标准规范。

---

## 一、一页纸结论：方案可行吗？（直接给结论）

**结论：整体技术路线【完全可行】，而且与 `wmLLM` 快慢思考（System-1 `FAST` + System-2 `SLOW`）训练主干天然互补。**

你在 `ep36743`（抓紫色骰子入绿盒）里已经跑通的三个核心设计**方向非常准，请务必保留**：
1. **五阶段物理锚点切分**（`靠近对准 -> 闭爪抬升 -> 跨桌搬入 -> 盒内释放 -> 撤离回位`）+ **同一初始状态分叉正/误动作对比（`fork_id`）**：这正是打破模仿学习“只见过成功轨迹、不懂动作因果后果”的核心抓手。
2. **从【真实执行失败后的物理末态】出发构造 `RECOVER` 恢复样本**，并继续跑完后续阶段验证恢复确实能把任务救回来（而不是停留在口头文字纠错）。
3. **模拟器未建模/重放失败的交互物体直接回退用真机轨迹监督**：既不为了凑仿真而捏造虚假物理碰撞，也不浪费多物体长任务里的真机示教动作。

但在大规模批量生产并喂给 VLM 训练前，**有 4 个关键点必须调整**（否则会导致跨视觉域学偏、腕部接触盲区、序列超长截断或泄露未来信息）：

![图 1：现有 ep36743 反事实原型诊断 — 哪些设计完全正确 vs 规模化前必须修正的 4 个关键点](../media/counterfactual_review/fig1_ep36743_prototype_diagnosis.png)

> [!IMPORTANT]
> **规模化投产前必改的 4 条铁律（对应上图右侧 B 栏）**
> 1. **严禁单条样本内“真机输入图 + 仿真反事实标签/轨迹”混拼**：如你在 `episode.json` 中记录的 `"frame_alignment": null, "sim_controls": "adapted_trajectory"`，真机与仿真时间轴独立，且标称相机外参有 `1~3 cm` 像素投影偏差、桌面还有台灯等未建模杂物。**单条训练样本内图像域与物理标签域必须严格自洽**：
>    - 仿真构造的正例 / 反事实 / 失败恢复样本 $\rightarrow$ **一律输入仿真器渲染的 4 路图像**（`visual_domain: "sim"`）；
>    - 模拟器缺失物体的回退样本 $\rightarrow$ **一律输入真机实拍的 4 路图像**（`visual_domain: "real"`）；
>    - 两者放进同一个 SFT 数据池混训，靠**完全统一的动作协议 (`ee_delta_mm_deg_v3`) 与双臂基座坐标系**打通真机与仿真！
> 2. **仿真必须渲染齐 FineART 标准 4 路相机（`640×360 × 4`），不能只出单张 `cam_high (320×200)`**：俯视图在 `Grasp`（差 5mm 夹空 vs 双侧夹紧）和 `Release`（贴底释放 vs 高空抛落）时常被机械臂自身遮挡；必须同步输出 `[cam_high, cam_low, cam_left_wrist, cam_right_wrist]` 四张 `640×360` RGB 图。
> 3. **“整个长任务作为一条轨迹”只能作为【存储与防泄漏切分单元】，绝不能塞进【单条巨型训练样本】**：一条多物体任务长达 `15~60 秒`（`462~2000+` 帧）。塞成单条样本会远超 RL/SFT `2048` token 预算，且如果在上下文里放后续帧会向早期阶段泄露未来结果。正确做法是：**按 `episode_id` 统一归档和划分 Train/Val，训练时展开为“单轮当前可见窗口”**。
> 4. **去掉 `.npz` 外部指针与 `1e-15` 内部浮点字段，统一内联为标准 JSONL 并加入空间诱饵防盲猜**：训练器不读取 `"controls_key": "ep36743_..."` 这类外部数组指针；动作统一内联为 `ee_delta_mm_deg_v3` 文本指令，状态坐标统一离散化到 `0.1 cm`（`world_state_v1`），且反事实分支需包含不同目标坐标/抓取部位的扰动（防止模型不看图仅靠固定模板盲猜水高分）。

---

## 二、真机 + 仿真混合构建流水线全景图（怎么把两类数据优雅拼起来）

对于一条包含多个交互物体的真实长任务（例如桌上有 **已建模的紫色/红色骰子** + **模拟器缺失的软质包装袋**），推荐按下图分流构建，再汇入同一份 `sft_chat.jsonl` 训练：

```mermaid
flowchart TD
    A["输入：一条完整真机长任务 Episode<br/>全局任务目标文本 + 30Hz 真机 4 路视频 + 14D 关节角编码器轨迹"] --> B["按接触/夹爪事件切分物体级子任务段<br/>Object-1, Object-2, ..., Object-K"]
    B --> C{"该子任务交互物体<br/>在 MuJoCo 中已建模且重放成功？"}

    C -- "是（如紫色骰子 Object-1）" --> D["仿真精确分支（visual_domain = sim）<br/>渲染标准 4 路相机 640x360"]
    C -- "否（物体标注缺失 / 柔性体 / 重放失败）" --> E["真机回退分支（visual_domain = real）<br/>直接使用真机实拍 4 路相机 640x360"]

    D --> D1["1. 阶段决策与正常动作样本（SLOW / FAST）<br/>五阶段锚点：靠近 -> 抓取 -> 搬入 -> 释放 -> 回位"]
    D --> D2["2. 同起点反事实预测对比组（PREDICT · fork_group_id）<br/>同一初态 4 图 + 1 正例 / 2~3 反事实动作 -> 物理结果码 & 末态坐标"]
    D --> D3["3. 真实失败末态恢复样本（SLOW RECOVER）<br/>输入失败执行后的 4 图 I_fail + STATE_fail -> 诊断失败原因 + 纠错动作块"]

    E --> E1["真机事件窗口动作监督样本（仅产 FAST，不造假反事实）<br/>全局目标 + 当前阶段进度 + 真机当前 4 图 + 真机双臂 FK 状态 -> 1~4 步真机 ee_delta"]

    D1 --> F["统一训练池 sft_chat.jsonl + world_state_records.jsonl<br/>共享同一坐标系、同一 ee_delta 协议、按 episode_id 整集划分 Train/Val"]
    D2 --> F
    D3 --> F
    E1 --> F
```

**一句话理解为什么这样拼不会乱**：
- 每条训练样本在 `user` 输入里都带着 **`TASK`（整个长任务的全局目标）**，模型在输出 JSON 的 `"progress"` 字段里预测当前执行到哪个子目标（与你在 [`docs/hierarchical-slow.md`](https://github.com/yuhaoyan04/Lerobot/blob/main/docs/hierarchical-slow.md) 里构思的 `episode_goal + progress` 完全一致！）。
- 因此**不需要把整集 2000 帧拼在一条超长对话里**，模型依然能在每个单轮窗口里学会“看着全局目标、结合当前画面判断自己处于哪一步、缺了什么、该发什么动作或怎么从失败现场恢复”。

---

## 三、核心疑问解答：一步一步全取 vs 每 5 帧采样 vs 推荐方案？

> **你的问题**：“我们是把一步一步的轨迹全都作为样本，还是拿到的轨迹序列按照规则采样（比如 5 帧采样一次）之类的？”

**明确回答：既不要逐帧全取（每 1 帧），也不要按固定步长（如每 5 帧）均匀硬切！**
最有效、且已在 `wmLLM` 验证跑通的做法是 **【底层：运动学/夹爪事件节点压缩 (`Event Knots`)】 + 【上层：快慢双模非对称采样】**（你在 [`real_start_slow_act.md`](https://github.com/yuhaoyan04/Lerobot/blob/main/episodes/36743/real_start_slow_act.md) 里把 `462` 帧压成 `138` 个事件节点、`35` 个最多 4 步的窗口，路径误差仅 `2.0 mm`，底层压缩已经完全做对了！）：

![图 2：采样粒度解答 — 逐帧全取 vs 固定 5 帧采样 vs 推荐「事件节点压缩 + 快慢分层采样」](../media/counterfactual_review/fig2_sampling_strategy_comparison.png)

### 三种采样策略直观对比表（以 `ep36743` 单个物体 `462 帧 = 15.4 秒` 为例）

| 采样方案 | 单物体样本数 | 核心缺陷 / 优势 | 是否推荐 |
| :--- | :---: | :--- | :---: |
| **方案 A：逐帧全取（30Hz 每 1 帧）** | ~462 条 | **严重冗余且学出抖动**：`95%` 相邻帧末端位移 `< 1.5 mm`、视觉画面几乎零变化；训练数据膨胀 15 倍，还会诱导模型输出 `0.1 mm` 级传感器微抖动噪声。 | **不推荐** |
| **方案 B：固定步长（如每 5 帧 = 167ms）** | ~92 条 | **旱的旱死、涝的涝死**：`80%` 算力浪费在毫无悬念的空中匀速巡航段；而最致命的**闭爪接触瞬间、松爪贴底瞬间**反而经常恰好落在两个采样帧中间被切丢！ | **不推荐** |
| **方案 C：事件节点压缩 + 快慢分层采样** | **`FAST` ~18 条**<br/>**`SLOW` ~11 条**<br/>**`PREDICT` ~20 条** | **高信噪比、刀刃用力**：<br/>1) **动作块内部 (`steps`)** 按事件节点压缩（1~4 步即覆盖 `0.5~0.8s` 有意义动作，零丢失夹爪跳变）；<br/>2) **`FAST` 样本**按非重叠事件窗口覆盖全轨迹（含真机缺失物体段）；<br/>3) **`SLOW` / `PREDICT` / `RECOVER` 样本**只锚定在 **5 个物理接触分叉入口** 和 **真实失败末态**！ | **强烈推荐（当前标准）** |

### 具体落地的两条采样规则（直接照此写代码即可）

1. **底层动作块切分规则（把 30Hz 连续轨迹压成 `steps[1..4]`）**：
   遇到以下任一物理事件即打一个节点（Knot）：
   - **夹爪状态跳变起止点**：单侧滑块变化 $|\Delta \text{carriage}| \ge 1.5\text{ mm}$；
   - **运动折返或拐弯点**：两端点间用线性 `SE(3)` 插值的最大中间偏差 $> 2.0\text{ mm}$ 或旋转偏差 $> 1.5^\circ$；
   - **子阶段物理接触边界**：靠近到位、抓取闭合完成、抬升脱离、入盒到位、释放张开完成。
2. **上层训练样本锚点选取规则（决定哪些时刻截图生成样本）**：
   - **`FAST` 快思考动作样本（适用：真机缺失物体回退段 + 仿真正常连续执行段）**：
     - 沿正常轨迹每隔 `1` 个事件窗口（约 `15~25` 原始帧 $\approx 0.5\sim 0.8\text{ s}$）取窗口起点作为一条样本，输出接下来 `1~4` 个事件节点 `steps`；
     - 可额外随机抽取 `15%` 的窗口中点作为抖动增强起点，提升真机闭环抗微小相位偏移的能力。
   - **`SLOW` 慢思考与反事实样本（仅在仿真已建模交互物体上生成，绝不在匀速巡航中途每 5 帧乱采！）**：
     - **阶段入口规划 (`slow_start_plan`)**：在物体交互起点（或关键接触阶段入口）采 `1~5` 条，`<think>` 内推演为何拒绝高风险动作、确认当前阶段动作块；
     - **同起点因果预测对比组 (`counterfactual_predict`)**：在 `5` 个阶段入口，每个入口共享同一组 4 路起始图与 `fork_group_id`，生成 **`1` 条正例 + `2~3` 条反事实**（如未闭爪抬升 `MISSED_GRASP`、偏移碰盒壁 `COLLISION`、半空提前松爪 `PREMATURE_RELEASE`）；
     - **失败现场恢复 (`slow_perturbation_replan` / `RECOVER`)**：把上述反事实动作在模拟器里**真实执行完、物体落稳后**，截取失败现场 4 路图像 `I_fail` 与双臂状态 `STATE_fail` 作为输入，监督模型在 `<think>` 中指出视觉失败证据并输出恢复 `ee_delta` 动作块！

---

## 四、参考设计好的标准数据格式（直接基于你的 `ep36743` 实例改写）

在 `wmLLM` 中，数据分两层存放，职责非常清晰：
1. **归档与审计层 (`world_state_records.jsonl` + `frames/`)**：保存每个分支执行前后的完整结构化物理状态、因果结果码和图像路径（供评测器 `wm-eval` 和物理重放门禁使用）；
2. **模型训练层 (`sft_chat.jsonl`)**：纯多模态对话格式（`messages: [system, user, assistant]` + `images: [4 路相机路径]`），可直接喂给 `ms-swift` / `Megatron` / `FSDP2` SFT 及 GRPO RLVR。

> [!NOTE]
> **关于位移单位 `mm` 与 `cm` 的兼容说明**：
> - `ee_delta_mm_deg_v3` 协议原生支持两种量纲配置（通过 `FineARTEeDeltaProtocol(position_unit=...)` 一键切换，无损互转）：
>   - **真机纯 `FAST` 模仿学习默认配置 (`position_unit="mm"`)**：`move` 用 `mm`（步进 `0.1 mm`，1 位小数），`STATE` 用 `position_mm`；
>   - **世界模型快慢思考 & RLVR 统一配置 (`position_unit="cm"`)**：`move` 用 `cm`（步进 `0.01 cm` = `0.1 mm`，2 位小数，物理精度完全等价），目的是与 `<think>` / `world_state_v1` 中的物体三维坐标 `pos_cm` 保持**同一量纲**，避免模型在思考时用 `cm`、输出动作时心算乘 `10` 出错。
> - 下面模板统一展示**真机纯 `FAST` 原生 `mm` 版（模板 1）**与**世界模型快慢混训统一 `cm` 版（模板 2~4）**；如果在同一份 SFT 混合池中混训真机回退段与仿真慢思考段，**务必在导出脚本中统一为同一种 `position_unit`（推荐统一用 `"cm"` 或统一用 `"mm"`，不要在同一份 `jsonl` 里一半行写 `mm` 一半行写 `cm`）**。

---

### 模板 1：真机缺失物体回退样本 / 常规巡航样本（`FAST` 模式，无 `<think>`）

当某个交互物体在模拟器中缺失标注或重放失败时，**直接取真机 4 路实拍图 + 真机 14D 关节角正运动学（FK）算出的双臂末端位姿**，输出未来 `1~4` 个事件节点的 `ee_delta` JSON，不造假 `<think>` 反事实：

```json
{
  "sample_id": "ep36743_obj3_real_fallback_w04",
  "scene_id": "ep36743",
  "split_group": "ep36743",
  "visual_domain": "real",
  "cot_style": "fast",
  "sample_type": "fast_real_fallback",
  "messages": [
    {
      "role": "system",
      "content": "Protocol: ee_delta_mm_deg_v3\nRobot profile: fineart_trossen_v1\n...(标准 system_prompt.txt 全文，声明坐标系 right=[0,0,0], left=[0,915,0] 与 move/rotate/grip 量化规则)..."
    },
    {
      "role": "user",
      "content": "<image>\n<image>\n<image>\n<image>\n\nTASK\nPlace the scattered dice and items on the table into the green bin.\n\nCURRENT STATE\nLeft end-effector position [264.12, 512.40, 148.35] mm, quaternion (x, y, z, w) [0.701124, 0.043118, 0.039812, 0.710615], gripper carriage 38.20 mm.\nRight end-effector position [118.50, 195.20, 242.10] mm, quaternion (x, y, z, w) [-0.012400, 0.706810, 0.008910, 0.707238], gripper carriage 12.00 mm.\n\nCAMERA ORDER\nhigh camera, low camera, left wrist camera, right wrist camera\n\nReturn one JSON object with the current progress and the next action steps."
    },
    {
      "role": "assistant",
      "content": "{\"progress\":\"descend and close left gripper on unmodeled pouch\",\"steps\":[{\"left\":[\"rotate pitch +1.8\",\"move x +24.5\",\"move y -18.0\",\"move z -42.0\"],\"right\":[\"wait\"]},{\"left\":[\"move z -21.5\",\"grip -24.50\"],\"right\":[\"wait\"]},{\"left\":[\"move z +68.0\"],\"right\":[\"wait\"]}]}"
    }
  ],
  "images": [
    "frames/ep36743_real/f000812_cam_high.jpg",
    "frames/ep36743_real/f000812_cam_low.jpg",
    "frames/ep36743_real/f000812_cam_left_wrist.jpg",
    "frames/ep36743_real/f000812_cam_right_wrist.jpg"
  ]
}
```

---

### 模板 2：仿真已建模物体的阶段因果规划样本（`SLOW` 模式，`slow_start_plan`）

对应 `ep36743` 第一枚紫色骰子进入 `Stage 2: Grasp & Lift` 入口时刻。输入**仿真渲染的 4 路图像**，模型在 `<think>` 中锚定当前位姿、推演并排除“不闭爪直接抬升会夹空 (`MISSED_GRASP`)”的反事实分支，随后输出经过物理重放验证的 `ee_delta` 动作块（支持自然语言因果 `<think>` 或带 `<sim>{...}</sim>` 结构化探针两种配对格式）：

```json
{
  "sample_id": "ep36743_obj1_stage2_grasp_slow_free",
  "scene_id": "ep36743_obj1",
  "split_group": "ep36743",
  "visual_domain": "sim",
  "cot_style": "free",
  "sample_type": "slow_start_plan",
  "messages": [
    {
      "role": "system",
      "content": "...(标准 Mode SLOW system prompt，统一声明 position_unit = cm)..."
    },
    {
      "role": "user",
      "content": "<image>\n<image>\n<image>\n<image>\n\nTASK\nPick up the purple die from the table and place it into the green bin.\n\nTURN 2\n\nCURRENT STATE\nLeft end-effector position [30.180, 56.510, 8.420] cm, quaternion (x, y, z, w) [0.704120, 0.018420, 0.015110, 0.709688], gripper carriage 36.00 mm.\nRight end-effector position [9.520, 18.200, 26.400] cm, quaternion (x, y, z, w) [-0.010200, 0.707010, 0.009800, 0.707060], gripper carriage 12.00 mm.\n\nCAMERA ORDER\nhigh camera, low camera, left wrist camera, right wrist camera\n\nReturn one JSON object with the current progress and the next action steps."
    },
    {
      "role": "assistant",
      "content": "<think>\nPast -> Now: Left gripper finished approaching above purple_die_1. Current state: Left EE [30.2, 56.5, 8.4] cm (carriage 36.0 mm open); objects: purple_die_1(center@[30.2, 56.5, 2.5]), green_bin(top_center@[19.0, 45.8, 3.6]).\nWhat-if check: lifting directly without closing left gripper carriage (`grip 0.00`) or closing 3.5 cm off-center at `[33.7, 56.5, 2.5]` will fail with MISSED_GRASP (purple_die_1 remains on table at z=2.5 cm) -> reject.\nValidated forward rollout:\n1) descend to z=2.5 cm, close left gripper (`grip -22.00` mm) to clamp purple_die_1, then lift +13.1 cm -> outcome=progressed [purple_die_1(in_air@[30.3, 56.4, 15.6], held=left)].\nExecution horizon: Emit the 3-step grasp-and-lift batch and re-observe wrist cameras after lift to confirm secure grasp before transport.\n</think>\n{\"progress\":\"grasp and lift purple_die_1\",\"steps\":[{\"left\":[\"move z -5.90\"],\"right\":[\"wait\"]},{\"left\":[\"grip -22.00\"],\"right\":[\"wait\"]},{\"left\":[\"move z +13.10\"],\"right\":[\"wait\"]}]}"
    }
  ],
  "images": [
    "frames/ep36743_sim/t1_grasp_start_cam_high.jpg",
    "frames/ep36743_sim/t1_grasp_start_cam_low.jpg",
    "frames/ep36743_sim/t1_grasp_start_cam_left_wrist.jpg",
    "frames/ep36743_sim/t1_grasp_start_cam_right_wrist.jpg"
  ]
}
```

---

### 模板 3：从真实失败末态出发的纠错重规划样本（`SLOW RECOVER` · `slow_perturbation_replan`）

这是你原型里最有价值的部分！注意输入图像必须是**错误动作在模拟器中执行完毕后的失败现场 4 路图 `t1_grasp_no_close_wrong_cam_*.jpg`**（例如左臂已经空手抬高到 `z=15.6 cm`，腕部相机清楚看到紫色骰子还留在桌面上），监督模型看图识别失败并输出重新下探闭爪动作：

```json
{
  "sample_id": "ep36743_obj1_stage2_recover_from_no_close",
  "scene_id": "ep36743_obj1",
  "split_group": "ep36743",
  "visual_domain": "sim",
  "cot_style": "free",
  "sample_type": "slow_perturbation_replan",
  "messages": [
    {
      "role": "system",
      "content": "...(与模板 2 完全一致的 Mode SLOW system prompt)..."
    },
    {
      "role": "user",
      "content": "<image>\n<image>\n<image>\n<image>\n\nTASK\nPick up the purple die from the table and place it into the green bin.\n\nTURN 3\n\nPREVIOUS TURN FEEDBACK\n[EXECUTION_CHECK_REQUIRED] Verify whether purple_die_1 was lifted with the gripper and replan if needed.\n\nCURRENT STATE\nLeft end-effector position [30.210, 56.480, 15.620] cm, quaternion (x, y, z, w) [0.704100, 0.018400, 0.015100, 0.709708], gripper carriage 36.00 mm.\nRight end-effector position [9.520, 18.200, 26.400] cm, quaternion (x, y, z, w) [-0.010200, 0.707010, 0.009800, 0.707060], gripper carriage 12.00 mm.\n\nCAMERA ORDER\nhigh camera, low camera, left wrist camera, right wrist camera\n\nReturn one JSON object with the current progress and the next action steps."
    },
    {
      "role": "assistant",
      "content": "<think>\nPast -> Now: Previous lift finished with left EE at [30.2, 56.5, 15.6] cm, but left wrist camera shows empty jaws (carriage still 36.0 mm) and purple_die_1 still resting on the table at [30.2, 56.5, 2.5] cm -> MISSED_GRASP.\nRecovery rollout:\n1) re-descend left EE -13.1 cm back onto purple_die_1 at [30.2, 56.5, 2.5] cm, close gripper (`grip -22.00` mm), and lift +13.1 cm -> outcome=progressed [purple_die_1(in_air@[30.2, 56.5, 15.6], held=left)].\nExecution horizon: Emit 3-step re-grasp recovery batch before proceeding to bin transport.\n</think>\n{\"progress\":\"recover missed grasp on purple_die_1\",\"steps\":[{\"left\":[\"move z -13.12\"],\"right\":[\"wait\"]},{\"left\":[\"grip -22.00\"],\"right\":[\"wait\"]},{\"left\":[\"move z +13.10\"],\"right\":[\"wait\"]}]}"
    }
  ],
  "images": [
    "frames/ep36743_sim/t1_grasp_no_close_wrong_cam_high.jpg",
    "frames/ep36743_sim/t1_grasp_no_close_wrong_cam_low.jpg",
    "frames/ep36743_sim/t1_grasp_no_close_wrong_cam_left_wrist.jpg",
    "frames/ep36743_sim/t1_grasp_no_close_wrong_cam_right_wrist.jpg"
  ]
}
```

---

### 模板 4：同初态因果结果预测对比组（`world_state_v1` · `counterfactual_predict`）

把你 `examples.json` 里的 `PREDICT` 样本升级为 `wmLLM` 标准对比组（同一个 `fork_group_id` 下含 `1` 条 `nominal` + `2~3` 条 `counterfactual`，**共享完全相同的 4 张 `images_before` 起始图**，仅改变内联候选动作/技能参数，强制模型学会“看图 + 读动作 $\rightarrow$ 预测物理后果”）：

```json
{
  "sample_id": "ep36743_obj1_fork2_predict_cf_xy_offset",
  "scene_id": "ep36743_obj1",
  "split_group": "ep36743",
  "fork_group_id": "ep36743_obj1_stage2_grasp_fork",
  "branch_type": "counterfactual",
  "sample_type": "counterfactual_predict",
  "messages": [
    {
      "role": "system",
      "content": "Protocol: world_state_v1 (Action-Conditioned Causal Outcome Prediction)\nRobot profile: fineart_trossen_v1 (right base [0, 0, 0] cm, left base [0, 91.5, 0] cm, gripper [0, 44] mm).\nGiven the current 4-camera observation, proprioceptive arm state, and one candidate bimanual action/skill sequence, predict the resulting physical outcome JSON: {\"outcome_category\": ..., \"failure_code\": ..., \"after_state\": ...} without observing future frames."
    },
    {
      "role": "user",
      "content": "<image>\n<image>\n<image>\n<image>\n\n{\"task\": \"Pick up the purple die from the table and place it into the green bin.\", \"arms_cm\": {\"left\": {\"position_cm\": [30.18, 56.51, 8.42], \"quaternion_xyzw\": [0.70412, 0.01842, 0.01511, 0.709688], \"carriage_mm\": 36.0}, \"right\": {\"position_cm\": [9.52, 18.2, 26.4], \"quaternion_xyzw\": [-0.0102, 0.70701, 0.0098, 0.70706], \"carriage_mm\": 12.0}}, \"candidate_skills\": [{\"kind\": \"grasp\", \"arm\": \"left\", \"target\": \"purple_die_1\", \"pos_cm\": [33.8, 59.6, 2.5], \"part\": \"center\", \"axis\": \"z\"}]}"
    },
    {
      "role": "assistant",
      "content": "{\"outcome_category\":\"missed_grasp\",\"failure_code\":\"MISSED_GRASP\",\"after_state\":{\"subtask\":null,\"held_by\":{\"left\":null,\"right\":null},\"relations\":[],\"predicted_outcome\":\"missed_grasp\",\"failure_reason\":\"MISSED_GRASP: left_arm closed at [33.8, 59.6, 2.5] cm, missing purple_die_1 at [30.2, 56.5, 2.5] cm by 4.8 cm.\",\"confidence\":null,\"objects\":[{\"name\":\"purple_die_1\",\"zone\":\"center\",\"pos_cm\":[30.2,56.5,2.5],\"major_axis\":\"upright\",\"held_by\":\"none\",\"grasp_part\":null,\"stabilized_by\":\"none\"},{\"name\":\"green_bin\",\"zone\":\"top_center\",\"pos_cm\":[19.0,45.8,3.6],\"major_axis\":\"upright\",\"held_by\":\"none\",\"grasp_part\":null,\"stabilized_by\":\"none\"}]}}"
    }
  ],
  "images": [
    "frames/ep36743_sim/t1_grasp_start_cam_high.jpg",
    "frames/ep36743_sim/t1_grasp_start_cam_low.jpg",
    "frames/ep36743_sim/t1_grasp_start_cam_left_wrist.jpg",
    "frames/ep36743_sim/t1_grasp_start_cam_right_wrist.jpg"
  ]
}
```

#### 标准 `outcome_category` 枚举（请统一映射到这 9 类，直接兼容 `wmLLM` 评测标尺 2）
- 正向推进：`progressed`、`completed`
- 负向失败：`missed_grasp`、`slipped_or_dropped`、`collision_or_knocked`、`misaligned`、`out_of_bounds`、`stalled_or_noop`、`timeout`

---

## 五、批量生成后的 5 条自检硬门禁（入库前跑一遍脚本）

1. **按 `split_group`（源真机 `episode_id`）整集切分 Train / Val**：同一个 `ep36743` 衍生出的所有仿真正例、反事实、`RECOVER` 与真机回退窗口必须 100% 落在同一侧，严禁跨 Train/Val 泄漏同一局背景或初始位姿。
2. **视觉域与标签域 100% 一致**：检查所有 `visual_domain == "sim"` 样本引用的 4 张图均为仿真渲染 `640×360`；所有 `visual_domain == "real"` 样本均为真机实拍 `640×360` 且不含未验证的假想反事实标签。
3. **100% 物理重放门禁**：每条 `slow_start_plan` 与 `RECOVER` 的 `assistant` 输出 JSON 解码后，在无头 MuJoCo (`HeadlessTrossenEngine`) 中从该样本起点快照实际重放，必须真实达成预期阶段目标（杜绝开环插值漂移导致文字说成功、实际没抓上）。
4. **反事实防盲猜校验（极易踩坑！）**：同一 `fork_group_id` 下不能只靠“动作格式明显不同”来区分正负例——必须包含**格式完全合法但空间坐标偏移了 `3~5 cm`（对着空气抓/放偏碰壁）**的视觉接地反事实，使不看图像仅读文本的盲猜基线在 `Pairwise Fork Contrastive Accuracy` 上趋近 `0%`。
5. **单条 Completion Token `< 2048`**：用 Qwen3.5 tokenizer 统计 `assistant` 输出长度，确保 `100%` 样本 `< 2048` tokens（一般 `1~4` 步 `FAST` 约 `80~150` tokens，带 `<think>` 的 `SLOW` 约 `450~1300` tokens），保证 SFT 与后续 GRPO RLVR 零截断。

---

## 六、相关实现

- [动作解析与坐标转换](../../../wmllm/api/protocol.py) · [Trossen 动作协议](../../../configs/protocols/action/ee_delta_mm_deg_v3/fineart_trossen/system_prompt.txt)
- [仿真引擎](../../../wmllm/env/bimanual_code/engine.py)提供 `snapshot()`、`restore()`、`execute_ee_delta_batch()` 和 `render_cameras()`。
- [生成配对轨迹](../../../tools/data/synthesize_bimanual_causal_traces.py) · [评测分支对比准确率](../../../wmllm/eval/state_predict.py)
