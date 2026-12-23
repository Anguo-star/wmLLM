# wmLLM 无头仿真、CoT 与机器人智能体设计复核

2026-12-14 · 仓库 `f639afa` · 本次只用 CPU 回放、计分和运行测试，没有训练新权重或控制真机。下文保留当时的反例与命令。配置校验和选帧逻辑已有更新，当前结果见[手册的复核表](../../simulation.html#counterexamples)。

**结论**　现有环境能支持固定 Trossen 双臂任务的配对造数和单轮 RL 实验。新场景需要工程适配，真机示例需要人工配置。把五项检查的通过率当成任意真机数据的建模准确率，或据此承诺训练后的真机成功率，都超出了证据范围。建议保留单模型基线，增加一条能观察、试算、执行短动作和纠错的 RUA 实验线。

## 1. 两种 CoT 从哪来，怎么进入 RL

[合成器](../../../tools/data/synthesize_bimanual_causal_traces.py#L171)从同一次仿真记录中读取初态、失败分支和成功步骤，用模板同时生成两种答案。Free-CoT 也写入了物体坐标、失败码和预期结果。Sim-CoT 另外写入可解析的 `<sim>` 预测，标出候选技能、预期结果、分支起点和接受或拒绝。**两者共享教师轨迹，一次合成即可，不需要先训 Free 才能生成 Sim。**

| 实测项目 | 训练集 | 验证集 |
|---|---:|---:|
| RL 初始场景清单 | 800 | 200 |
| 每版动作 SFT 行数 | 2,000 | 500 |
| 初始规划 / 扰动后重规划 / FAST 续接 | 800 / 800 / 400 | 200 / 200 / 100 |
| 每版带 `<think>` 的行数 | 1,600 | 400 |
| 两版图像路径、用户消息、最终动作文本分别一致的对数 | 2,000 | 500 |
| 两版完整消息完全相同的对数 | 400 | 100 |
| Free / Sim 教师回答最大 token 数 | 1,307 / 1,979 | 1,307 / 1,964 |

本地 Qwen3.5-9B 分词器仅编码原始回答，未加模板和特殊 token。两版均未超出现有 1,536 / 2,048 的生成预算。模型采样仍有截断风险。慢思考的 [system 指令](../../../wmllm/api/protocol.py#L28)随模式变化。FAST 续接行完全共用。手册的 5,000 行对应 2,500 对记录，不能当成 5,000 个独立场景。

- **SFT 路线**　分别用 [Free](../../../configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_free_cot.yaml) 和 [Sim](../../../configs/training/sft/qwen3_5_9b_fsdp2_bf16_bimanual_sim_cot.yaml) 的 `sft_action_*.jsonl` 学习格式与动作。两份配方都将 `num_loss` 留在注释中。独立的 `sft_predict.jsonl` 已生成，默认两份配方均未读入这批预测问答。
- **RL 路线**　四份双臂 RL 配方均从任务清单读取初态，由当前策略采样，无需给每个 RL 样本附上标准 CoT。Direct 按动作执行结果、进度和接近程度等打分。Causal 增加过程预测与执行一致性评分。两者默认都从原始 Qwen3.5-9B 启动，接续 SFT 需在 [RL 入口](../../../wmllm/trainer/rl.py#L184)显式传入 `--MODEL_DIR=实际导出的HF权重目录` 并核对运行记录。
- **单轮与交互**　这四份配方均为 `max_turns: 1`。模型一次输出预测和整段动作，[worker](../../../wmllm/env/bimanual_code/worker.py#L434)再分别执行动作、从快照检验探针。生成时看不到试算结果。扰动后重规划是另取一张观测构造的监督样本，还利用了[合成器给出的漂移提示](../../../tools/data/synthesize_bimanual_causal_traces.py#L595)。部署时需验证谁能发现漂移、何时停止动作和触发重规划。

## 2. 最需要先解决的复现问题

### 仿真模型与验收对象可以脱节

| 对照 | 实测结果 | 对方案的影响 |
|---|---|---|
| 三个原始 YAML | 15/15 通过，含 6 份配置 dry-run | 可保留为已知配置的回归基线 |
| 在真机 YAML 副本里声明不存在的机器人、相机、控制器、物理配置和目标类型，改为 7 自由度，指令要求黄块留在桌上，输出指向未构建目录 | **5/5 仍通过** | 声明字段、实际启动的引擎、回放目标和产物需要逐项核对 |
| 分拣任务副本只保留文件名，4 种 SFT / 状态文件均为空，训练验证清单各 1 行，ID 不同但种子同为 5 | **第 1 项仍通过** | 文件存在和 ID 不重叠不能保证样本有效或种子隔离 |
| 原版 ep08691 手工 20 帧 | 19 步执行完毕，末端位置误差 p95 为 0.3713 mm，判定入箱 | 一段选定轨迹成功 |
| 同段删除 `frame_indices`，保留自动采样 20 帧 | 19 步无执行错误，位置 p95 为 0.4883 mm，第 2 项通过，第 4 项失败 | 跟踪准、落在箱底、按要求释放是三种不同的判定 |
| 手工帧不变，只平移黄块初始 X 坐标 | +10 mm 通过，+30 mm 未通过第 4 项 | 单侧两点敏感性测试，无法推出普遍容差 |

自动采样和手工采样的末帧，MuJoCo 中黄块与右箱底均有 4 个接触点，接触距离约 −0.034 mm。自动采样触发了 `_invalid_socket_releases`，导致[接触查询](../../../wmllm/env/bimanual_code/engine.py#L1300)返回假。仅把自动帧 518、581 换回 517、585，仍未判成功。[释放规则](../../../wmllm/env/bimanual_code/engine.py#L3139)有合理的任务用途，但建议分别记录几何包含、物理接触、释放高度和任务合规，避免把违规释放标成“没有触底”。

四段 YAML 和 CLI 确实支持复用，范围有以下限制。

1. [第 1 项](../../../wmllm/env/bimanual_code/onboarding.py#L356)读取声明资产哈希，但[构建路径](../../../wmllm/env/bimanual_code/onboarding.py#L297)仍实例化固定 Trossen 引擎，实际 URDF 由[默认发现逻辑](../../../wmllm/env/bimanual_code/engine.py#L132)决定。程序化数据只用任务 ID 做交集，每个相关文件只抽前 40 行查图。建议拒绝未实现的字段值，记录运行时资产哈希、种子、文件行数与内容指纹。
2. [第 2 项](../../../wmllm/env/bimanual_code/onboarding.py#L500)将关节记录经同一引擎的正运动学转成目标，再检验回放偏差。实录 6.033 秒，运动学回放 5.32 秒。[第 3 项](../../../wmllm/env/bimanual_code/onboarding.py#L639)对比仿真投影与仿真分割质心。ep08691 的俯视和右腕误差分别为 0.46、5.35 px，低位和左腕为 null。尚需用未参与标定的真机图像标记点、物体轨迹和抓放时刻做独立检验。
3. [第 4 项](../../../wmllm/env/bimanual_code/onboarding.py#L736)直接判断入箱，负例使用固定前 10 步、前 12 步和右爪操作。更换左右手、目标谓词、轨迹长度都需要重做对照。新任务 [dual_bin_sort](../../../wmllm/env/bimanual_code/scenarios.py#L753)另写了建场、判分、恢复逻辑，证明可以扩展同构任务。
4. 真机 [build](../../../wmllm/env/bimanual_code/onboarding.py#L339)只导出 `replay_twin_episode.json`。[第 5 项](../../../wmllm/env/bimanual_code/onboarding.py#L899)对真实回放改用 `handover_reorient`、种子 101，训练配置检查表为空。原版四任务套件有 6 个启动预检。没有证据证明新真机片段已端到端变成配对 CoT 和可训练的 RL 初态。

### 奖励可以验证部分预测，但高分不保证预测正确

用验证集每种任务开头 8 条 `slow_start_plan` 教师答案，共 32 条。固定动作和任务清单，调用 [score_causal_trace](../../../wmllm/reward/causal_trace.py#L952)。下表是教师回放，不能用来估计模型成功率。

| 改动 | 结果 |
|---|---|
| 原版 Sim-CoT → 仅删除第一条 reject 探针，保留自然语言 | 32/32 均从 1.000 到 1.000 |
| 删除全部探针，保留自然语言和动作，仍按 Causal 评分 | 32/32 均为 0.600 |
| 使用简短占位文本，按 Direct 给相同动作评分 | 32/32 均为 1.000 |
| 每任务首例，保留正确动作和技能，只把所有 `pred.obj.*.pos_cm[0]` 加 30 cm | 换手 0.97501、拉抽屉 0.98749、清障 0.96787、双臂抬升 0.99001 |

[目标字段检查](../../../wmllm/reward/causal_trace.py#L683)要求存在有限坐标和状态，[过程评分](../../../wmllm/reward/causal_trace.py#L706)把位置与其他字段分层平均，严重位置错误只扣少量分。建议将目标物位置、持有关系、事件先后顺序单独记分，预测明显矛盾时取消相应过程奖励，保留任务成功分。抽样分叉由评测方指定候选，要求有相同技能在不同状态下可行与不可行的对照，避免单纯奖励多写 reject。

验证集 200 条初始规划中，每种任务 50 条的首个拒绝原因均固定。只凭任务名就能在这批样本上猜中首个拒绝码。这只描述 [step0_cf 选择](../../../tools/data/synthesize_bimanual_causal_traces.py#L434)后的 SFT 初始规划，不能推广到全量分叉库。建议加入换物体位置、换目标、遮挡图像、打乱指令的对照，按未见布局和任务组合划分测试集。

**测试与时延**　按手册四个文件分两批跑得到 21 通过、1 失败。单独重跑 [test_headless_fineart_alignment.py 第 893 行](../../../tests/test_headless_fineart_alignment.py#L893)仍失败。三阶段动作全成功，单条不含物体预测的 commit 得 0.60，断言要求 ≤0.52。应先确定空预测按无探针处理，还是按不完整计划处理，再统一规则与断言。本机串行计时含解析、RPC 和评分，四种场景各 8 条，按各组排序第 5 个观测计，完整 Causal 约 259–829 ms，Direct 约 76–360 ms。与纯物理内核或并发吞吐口径不同，手册的 12 ms 不宜用于估算端到端延迟。

## 3. 要不要加 RUA

**建议加，先接建模、教师数据和纠错评测，再决定部署是否保留。** 三个概念可以同时成立。

| 工作 | 合适的术语 | 在本项目中的作用 |
|---|---|---|
| 模型写能调用感知、运动函数的可执行策略程序 | [Code as Policies](https://arxiv.org/abs/2209.07753) | 让策略有条件分支、重试和停止机制 |
| 模型看图、调用操作工具、读回结果再决策 | [Robot-Use Agent，RUA](https://github.com/Hebbian-Robotics/rua) | 实现在线观察和动作反馈，支持类型化接口，无需开放任意代码执行 |
| 用视频、任务和已知本体建仿真，靠实际观测反复修正 | [Agentic Real-to-Sim-to-Real](https://arxiv.org/abs/2610.10479) 与 [SimEX](https://arxiv.org/abs/2609.38982) | 估计场景状态、相机外参、桌高；有独立观测充分约束时再辨识时延、摩擦等动力学参数 |

**近期证据与限制**

- [OpenAI 的 GPT-6.3 Astra 发布说明](https://openai.com/index/introducing-gpt-6-3-astra/)强调运行仿真后迭代设计的工程能力。12 月 12 日 [HandsOn 公布](https://github.com/TsinghuaC3I/HandsOn)的[协议和结果](https://github.com/TsinghuaC3I/HandsOn/blob/main/docs/gpt63-astra-results.md)给了更具体的参照。提供三视角、实测状态和反馈，每局最多 100 次调用，等待模型时仿真暂停。6.3 Astra 零样本为 110/660，迁移子集 16/160。任务和硬件不同，不能据此推断 wmLLM 的表现。
- [Anthropic Fable 5.2](https://www.anthropic.com/claude-fable-and-mythos-5-2)在同一工具接口下对比双臂操作。[Google Gemini Robotics ER 2](https://deepmind.google/models/gemini-robotics/embodied-reasoning/)把高层推理和低层执行分开。对我们最有用的是统一观测权限、控制接口和时延预算。
- [PEAR](https://arxiv.org/html/2611.18562v1)以 27B 模型直接做仿真 RL，先训能产生成功样本的任务。[CaPtain](https://arxiv.org/abs/2610.40799)与 [Fast-RUA](https://arxiv.org/abs/2612.06021)先用监督数据教会接口和简短决策，再做多轮 RL。它们是不同前提下的路线，均早于本次 Astra 发布。对 9B 双臂长动作链，优先小规模热启动，另留直接 RL 对照。

## 4. 下一轮如何作出决定

1. **先校准评测。** 选一组新的 FineART 片段，分开标定集和留出集。只用当前及过去观测估计对象、相机和桌高。未来帧仅供教师打标签和离线验收。记录未建模、遮挡和不可辨识的比例。先打通 [FineART Semantic](../../../tools/data/fineart_semantic.py#L115) 的绝对开度 `gripper` 和仿真协议的增量 `grip`，做往返测试。[另一条 Semantic 线](../experiments/fast_action.md)有过 450/450 轮动作有效、放杯子 0/10 成功的记录，不能归为本手册的训练结果。
2. **分离监督和奖励的增益。** 同一 9B 起点、训练任务、后端与预算。比较原始模型直接 RL、Free-SFT 加 Direct、Sim-SFT 加结果奖励、Sim-SFT 加 Causal。后两组固定同一个 Sim 检查点、同一 `slow` 提示与生成上限，仅切换评分。分别保留 SFT 后、RL 前结果。冷启动先统计有效动作率、组内奖励方差和非零成功组占比。
3. **另测现场交互。** 在同一批未见初态上比较单次规划、短段执行后看新图、再加候选仿真试算。用一次偏移抓取为例，先根据当前画面估计黄块位姿和不确定度，在副本试算两个抓取点，只执行到夹爪闭合，读取新画面与开度，再决定抬升或重新定位。教师记录观测、工具请求、工具返回、实际执行结果与修正动作。学生只使用部署可得的信息。真实物体位姿、模拟器内部状态和未来帧只留给独立裁判。
4. **以闭环表现选型。** 同时报告任务成功率、扰动恢复率、错误预测获高分比例、每次成功所需调用数、端到端 P50/P95 时延和成本。分别报告仿真暂停与实时执行。若工具只提高教师质量，就蒸馏后移除。若在相同预算下仍改善未见场景的恢复率，再保留为按需调用的工具。

## 附录　用 CPU 复现两项关键问题

从仓库根目录执行，使用本机已有环境和数据。第一段只修改内存里的配置副本。第二段只替换教师回答中的物体预测坐标，不改文字解释、候选技能、动作和清单。当前版本的第一段输出为 True，第二段按任务输出原始分和错位分。修正之后，应拒绝不支持的配置，并核对严重错位时的过程分是否按预期下降。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export WM_ROOT="$PWD" WM_RUNTIME="$(realpath ../../wm_runtime)" DATA_DIR="$(realpath ../../data)"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export LD_LIBRARY_PATH="$WM_RUNTIME/envs/fineart-mujoco-py310/native/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

"$WM_RUNTIME/envs/fineart-mujoco-py310/bin/python" - <<'PY'
from tempfile import TemporaryDirectory
from wmllm.env.bimanual_code.onboarding import load_onboarding_spec, verify_onboarding_spec

s = load_onboarding_spec("configs/headless/fineart_real_ep08691_replay.yaml")
s["robot"].update(profile_id="nonexistent", dof=7, controller_mode="invalid", physics_profile="invalid")
s["scene"]["cameras"] = ["missing_camera"]
s["task"]["goal"]["type"] = "unsupported"
s["task"]["instruction"] = "Leave the yellow block on the table."
with TemporaryDirectory() as tmp:
    s["dataset"]["out_dir"] = tmp + "/never_built"
    print("invalid spec accepted", verify_onboarding_spec(s)["all_passed"])
PY

"$WM_RUNTIME/envs/swift-py311/bin/python" - <<'PY'
import json, os, re
from pathlib import Path
from wmllm.reward.causal_trace import score_causal_trace

d = Path(os.environ["DATA_DIR"]) / "processed/llm_wm/bimanual_causal_v2/val"
def rows(name):
    with (d / name).open() as f:
        yield from map(json.loads, f)

def shift(m):
    p = json.loads(m[1])
    for obj in p["pred"].get("obj", {}).values():
        obj["pos_cm"][0] = round(obj["pos_cm"][0] + 30, 2)
    return "<sim>" + json.dumps(p) + "</sim>"

tasks = {r["task_id"]: r for r in rows("rlvr_manifest.jsonl")}
seen = set()
for r in rows("sft_action_sim_cot.jsonl"):
    if r["sample_type"] != "slow_start_plan" or r["scenario_name"] in seen:
        continue
    seen.add(r["scenario_name"])
    a = r["messages"][-1]["content"]
    b = re.sub(r"<sim>(.*?)</sim>", shift, a)
    print(r["scene_id"], [score_causal_trace(tasks[r["scene_id"]], answer,
          reward_style="world_and_outcome", think_mode="slow", position_unit="cm")["reward"]
          for answer in (a, b)])
PY
```
