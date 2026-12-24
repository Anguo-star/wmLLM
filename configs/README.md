# `configs/` · 协议、数据准备与分阶段训练配方

| 目录 | 用途 |
| --- | --- |
| [training/sft/](training/sft/) | 双臂 CoT 配方及 [Swift、Megatron 默认配置](training/sft/defaults/)。 |
| [training/sft/spar/](training/sft/spar/) | V2 具身验证（SPAR / Honey 按样本 90% / 10%）[9B](training/sft/spar/v2_qwen3_5_9b_fsdp2_bf16_spar_honey_vqa.yaml)、[27B](training/sft/spar/v2_qwen3_8_27b_fsdp2_bf16_spar_honey_vqa.yaml)、[35B-A3B](training/sft/spar/v2_qwen4_35b_a3b_fsdp2_ep_bf16_spar_honey_vqa.yaml) · [V1 对照与配比](../docs/sft.html#mix) · [本地五片调试](training/sft/spar/local_test_debug.yaml) |
| [training/sft/fast_action/](training/sft/fast_action/) | FAST 动作预测。按 [Fast Action 实验总表](../docs/assets/experiments/fast_action.md) 编号，V1 含 CE 和数字损失，V7 含全量和 LoRA。 |
| [training/sft/fast_action/variants/](training/sft/fast_action/variants/) | 9B FP8 分层采样、27B 和 35B-A3B 的模型及后端对照，独立于主线版本号。 |
| [training/rl/](training/rl/) | RL 配方：默认底座 [`defaults/{areal_grpo,swift_grpo}.yaml`](training/rl/defaults/)、真机离线 RLVR（`fineart_swift_grpo_smoke.yaml` / `fineart_rlvr_smoke.yaml`）、路线一自由 CoT 直接物理 RL（`bimanual_direct_free_cot_grpo_smoke.yaml`）、路线三双后端因果内化 RLVR（`bimanual_causal_{swift_grpo,areal}_smoke.yaml`）及 `RoboTwin 2.0` 多轮闭环（`robotwin_smoke.yaml`）。配合 `scripts/train/run_rl.sh` 使用。 |
| [eval/](eval/) | 声明式评测配置（`base/`、`cpt/`、`sft/`、`rl/`、[template.yaml](eval/template.yaml)）、公开资产下载清单 `assets.json`、冻结抽样清单与受控题库。详见 [eval/README.md](eval/README.md)。 |
| [real2sim/](real2sim/) | 场景、真机数据源及回放参数。 |
| [data/cot/tasks/](data/cot/tasks/) | 题库，定义场景起点、指令和判分条件。 |
| [data/cot/distributions/](data/cot/distributions/) | 参考策略的目标布局数和补采种子，修改计划不会启动采集。 |
| [data/cot/recipes/](data/cot/recipes/) | 造数配方，按需组合抽题、采集、预测和筛选。 |
| [data/fineart/joint_delta_fast_trial_v0/](data/fineart/joint_delta_fast_trial_v0/) | 早期关节增量 FAST 试制的字段配置、提示词与 JSON Schema。 |
| [protocols/action/](protocols/action/) | 版本化动作协议。`ee_delta_mm_deg_v3/fineart_trossen/` 保存 FineART Trossen 坐标系、量化、夹爪范围与几何锁定。 |
| [protocols/state/world_state_v1/](protocols/state/world_state_v1/schema.json) | 版本化世界状态与转移协议。锁定 4 维刚体几何锚点（`ObjectAnchor`）、受控关系词表与 9 类状态转移结果枚举。 |

启动 [V8](training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml) 时使用下方路径。已有云侧任务需更新 `TRAIN_CONFIG`，断点续训仍读原 `output_dir`。

```bash
TRAIN_CONFIG=configs/training/sft/fast_action/v8_qwen3_5_9b_fsdp2_bf16_action_events_honey_vqa_num_loss.yaml
```

单条数据样例在 [examples/fineart/fast/](../examples/fineart/fast/README.md)，nanoAstra 对照实验与复现计划见 [nanoastra_fineart_reproduction_plan.json](../docs/assets/experiments/nanoastra_fineart_reproduction_plan.json)。
