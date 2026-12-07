# `configs/` · 协议、数据准备与分阶段训练配方

| 目录 | 用途 |
| --- | --- |
| [training/cpt/](training/cpt/) | 预留 CPT 继续预训练配方目录（与 `sft/`、`rl/` 保持同一阶段维度）。 |
| [training/sft/](training/sft/) | SFT 配方：[`qwen3_8_27b_fp8.yaml`](training/sft/qwen3_8_27b_fp8.yaml)（FineART）、[`qwen3_8_27b_fp8_fineart_honey_vqa.yaml`](training/sft/qwen3_8_27b_fp8_fineart_honey_vqa.yaml)（混入 Honey VQA）及默认配方 [`defaults/`](training/sft/defaults/)。 |
| [training/rl/](training/rl/) | RL 配方：[`defaults/areal_grpo.yaml`](training/rl/defaults/areal_grpo.yaml)、单任务冒烟 [`robotwin_smoke.yaml`](training/rl/robotwin_smoke.yaml) 及预留 `verl`/`swift` 默认配方。配合 `scripts/train/run_rl.sh` 使用，支持 `--WM_ENV_BACKEND` / `--WM_VERIFIER` / `--WM_REWARD_MODE` / `--WM_MAX_TURNS` / `--LEARNING_RATE` 等命令行覆盖。 |
| [data_preparation/fineart/joint_delta_fast_trial_v0/](data_preparation/fineart/joint_delta_fast_trial_v0/) | 早期关节增量 FAST 试制的字段配置、提示词与 JSON Schema。 |
| [protocols/action/](protocols/action/) | 版本化动作协议。`ee_delta_mm_deg_v3/fineart_trossen/` 保存 FineART Trossen 坐标系、量化、夹爪范围与几何锁定。 |

单条数据样例在 [examples/fineart/fast/](../examples/fineart/fast/README.md)，nanoAstra 对照实验与复现计划见 [nanoastra_fineart_reproduction_plan.json](../reports/experiments/nanoastra_fineart_reproduction_plan.json)。
