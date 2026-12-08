# `scripts/` · 按职责划分的启动与运维脚本

`scripts/` 提供按配置启动完整流程的入口。单项检查、转换和修复工具放在 `tools/`。训练和预处理共同调用的数据逻辑放在 `wmllm/dataset/`。

启动入口跟**训练阶段**走，建环境与自检跟**技术栈**走，数据与报告脚本各自独立：

| 目录 | 职责 | 文件与常用入口 |
| --- | --- | --- |
| [train/](train/) | 各阶段训练启动入口（SFT/CPT 走 `torchrun`，RL 走 CCE Ray 集群，详见 [`wmllm/trainer/README.md`](../wmllm/trainer/README.md)） | `bash scripts/train/run_sft.sh`、`bash scripts/train/run_rl.sh`（预留 `run_cpt.sh`） |
| [eval/](eval/) | 离线定量评测启动入口（支持自动拉起并清理临时 SGLang、连接已有服务或纯 CPU Oracle 自检，详见 [`wmllm/eval/README.md`](../wmllm/eval/README.md)） | `bash scripts/eval/run_eval.sh` |
| [run/](run/) | 具身任务闭环执行与标准 WebSocket 策略服务启动入口（详见 [`wmllm/agent/README.md`](../wmllm/agent/README.md) 与 [`wmllm/env/README.md`](../wmllm/env/README.md)） | `bash scripts/run/run_task.sh`、`bash scripts/run/serve_agent.sh` |
| [env/](env/) | 共享环境激活、各技术栈持久化安装与 GPU/FP8 自检 | `source scripts/env/wm_env.sh`、`setup_swift_env.sh`、`setup_areal_env.sh`、`check_*.py` |
| [data/](data/) | 按 SFT 配方预处理数据、运行 FineART 批处理、下载数据与模型 | `python scripts/data/prepare_data.py --TRAIN_CONFIG=<yaml>`、`bash scripts/data/build_fineart_fast_batch.sh`、`bash scripts/data/hf_download.sh` |
| [reports/](reports/) | 旧版技术调研 HTML（`reports/world_model_predictor_survey.html`）的资源与容量同步脚本 | `python scripts/reports/update_capacity_assets.py`、`update_predictor_plan.py` |
