# wmLLM 外接 AReaL-v2 运行环境

本目录管理 `wmLLM` 的在线 RL 训练运行时，与 `environments/swift/` 彻底隔离，沿用同级源码外接模式（类似 `SWIFT_DIR -> code/ms-swift`）：

| 项目 | 约定 |
| --- | --- |
| 外部源码目录 | `code/AReaL-v2`（环境变量 `AREAL_DIR` 可覆盖，不复用旧版 `code/AReaL`） |
| 锁定版本 / Commit | `v2.1.2` / `112f6643fcbcaabea0af3c28983488f277a758a8`（见 [pins.env](pins.env)） |
| 推理后端 | 默认 **SGLang**（原生启用 `AREAL_VLM_ALIGN_SGLANG=true` 对齐 Qwen3-VL / Qwen3.5 / Qwen3.8-27B 图像预处理） |
| Python & 持久化 venv | CPython `3.12.14` → `wm_runtime/envs/areal-py312` |
| 仿真器隔离 | 物理仿真器**禁止**装入本环境，必须通过 `env_runtime/backends/subprocess_rpc.py` 独立解释器子进程运行 |

## 统一入口用法

```bash
cd /opt/huawei/explorer-env/dataset/ag_data/code/wmLLM

# 1. 不依赖 GPU/venv 的全链路 dry-run 检查
python3 -m trainer.trainer_rl --dry-run \
  --TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B

# 2. 通过独立 RL 入口启动（单机 local / 多机 CCE 自动拉起 Ray 集群并激活 areal-py312）
bash scripts/train/run_rl.sh --RL_BACKEND=areal \
  --TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B

# 3. 环境与 GPU 兼容性自检
bash scripts/train/run_rl.sh --startup-check
```

## H800 实测验证结果

已完成本机 8× NVIDIA H800 80GB（Driver `535.161.08`）实测，完整记录见 [verification.json](verification.json)：

- `torch 2.9.1+cu129`、`sglang 0.5.10.post1`、`flashinfer-python 0.6.7.post3`、`megatron-core 0.19.0`、`ray 2.55.1`、`transformers 5.3.0`、`areal 2.1.2` 全部无错导入；
- `cuda_available=true`、`visible_gpus=8`、BF16 反向传播通过；
- 本地 `Qwen3.5-9B`（`model_type=qwen3_5`、`Qwen3VLProcessor`）加载通过；
- 建环境脚本为 `bash scripts/env/setup_areal_env.sh`（延续 `UV_LINK_MODE=copy` 与 `/tmp/wm-uv-cache-$UID`）。
