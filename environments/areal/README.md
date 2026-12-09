# wmLLM 持久化 AReaL 运行环境

本目录管理 `wmLLM` 的在线 RL 训练运行时，与 `environments/swift/` 彻底隔离，`areal` 及所有第三方依赖均按锁定版本以**非 editable 实体包**安装进 `site-packages`（运行时零外部源码目录依赖）：

| 项目 | 约定 |
| --- | --- |
| 锁定包版本 / Commit | `areal==2.1.2`（`inclusionAI/AReaL` @ `112f6643fcbcaabea0af3c28983488f277a758a8`，见 [pins.env](pins.env)） |
| 安装方式 | 非 editable 实体包直接装入 `wm_runtime/envs/areal-py312/lib/python3.12/site-packages/areal`（无需本地保留源码目录；仅做框架源码联调时才可选导出 `AREAL_DIR`） |
| 推理后端 | 默认 **SGLang**（原生启用 `AREAL_VLM_ALIGN_SGLANG=true` 对齐 Qwen3-VL / Qwen3.5 / Qwen3.8-27B 图像预处理） |
| Python & 持久化 venv | CPython `3.12.14` → `wm_runtime/envs/areal-py312` |
| 仿真器隔离 | 物理仿真器**禁止**装入本环境，必须通过 `wmllm/env/rpc/client.py` 独立解释器子进程运行 |

## 统一入口用法

```bash
cd /opt/huawei/explorer-env/dataset/ag_data/code/wmLLM

# 1. 不依赖 GPU/venv 的全链路 dry-run 检查
python3 -m wmllm.trainer.rl --dry-run \
  --RL_CONFIG=configs/training/rl/fineart_rlvr_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B

# 2. 通过独立 RL 入口启动（单机 local / 多机 CCE 自动拉起 Ray 集群并激活 areal-py312）
bash scripts/train/run_rl.sh --RL_BACKEND=areal \
  --RL_CONFIG=configs/training/rl/robotwin_smoke.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B

# 3. 环境与 GPU 兼容性自检
bash scripts/train/run_rl.sh --startup-check
```

## H800 实测验证结果

已完成本机 8× NVIDIA H800 80GB（Driver `535.161.08`）实测，完整记录见 [verification.json](verification.json)：

- `torch 2.9.1+cu129`、`sglang 0.5.10.post1`、`flashinfer-python 0.6.7.post3`、`megatron-core 0.19.0`、`ray 2.55.1`、`transformers 5.3.0`、`areal 2.1.2` 全部无错导入；
- `cuda_available=true`、`visible_gpus=8`、BF16 反向传播通过；
- 本地 `Qwen3.5-9B`（`model_type=qwen3_5`、`Qwen3VLProcessor`）加载通过；
- 建环境脚本为 `bash scripts/env/setup_areal_env.sh`（延续 `UV_LINK_MODE=copy` 与 `/tmp/wm-uv-cache-$UID`，安装完毕自动打包单文件加速包 `wm_runtime/overlays/areal-py312.tar`）。

## 节点本地 NVMe 加速缓存（避免 SFS Turbo 冷导包耗时）

`wm_runtime/envs/areal-py312` 位于共享盘用于跨节点持久化；启动训练或 `--startup-check` 时，`scripts/train/run_rl.sh` 会通过 `wm_stage_areal_local` 自动把 `wm_runtime/overlays/areal-py312.tar` 解包并重定位到节点本地 `/tmp/wm-local-runtime-$UID/areal-py312`（`flock` 并发安全 + `.stamp` 版本校验 + `>=25 GiB` 空间检测），把多进程 SGLang/FSDP/Ray 冷启动从 ~9 分钟压到 <1 分钟：

```bash
# 对已有 areal-py312 单独生成/刷新单文件加速包（无需重装）
bash scripts/env/setup_areal_env.sh --pack-bundle

# 显式关闭本地缓存、直接读取共享盘
WM_LOCAL_ENV_CACHE=0 bash scripts/train/run_rl.sh --startup-check
```
