# SPAR V4 9B 机器人评测降分分析与重启指南

更新于 2026-12-27

**第 400 步比基座模型少成功 16 局，不能据此断定训练让机器人能力下降。** RoboTwin 上，基座模型能用预设朝向、一次连续执行多步，V4 每轮只能给出一次位移和转角。旧评测还把地面当作位置原点，手腕转角的含义与参考数据不同，机械臂受阻后也没有明确提示。轨迹表明，机械臂几乎没动时，模型很容易重复上一条指令。各项因素分别影响了多少成功率，仍需用同一份权重逐局对照。

**评测侧修正已落地并通过 CPU 几何与回归单测。** 以下成绩全部来自校准前。先保留第 800 步原评测，再用新名称运行校准版。两次结果分开记录。

## 第 400 步为什么得分低

### 动作格式正常，但两种模型能做的动作不同

第 400 步在 RoboTwin 的 22,431 轮里，没有一次回答解析失败，也没有空动作。LIBERO 的 2,000 局共执行 660,000 个物理步，没有提前异常退出。基座模型在 LIBERO 有 1,996 局因非法动作提前结束。两者虽然同为 0 分，执行过程差别很大。

RoboTwin 的 45 轮限制按模型回答计数。基座模型可直接要求“朝下”，一轮还能安排多步，整局执行步数中位数为 50，最多 294 步。它成功的 22 局中，有 6 局用了 48 至 76 步。V4 每轮只执行一步，最多走 45 步。逐局对照时，两者共同成功 3 局，只有基座模型成功 19 局，只有 V4 成功 3 局。

| RoboTwin 同一组 500 局 | 基座模型 | V4 第 400 步 | V4 第 800 步 |
|---|---:|---:|---:|
| 环境判定成功 | 22/500（4.40%） | 6/500（1.20%） | 10/500（2.00%） |
| 模型回答轮数 | — | 22,431 | 22,246 |
| 单臂运动未到达目标 | 43.21% | 25,292/33,226（76.12%） | 13,588/30,944（43.91%） |
| 单臂明确报告几乎没动的次数 | — | 20,654 | 8,553 |
| 相邻两轮动作完全相同 | — | 13,188/21,931（60.13%） | 6,447/21,746（29.65%） |
| 发出过闭爪指令的局数 | 460 | 90 | 193 |
| 用完 45 轮的局数 | — | 494 | 490 |

运动按每只收到运动指令的手臂计数，重复率按同一局内相邻两轮计数。第 800 步比第 400 步多成功 4 局，但两次成功的场景没有重合。只看总分，无法判断哪些任务有了稳定改善。

### 受阻后，下一轮经常重复同一动作

| 上一轮的实测结果 | 第 400 步下一轮重复率 | 第 800 步下一轮重复率 |
|---|---:|---:|
| RoboTwin 所有指令都成功 | 11.86% | 10.42% |
| RoboTwin 至少一只手臂报告几乎没动 | 84.63% | 59.13% |
| RoboTwin 所有收到运动指令的手臂都报告几乎没动 | **88.30%** | **65.74%** |
| LIBERO 已到达目标 | 23.27% | — |
| LIBERO 目标受阻，手臂和夹爪几乎没动 | **90.56%（20,843 / 23,015）** | 仅前两个套件，2,034 / 3,023 |

- **RoboTwin**　第 400 步的 13,188 次重复中，有 10,539 次发生在所有收到指令的手臂都几乎没动之后。第 400、800 步分别有 12,213 和 5,493 轮出现这种情况，计算重复率时只取同局还有下一轮的记录。受阻是根据执行前后的实测位置和朝向判定的，单凭这条记录无法区分规划拒绝、碰撞或跟踪偏差。
- **LIBERO**　回放第 400 步的全部物理步后，可比较的 76,703 次目标切换中，有 31,076 次到达、42,999 次受阻、2,628 次超时。受阻且几乎没动的 23,015 次中，位置变化小于 0.5 厘米、转角小于 2°、夹爪开度变化小于 0.1 厘米。最后一个目标没有下一轮，未计入重复率。

当读数没变时，图像仍可能变化。抽查第 400 步的 403 局和第 800 步的 239 局，每局取首对手臂受阻且四舍五入后读数相同的观测，没有一对的三张图片完全相同。重复是实测到的倾向，不能从解码设置直接推断。

## 修正了什么

V4、V5、V6 的增量评测共用以下改动。训练使用的读取、协议和配置文件逐项与原版本比较，**差异均为 0 字节**。旧版分步动作仍使用原来的坐标、带刻度总览图和历史处理方式。

### RoboTwin 以两臂底座中点为原点，报告指尖位置

[双臂测量与控制](../../../wmllm/eval/benchmarks/robotwin_delta.py) 采用两个底座安装点的中点 `[23.10, -0.465, 78.15]` 厘米。旧抓取点沿手指方向再向前 3.5 厘米，才是两指尖的中点。转腕时同步补偿这段距离。例如从水平前伸转为向下，若要求指尖停在原位，抓取点就要向前、向上各移动 3.5 厘米。单纯转腕会让指尖偏移约 4.95 厘米。

| 初始位置（厘米） | 旧抓取点 | 校准后指尖中点 | CoSFT 仿真参考 |
|---|---|---|---|
| 左臂 | (45.6172, 30.0323, 94.1998) | (26.0165, 30.5673, 16.0498) | (26.0, 30.6, 16.0) |
| 右臂 | (45.7194, −30.5233, 94.0998) | (26.1192, −30.0233, 15.9498) | (26.1, −30.0, 15.9) |

V4 训练使用 RoboDesk 的机器人数据。这里用 CoSFT 的 7,302 局 RoboTwin 记录核对几何关系，不据此推断模型见过这些场景。

- **转腕方向**　水平前伸时三个角约为 `(-1.57, 0, 1.57)` 弧度。第一个角 `roll` 加 1.57，手指就朝下。此时 `pitch` 接近 0，避开了旧定义下 `pitch = ±π/2` 时两个转轴重合、角度难以区分的问题。在第 400、800 步的旧轨迹中，距这个角度不到 0.05 弧度的手臂观测分别只有 10/44,862 和 7/44,492 次。新定义对齐了转角含义，尚无证据把大部分失败归因于转轴重合。
- **头顶相机**　使用本轮缓存的原始 320×240 彩色图，不加刻度、不拉伸对比度、不再拍一次。工作台上的 `+x` 指向画面上方，`+y` 指向左方。两路腕部图像保持原处理方式。真实环境若没有有效头顶图，会明确报错。

### LIBERO 根据场景读取 Panda 底座

[场景读取](../../../wmllm/eval/benchmarks/adapters/libero.py) 在预热后读取机器人底座的位置和朝向。[单臂控制](../../../wmllm/eval/benchmarks/libero_delta.py) 把夹爪位置和手腕朝向换算到底座坐标，模型给出动作后再把目标换回世界坐标。以 Spatial 为例，首轮 `x / z` 中位数从 `−20.80 / 117.38` 变成 `45.20 / 26.18` 厘米。当前 40 个任务的底座都没有旋转，给定同一条增量指令，物理目标保持不变。

| 套件 | 任务和场景 | 底座在世界坐标中的位置（厘米） |
|---|---|---|
| Spatial | 10 个桌面任务 | `[-66, 0, 91.2]` |
| Object | 10 个地面任务 | `[-60, 0, 0]` |
| Goal | 10 个桌面任务 | `[-66, 0, 91.2]` |
| LIBERO-10 | 4 个厨房、5 个客厅、1 个书房任务 | 厨房 `[-66, 0, 91.2]`，客厅 `[-51, 0, 42]`，书房 `[-75, 0, 91.2]` |

外部相机 `ext1` 迎面拍摄机器人，工作台上的 `+x` 指向画面下方，`+y` 指向左方。腕部相机 `wrist` 随夹爪转动。当夹爪朝下且 `yaw = 0` 时，`+x` 指向画面上方，`+y` 指向右方。保留原图像顺序和方向处理。

### 只在下一轮提示未到达的目标

[执行提示](../../../wmllm/eval/benchmarks/delta_policy.py) 放在实测状态和相机说明之间，保留尝试过的动作，提示本身不写入历史。RoboTwin 只指出明确报告几乎没动的手臂。LIBERO 只在请求移动或转腕、未到达目标且位置、朝向和开度变化都低于上述阈值时提示。等待、单独操作夹爪或已稳定抓住物体不会触发提示。

不自动重试，不增加步数。RoboTwin 仍为 45 轮。LIBERO 预热 10 步后，四个套件依次最多执行 220、280、300、520 个物理步。单个目标最多执行 20 步，连续 5 步没有进展就重新观察。任务成功仍由仿真环境判定。

## 云端进度与重启续跑清单

**2026-12-28 停机重启快照：所有本地评测进程与 8 张 GPU 显存已清零释放，已完成分片均已落盘共享存储，机器重启后可直接一键断点续跑。**

- **远端代码基线**：`Holosemantix/wmLLM` `main` 已包含全部评测对齐优化、`iter-800` Excel 实验台账及本指南（17 个训练读取与协议哈希受保护文件保持 0 字节改动）。
- **云端训练状态**：
  - `SPAR V4 9B`（`v1-20261226-155851`）已跑满 **2,000 / 2,000** 步正常结束，且已完成 `checkpoint-2000/hf` 权重导出（`/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/outputs/v4_qwen3_5_9b_fsdp2_bf16_spar_only/v1-20261226-155851/checkpoint-2000/hf`）。
  - `SPAR V5 9B`（`v0-20261227-202602`）正在云端 48 卡持续训练；`SPAR V6` 配置已就绪。
- **本地评测状态**：
  - `iter-400`（校准前）与 `iter-800`（校准前，`run_key: 4b793e5121122cd3bb918e97f00d0efa`）8 项评测均已 100% 完成并同步至 [Excel 实验记录](../../team/data_and_training.xlsx)。
  - `iter-2000`（**校准后**，`run_key: cdff27d17a308d213516263cdd3099f8`）在重启前已安全停机，目录 `/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/outputs/eval/v4_qwen3_5_9b_fsdp2_bf16_spar_only/iter-2000/` 下已完成并持久化 **RoboTwin `99 / 500` 局**（`distributed.resume: true` 开启，`--dry-run` 已校验无锁冲突，重启后原命令直接从第 100 局自动续跑）。

### 1. 已完成的校准前第 800 步全量成绩（已同步至 Excel）

原运行标识为 `4b793e5121122cd3bb918e97f00d0efa`，目录为 `wm_runtime/outputs/eval/v4_qwen3_5_9b_fsdp2_bf16_spar_only/iter-800/`，8 项已全部跑完并登记进 [Excel 实验记录](../../team/data_and_training.xlsx)：RoboTwin **2.00%**（10/500）、LIBERO Spatial **0.00%**、LIBERO Object **0.00%**、LIBERO Goal **0.20%**（1/500，`turn_on_the_stove`）、LIBERO 10 **0.00%**、ERQA **32.25%**（129/400）、CV-Bench **84.24%**（2D 77.90% · 3D 90.58%）、MMMU **51.78%**（466/900）。

### 2. 机器重启后第一步：一键续跑第 2,000 步校准版评测

机器重启上线后，进入项目根目录执行以下命令即可无缝续跑 `iter-2000`（自动复用已落盘的 `99 / 500` 局 RoboTwin 分片，跑完剩余 RoboTwin、4 个 LIBERO 套件及 3 项 VQA）：

```bash
cd /opt/agy_workspace/explorer-env/dataset/ag_data/code/wmLLM.agy
MA_NUM_HOSTS=1 MA_NUM_GPUS=8 \
work_dir=/opt/huawei/explorer-env/dataset/ag_data/code/wmLLM \
run_shell_script=scripts/eval/run_eval.sh \
bash scripts/eval/run_eval.sh \
  --DATA_DIR=/opt/huawei/explorer-env/dataset/ag_data/data \
  --EVAL_CONFIG=configs/eval/sft/spar/v4_qwen3_5_9b.yaml \
  --MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/outputs/v4_qwen3_5_9b_fsdp2_bf16_spar_only/v1-20261226-155851/checkpoint-2000/hf \
  --WM_RUNTIME=/opt/huawei/explorer-env/dataset/ag_data/wm_runtime \
  --run_shell_script=scripts/eval/run_eval.sh \
  --work_dir=/opt/huawei/explorer-env/dataset/ag_data/code/wmLLM \
  --MA_NUM_HOSTS=1 --MA_NUM_GPUS=8
```

8 项全部跑完后，读取 `wm_runtime/outputs/eval/v4_qwen3_5_9b_fsdp2_bf16_spar_only/iter-2000/summary.json`，将 `iter-2000` 成绩更新进 [Excel 实验记录](../../team/data_and_training.xlsx)，再运行 `sync_team.py` 与 `update_handbook.py` 同步手册（并接力评测云端训出的 `SPAR V5 9B` 断点）。

### 3. 可选：按需补测同一份第 800 步权重的校准版对照

若 `iter-2000` 结束后需要单独拆解“评测校准收益”与“`800 → 2000` 步继续训练收益”，可用独立名称补测第 800 步校准版（保留原 `iter-800/` 未校准归档不覆盖）：

```bash
set -e
root=/opt/huawei/explorer-env/dataset/ag_data
export WM_DOWNLOAD_DIR="$root" WM_RUNTIME="$root/wm_runtime"
export DATA_DIR="$root/data" NANOASTRA_ROOT="$root/code/nanoAstra"
export CODE_DIR="$PWD" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export NNODES=1 NODE_RANK=0 NPROC_PER_NODE=8
unset RUN_KEY RUN_ID
experiment="$WM_RUNTIME/outputs/v4_qwen3_5_9b_fsdp2_bf16_spar_only"
config=configs/eval/sft/spar/v4_qwen3_5_9b.yaml
ckpt800="$experiment/v0-20261225-173340/checkpoint-800"
aligned800=(--EVAL_CONFIG="$config" --MODEL_DIR="$ckpt800/hf"
            --NAME=v4_qwen3_5_9b_spar_eval_aligned --ITER=800)
bash scripts/eval/run_eval.sh "${aligned800[@]}" --dry-run
bash scripts/eval/run_eval.sh "${aligned800[@]}"
```

沿用相同任务、随机种子、初始状态、解码设置和步数限制。每次运行均须核对 RoboTwin 500 局、四个 LIBERO 套件各 500 局，以及 ERQA、CV-Bench、MMMU 三项完整成绩；8 项齐全后再登记到 [Excel 实验记录](../../team/data_and_training.xlsx)，未跑完的项目保留为待评，不能按零分登记。
