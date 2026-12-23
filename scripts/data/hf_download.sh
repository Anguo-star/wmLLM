#!/usr/bin/env bash

export http_proxy=http://10.78.11.77:3128  
export https_proxy=http://10.78.11.77:3128
export HF_ENDPOINT=https://hf-mirror.com/

# ================= 配置区 =================

# REPO_ID="Hugo-AGI/nanoAstra"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/models/nanoAstra"

# REPO_ID="Qwen/Qwen3.5-9B"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.5-9B"

# REPO_ID="Qwen/Qwen4-35B-A3B"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen4-35B-A3B"

# REPO_ID="Qwen/Qwen3.8-27B"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/models/Qwen/Qwen3.8-27B"


# REPO_ID="Agent-as-Policy/agent-as-policy"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/data/Agent-as-Policy/agent-as-policy"

# REPO_ID="HoneyDataV2/Honey-Data-V2"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/wm_share/data/HoneyDataV2/Honey-Data-V2"

# REPO_ID="OpenMOSS-Team/robocasa365-lerobot-v3.0"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/wm_share/data/OpenMOSS-Team/robocasa365-lerobot-v3.0"

# REPO_ID="nvidia/Cosmos3-DROID"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/wm_share/data/nvidia/Cosmos3-DROID"

# 未下载完整
REPO_ID="tencent/Hy-Embodied-0.5-VLA-Data"
LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/data/tencent/Hy-Embodied-0.5-VLA-Data"


# REPO_ID="Haodong082399/Fast-RUA-SFT-Action"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/data/Fast-RUA-SFT-Action"

# REPO_ID="zhide730/Fast-RUA-SFT-Action-Reasoning"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/data/Fast-RUA-SFT-Action-Reasoning"

# REPO_ID="Candlest/Robot-Use-Agent-SFTData"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/data/Robot-Use-Agent-SFTData"

# REPO_ID="YijiaFan/CaPtain-SFT-Data"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/data/CaPtain-SFT-Data"

# REPO_ID="manyuan97/SPAR-CoSFT-Sim"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/data/SPAR-CoSFT-Sim"

# REPO_ID="manyuan97/SPAR-CPT-RoboDesk"
# LOCAL_DIR="/opt/huawei/explorer-env/dataset/ag_data/data/SPAR-CPT-RoboDesk"

REPO_TYPE="dataset"
# REPO_TYPE="model"


# 降低并发，减少短时间内触发 10000 次/5分钟 的 API 限流
MAX_WORKERS=2
MAX_RETRIES=0

# 普通网络错误的退避等待时间（秒）
BASE_WAIT=15
MAX_WAIT=300
# 触发 429 限流时的固定冷却时间（HF 限流窗口为 5 分钟 = 300 秒）
RATE_LIMIT_WAIT=310

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=300
export HF_HUB_ETAG_TIMEOUT=60
export HF_ENDPOINT="https://hf-mirror.com"
# 如果直连官网可用，建议注释上面镜像行并配置自己的 Token：
# export HF_TOKEN="hf_你的Token"
# =========================================

if ! command -v hf >/dev/null 2>&1; then
    for candidate in /opt/huawei/explorer-env/dataset/ag_data/wm_runtime/envs/*/bin/hf; do
        if [ -x "$candidate" ]; then
            export PATH="$(dirname "$candidate"):$PATH"
            break
        fi
    done
fi

if ! command -v hf >/dev/null 2>&1; then
    echo "错误：未找到 hf 命令，请先安装 huggingface_hub[cli] 或激活对应的虚拟环境。" >&2
    exit 1
fi

tmp_log=$(mktemp)
cleanup() {
    rm -f "$tmp_log"
}
trap 'cleanup; echo -e "\n[$(date "+%F %T")] 检测到手动中断，停止下载并退出。"; exit 130' INT TERM
trap cleanup EXIT

mkdir -p "$LOCAL_DIR"

attempt=1
wait_time=$BASE_WAIT

while true; do
    echo "============================================================"
    echo "[$(date "+%F %T")] 开始第 ${attempt} 次尝试下载..."
    echo "============================================================"

    : > "$tmp_log"
    start_ts=$(date +%s)

    # 同时输出到屏幕并记录到临时日志，用于检测静默降级和 429 错误
    hf download "$REPO_ID" \
        --local-dir "$LOCAL_DIR" \
        --repo-type "$REPO_TYPE" \
        --max-workers "$MAX_WORKERS" 2>&1 | tee "$tmp_log"

    exit_code=${PIPESTATUS[0]}
    end_ts=$(date +%s)
    duration=$((end_ts - start_ts))

    # 检查是否触发了“返回本地残缺目录”的假成功
    is_offline_fallback=0
    if grep -q "Returning existing local_dir" "$tmp_log"; then
        is_offline_fallback=1
    fi

    # 检查是否触发了 429 限流
    is_rate_limited=0
    if grep -qE "429 Client Error|rate limit" "$tmp_log"; then
        is_rate_limited=1
    fi

    incomplete_count=$(find "$LOCAL_DIR" -name "*.incomplete" 2>/dev/null | wc -l)

    if [ "$exit_code" -eq 0 ] && [ "$is_offline_fallback" -eq 0 ] && [ "$incomplete_count" -eq 0 ]; then
        echo "[$(date "+%F %T")] 校验通过（无降级警告、无 .incomplete 残留），下载全部完成！"
        exit 0
    fi

    if [ "$MAX_RETRIES" -gt 0 ] && [ "$attempt" -ge "$MAX_RETRIES" ]; then
        echo "[$(date "+%F %T")] 已达到最大重试次数 (${MAX_RETRIES})，下载失败退出。"
        exit 1
    fi

    # 根据失败类型决定等待时间
    if [ "$is_rate_limited" -eq 1 ]; then
        jitter=$((RANDOM % 21))
        sleep_time=$((RATE_LIMIT_WAIT + jitter))
        echo "[$(date "+%F %T")] 检测到 429 限流（降级标志: ${is_offline_fallback}，退出码: ${exit_code}）。等待 ${sleep_time} 秒跨过 5 分钟限流窗口..."
        wait_time=$BASE_WAIT
    else
        if [ "$duration" -gt 180 ]; then
            wait_time=$BASE_WAIT
        fi
        jitter=$((RANDOM % 11))
        sleep_time=$((wait_time + jitter))
        echo "[$(date "+%F %T")] 下载中断（退出码: ${exit_code}，降级标志: ${is_offline_fallback}，残留文件: ${incomplete_count}，耗时 ${duration}s）。等待 ${sleep_time} 秒后重试..."

        wait_time=$((wait_time * 2))
        if [ "$wait_time" -gt "$MAX_WAIT" ]; then
            wait_time=$MAX_WAIT
        fi
    fi

    sleep "$sleep_time"
    attempt=$((attempt + 1))
done