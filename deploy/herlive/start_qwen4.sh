#!/usr/bin/env bash
# Pure-environment launcher for Strata (HerLive Edition) with SM-aware auto-opt
# and Live Responses Extension v1.
#
# Usage:
#   STRATA_API_KEY="your-secret" ./deploy/herlive/start_qwen4.sh
#   STRATA_TIER=32g STRATA_MODEL_DIR=/data/models/qwen4-ud-q4-k-xl STRATA_API_KEY="..." ./deploy/herlive/start_qwen4.sh

set -euo pipefail

export STRATA_ROOT="${STRATA_ROOT:-/opt/Strata}"
export STRATA_PYTHON="${STRATA_PYTHON:-${STRATA_ROOT}/terminal/.venv/bin/python}"
export STRATA_ENGINE_BIN="${STRATA_ENGINE_BIN:-${STRATA_ROOT}/build-cuda/strata}"
export STRATA_VISION_BIN="${STRATA_VISION_BIN:-${STRATA_ROOT}/build-vision-cuda/bin/strata-vision}"
export STRATA_LOG_DIR="${STRATA_LOG_DIR:-/var/log/strata}"
export STRATA_GPU_ID="${STRATA_GPU_ID:-0}"

# Locate CUDA runtime libs if CUDA_LIB_DIR is unset.
if [ -z "${CUDA_LIB_DIR:-}" ]; then
  for d in /usr/local/cuda/lib64 /usr/local/cuda/targets/x86_64-linux/lib /usr/local/cuda-13.2/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda-12.8/lib64; do
    if [ -d "${d}" ]; then
      CUDA_LIB_DIR="${d}"
      break
    fi
  done
fi
if [ -n "${CUDA_LIB_DIR:-}" ]; then
  export LD_LIBRARY_PATH="${CUDA_LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi

# Auto-detect GPU VRAM, desktop GUI, and host RAM when tier/quant are unset.
VRAM_MIB=""
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MIB="$(nvidia-smi --id="${STRATA_GPU_ID}" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
fi
RAM_GIB=64
if [ -r /proc/meminfo ]; then
  RAM_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
  if [ -n "${RAM_KB}" ]; then
    RAM_GIB="$(( RAM_KB / 1048576 ))"
  fi
fi
DESKTOP_GUI=0
if [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
  DESKTOP_GUI=1
fi

STRATA_TIER="${STRATA_TIER:-auto}"
if [ "${STRATA_TIER}" = "auto" ]; then
  if [ -n "${VRAM_MIB}" ] && [ "${VRAM_MIB}" -ge 29696 ]; then
    STRATA_TIER="32g"
  else
    STRATA_TIER="24g"
  fi
fi

if [ "${STRATA_TIER}" = "32g" ]; then
  export STRATA_QUANT="${STRATA_QUANT:-UD-Q4_K_XL}"
  export STRATA_PARALLEL="${STRATA_PARALLEL:-2}"
  export STRATA_MAX_CONTEXT="${STRATA_MAX_CONTEXT:-262144}"
  if [ "${RAM_GIB}" -lt 44 ]; then
    export STRATA_CONVERSATION_CACHE_MIB="${STRATA_CONVERSATION_CACHE_MIB:-8192}"
    export STRATA_PARK_SEGPOOL_MIB="${STRATA_PARK_SEGPOOL_MIB:-2048}"
  else
    export STRATA_CONVERSATION_CACHE_MIB="${STRATA_CONVERSATION_CACHE_MIB:-24576}"
    export STRATA_PARK_SEGPOOL_MIB="${STRATA_PARK_SEGPOOL_MIB:-6144}"
  fi
  export STRATA_VRAM_RESERVE_MIB="${STRATA_VRAM_RESERVE_MIB:-$(( DESKTOP_GUI ? 512 : 256 ))}"
  export STRATA_PF_MXFP8_CACHE_MIB="${STRATA_PF_MXFP8_CACHE_MIB:-0}"
  export STRATA_SLOT_KV_ELASTIC="${STRATA_SLOT_KV_ELASTIC:-1}"
  export STRATA_BATCH_MTP="${STRATA_BATCH_MTP:-1}"
  export STRATA_BATCH_MTP_FUSED="${STRATA_BATCH_MTP_FUSED:-1}"
else
  export STRATA_QUANT="${STRATA_QUANT:-UD-IQ4_XS}"
  export STRATA_PARALLEL="${STRATA_PARALLEL:-1}"
  export STRATA_MAX_CONTEXT="${STRATA_MAX_CONTEXT:-147456}"
  export STRATA_CONVERSATION_CACHE_MIB="${STRATA_CONVERSATION_CACHE_MIB:-8192}"
  export STRATA_PARK_SEGPOOL_MIB="${STRATA_PARK_SEGPOOL_MIB:-2048}"
  export STRATA_VRAM_RESERVE_MIB="${STRATA_VRAM_RESERVE_MIB:-$(( DESKTOP_GUI ? 512 : 256 ))}"
fi

QUANT_LOWER="$(printf '%s' "${STRATA_QUANT}" | tr '[:upper:]' '[:lower:]')"
export STRATA_MODEL_DIR="${STRATA_MODEL_DIR:-/data/models/qwen4-${QUANT_LOWER}}"
export STRATA_TRUNK_GGUF="${STRATA_TRUNK_GGUF:-${STRATA_MODEL_DIR}/Qwen4-35B-A3B-${STRATA_QUANT}-trunk40.gguf}"
export STRATA_PACK_DIR="${STRATA_PACK_DIR:-${STRATA_MODEL_DIR}/pack}"
export STRATA_PLE_GGUF="${STRATA_PLE_GGUF:-${STRATA_MODEL_DIR}/${STRATA_QUANT}/Qwen4-35B-A3B-${STRATA_QUANT}-00002-of-00002.gguf}"
export STRATA_MTP_DIR="${STRATA_MTP_DIR:-${STRATA_MODEL_DIR}/mtp-rt}"
export STRATA_MMPROJ_GGUF="${STRATA_MMPROJ_GGUF:-${STRATA_MODEL_DIR}/mmproj-BF16.gguf}"
export STRATA_TOKENIZER_DIR="${STRATA_TOKENIZER_DIR:-${STRATA_MODEL_DIR}/pack/tokenizer}"
export STRATA_CHAT_TEMPLATE="${STRATA_CHAT_TEMPLATE:-${STRATA_MODEL_DIR}/tokenizer/chat_template.jinja}"
export STRATA_EXPERT_PROFILE="${STRATA_EXPERT_PROFILE:-${STRATA_MODEL_DIR}/profile.bin}"

# Service identity & network defaults (port 8080 avoids JupyterLab 8888 and matches HerLive preset).
export STRATA_MODEL_NAME="${STRATA_MODEL_NAME:-qwen4-35b-a3b}"
export STRATA_HOST="${STRATA_HOST:-127.0.0.1}"
export STRATA_PORT="${STRATA_PORT:-8080}"
if [ -z "${STRATA_API_KEY:-}" ] || [ "${STRATA_API_KEY}" = "change-me" ]; then
  if [ "${STRATA_ALLOW_NO_API_KEY:-0}" = "1" ]; then
    export STRATA_API_KEY=""
  else
    STRATA_API_KEY="$("${STRATA_PYTHON}" -c 'import secrets; print(secrets.token_hex(24))')"
    export STRATA_API_KEY
    echo "[herlive-start] Generated ephemeral STRATA_API_KEY=${STRATA_API_KEY}"
  fi
fi

# Universal SM-aware optimization & engine defaults (cross-SM safe: sm_80..sm_120, CUDA 12.x/13.x).
export STRATA_SPEC="${STRATA_SPEC:-4}"
export STRATA_KV_TYPE="${STRATA_KV_TYPE:-int8}"
export STRATA_PREFILL_CHUNK="${STRATA_PREFILL_CHUNK:-4096}"
export STRATA_PLE_IO="${STRATA_PLE_IO:-ram}"
export STRATA_VISION_GPU="${STRATA_VISION_GPU:-1}"
export STRATA_VISION_THREADS="${STRATA_VISION_THREADS:-14}"

export STRATA_AUTO_OPT="${STRATA_AUTO_OPT:-1}"
export STRATA_VISION_FAST="${STRATA_VISION_FAST:-1}"
export STRATA_VISION_SHM="${STRATA_VISION_SHM:-1}"
export STRATA_VIT_BATCH="${STRATA_VIT_BATCH:-1}"
export STRATA_VIT_RESIZE="${STRATA_VIT_RESIZE:-stretch}"
export STRATA_VISION_MAX_TOKENS="${STRATA_VISION_MAX_TOKENS:-2048}"
export STRATA_VISION_CACHE_MAX="${STRATA_VISION_CACHE_MAX:-128}"

export STRATA_PLE_MT="${STRATA_PLE_MT:-1}"
export STRATA_KV_GROW_FREE_FIRST="${STRATA_KV_GROW_FREE_FIRST:-1}"
export STRATA_MMQ_TIER_SORT="${STRATA_MMQ_TIER_SORT:-1}"
export STRATA_REFILL_ASYNC="${STRATA_REFILL_ASYNC:-1}"
export STRATA_SOLO_MERGE_FIRST="${STRATA_SOLO_MERGE_FIRST:-1}"
export STRATA_PREFILL_CPU_SHARE="${STRATA_PREFILL_CPU_SHARE:-auto}"

export STRATA_QSA_SPLIT_ATTN="${STRATA_QSA_SPLIT_ATTN:-2}"
export STRATA_QSA_ROWS="${STRATA_QSA_ROWS:-1}"
export STRATA_MTP_COND_GRAPH="${STRATA_MTP_COND_GRAPH:-1}"
export STRATA_MTP_2TIER_VOCAB="${STRATA_MTP_2TIER_VOCAB:-1}"
export STRATA_MTP_FAST_PROB_SAMPLE="${STRATA_MTP_FAST_PROB_SAMPLE:-1}"

export STRATA_PARK_ASYNC="${STRATA_PARK_ASYNC:-1}"
export STRATA_PARK_FAST_SYNC="${STRATA_PARK_FAST_SYNC:-1}"
export STRATA_CKPT_ASYNC="${STRATA_CKPT_ASYNC:-1}"
export STRATA_CKPT_GATHER="${STRATA_CKPT_GATHER:-1}"
export STRATA_CKPT_POOL_READY="${STRATA_CKPT_POOL_READY:-12}"
export STRATA_SLIDING_PREFIX="${STRATA_SLIDING_PREFIX:-1}"
export STRATA_CACHE_MESSAGE_BOUNDARY="${STRATA_CACHE_MESSAGE_BOUNDARY:-1}"
export STRATA_QWEN4_PIN_EFFORT="${STRATA_QWEN4_PIN_EFFORT:-low}"
export STRATA_QWEN4_PIN_BUDGETS="${STRATA_QWEN4_PIN_BUDGETS:-low=128,medium=768,high=1536,xhigh=8192}"
export STRATA_UPDATE_CHECK="${STRATA_UPDATE_CHECK:-0}"

for req_path in "${STRATA_ENGINE_BIN}" "${STRATA_VISION_BIN}" "${STRATA_TRUNK_GGUF}" "${STRATA_PLE_GGUF}" "${STRATA_MMPROJ_GGUF}"; do
  if [ ! -e "${req_path}" ]; then
    echo "[herlive-start] ERROR: missing required file: ${req_path}" >&2
    echo "[herlive-start] Hint: run 'herlive-prepare' (or ./deploy/herlive/prepare_qwen4.sh) first." >&2
    exit 1
  fi
done

mkdir -p "${STRATA_LOG_DIR}"
RUNTIME_CFG="${STRATA_LOG_DIR}/runtime-config.json"

"${STRATA_PYTHON}" - <<'PY'
import json, os

def opt_path(k):
    v = os.environ.get(k, "").strip()
    return v if v and os.path.exists(v) else None

args = [
    "--pack", os.environ["STRATA_PACK_DIR"],
    "--native", os.environ["STRATA_TRUNK_GGUF"],
    "--native-dense-gguf", os.environ["STRATA_TRUNK_GGUF"],
    "--ple-gguf", os.environ["STRATA_PLE_GGUF"],
    "--ple-io", os.environ.get("STRATA_PLE_IO", "ram"),
    "--expert-cache", "auto",
    "--kv-grow",
    "--prefill", os.environ.get("STRATA_PREFILL_CHUNK", "4096"),
    "--kv", os.environ.get("STRATA_KV_TYPE", "int8"),
    "--vision",
    "--mtp", os.environ["STRATA_MTP_DIR"],
    "--spec", os.environ.get("STRATA_SPEC", "4"),
    "--max-context", os.environ.get("STRATA_MAX_CONTEXT", "262144"),
    "--conversation-cache-mib", os.environ.get("STRATA_CONVERSATION_CACHE_MIB", "24576"),
    "--vram-reserve-mib", os.environ.get("STRATA_VRAM_RESERVE_MIB", "256"),
]
prof = opt_path("STRATA_EXPERT_PROFILE")
if prof:
    args += ["--expert-profile", prof]

cfg = {
    "exe": os.environ["STRATA_ENGINE_BIN"],
    "model_name": os.environ.get("STRATA_MODEL_NAME", "qwen4-35b-a3b"),
    "family": "qwen4",
    "backend": "cuda",
    "gpu": int(os.environ.get("STRATA_GPU_ID", "0")),
    "host": os.environ.get("STRATA_HOST", "127.0.0.1"),
    "port": int(os.environ.get("STRATA_PORT", "8080")),
    "api_key": os.environ.get("STRATA_API_KEY", ""),
    "parallel": int(os.environ.get("STRATA_PARALLEL", "2")),
    "open_browser": False,
    "log": f"{os.environ['STRATA_LOG_DIR']}/engine.log",
    "tokenizer": os.environ["STRATA_TOKENIZER_DIR"],
    "args": args,
    "vision": {
        "exe": os.environ["STRATA_VISION_BIN"],
        "mmproj": os.environ["STRATA_MMPROJ_GGUF"],
        "model": os.environ["STRATA_TRUNK_GGUF"],
        "gpu": os.environ.get("STRATA_VISION_GPU", "1") not in ("0", "false", "False"),
        "max_tokens": int(os.environ.get("STRATA_VISION_MAX_TOKENS", "2048")),
        "threads": int(os.environ.get("STRATA_VISION_THREADS", "14")),
    },
}
tpl = opt_path("STRATA_CHAT_TEMPLATE")
if tpl:
    cfg["chat_template"] = tpl

out = f"{os.environ['STRATA_LOG_DIR']}/runtime-config.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY

echo "[herlive-start] Launching Strata (${STRATA_TIER}, ${STRATA_QUANT}, parallel=${STRATA_PARALLEL}, ctx=${STRATA_MAX_CONTEXT}, ${STRATA_HOST}:${STRATA_PORT})..."
exec "${STRATA_PYTHON}" "${STRATA_ROOT}/terminal/serve/server.py" \
  --engine strata \
  --config "${RUNTIME_CFG}" \
  --port "${STRATA_PORT}"
