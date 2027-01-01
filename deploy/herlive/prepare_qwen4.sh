#!/usr/bin/env bash
# Download and preprocess unsloth/Qwen4-35B-A3B-GGUF for Strata (HerLive Edition).
#
# Usage:
#   STRATA_QUANT=UD-Q4_K_XL STRATA_MODEL_DIR=/data/models/qwen4-ud-q4-k-xl ./deploy/herlive/prepare_qwen4.sh
#   STRATA_QUANT=UD-IQ4_XS  STRATA_MODEL_DIR=/data/models/qwen4-ud-iq4-xs  ./deploy/herlive/prepare_qwen4.sh
#   STRATA_QUANT=auto                                                      ./deploy/herlive/prepare_qwen4.sh
#
# Optional env vars:
#   HF_ENDPOINT=https://hf-mirror.com        # Mirror for mainland China
#   STRATA_DOWNLOAD_SOURCE=hf|modelscope     # Default: hf (use modelscope if hf-mirror is throttled)
#   STRATA_DELETE_SHARD1=1                   # Delete 20-25 GB shard1 after split + MTP extraction
#   STRATA_STAGE_DIR=/dev/shm/strata-dl      # Optional temporary dir for shard1 on tight 50 GB disks

set -euo pipefail

STRATA_ROOT="${STRATA_ROOT:-/opt/Strata}"
STRATA_PYTHON="${STRATA_PYTHON:-${STRATA_ROOT}/terminal/.venv/bin/python}"
HF_BIN="${HF_BIN:-${STRATA_ROOT}/terminal/.venv/bin/hf}"
STRATA_QUANT="${STRATA_QUANT:-auto}"
STRATA_DOWNLOAD_SOURCE="${STRATA_DOWNLOAD_SOURCE:-hf}"
STRATA_DELETE_SHARD1="${STRATA_DELETE_SHARD1:-0}"
STRATA_STAGE_DIR="${STRATA_STAGE_DIR:-}"
HF_REPO="${STRATA_HF_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"

if [ "${STRATA_QUANT}" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    vram_mib="$(nvidia-smi --id="${STRATA_GPU_ID:-0}" --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
    if [ -n "${vram_mib}" ] && [ "${vram_mib}" -ge 29696 ]; then
      STRATA_QUANT="UD-Q4_K_XL"
    elif [ -n "${vram_mib}" ] && [ "${vram_mib}" -ge 22000 ]; then
      STRATA_QUANT="UD-IQ4_XS"
    else
      echo "[herlive-prepare] ERROR: detected ${vram_mib:-unknown} MiB VRAM (< 24 GB). Set STRATA_QUANT=UD-IQ4_XS explicitly only if experimenting on 16 GB with >= 48 GB host RAM." >&2
      exit 1
    fi
    echo "[herlive-prepare] Auto-selected STRATA_QUANT=${STRATA_QUANT} for ${vram_mib} MiB VRAM."
  else
    echo "[herlive-prepare] ERROR: STRATA_QUANT=auto requires nvidia-smi. Pass STRATA_QUANT=UD-Q4_K_XL or UD-IQ4_XS." >&2
    exit 1
  fi
fi

case "${STRATA_QUANT}" in
  UD-Q4_K_XL|UD-IQ4_XS|UD-Q5_K_XL) ;;
  *)
    echo "[herlive-prepare] ERROR: unsupported STRATA_QUANT=${STRATA_QUANT} (expected UD-Q4_K_XL, UD-IQ4_XS, or UD-Q5_K_XL)." >&2
    exit 1
    ;;
esac

QUANT_LOWER="$(printf '%s' "${STRATA_QUANT}" | tr '[:upper:]' '[:lower:]')"
STRATA_MODEL_DIR="${STRATA_MODEL_DIR:-/data/models/qwen4-${QUANT_LOWER}}"
mkdir -p "${STRATA_MODEL_DIR}"

SHARD1_REL="${STRATA_QUANT}/Qwen4-35B-A3B-${STRATA_QUANT}-00001-of-00002.gguf"
SHARD2_REL="${STRATA_QUANT}/Qwen4-35B-A3B-${STRATA_QUANT}-00002-of-00002.gguf"
MMPROJ_REL="mmproj-BF16.gguf"

SHARD1_BASE="${STRATA_STAGE_DIR:-${STRATA_MODEL_DIR}}"
mkdir -p "${SHARD1_BASE}"

download_file_modelscope() {
  local rel="$1"
  local dest="$2"
  mkdir -p "$(dirname "${dest}")"
  if [ -s "${dest}" ]; then
    echo "[herlive-prepare] Exists: ${dest}"
    return 0
  fi
  local url="https://modelscope.cn/api/v1/models/${HF_REPO}/repo?Revision=master&FilePath=${rel}"
  echo "[herlive-prepare] Downloading (ModelScope) ${rel} -> ${dest}"
  curl -fL --retry 5 --retry-delay 3 -C - -o "${dest}.part" "${url}"
  mv "${dest}.part" "${dest}"
}

if [ "${STRATA_DOWNLOAD_SOURCE}" = "modelscope" ]; then
  download_file_modelscope "${SHARD2_REL}" "${STRATA_MODEL_DIR}/${SHARD2_REL}"
  download_file_modelscope "${MMPROJ_REL}" "${STRATA_MODEL_DIR}/${MMPROJ_REL}"
  if [ ! -s "${STRATA_MODEL_DIR}/Qwen4-35B-A3B-${STRATA_QUANT}-trunk40.gguf" ] || [ ! -s "${STRATA_MODEL_DIR}/mtp-rt/experts.txt" ]; then
    download_file_modelscope "${SHARD1_REL}" "${SHARD1_BASE}/${SHARD1_REL}"
  fi
else
  echo "[herlive-prepare] Downloading shard2 + mmproj from ${HF_REPO} (HF_ENDPOINT=${HF_ENDPOINT:-default})..."
  "${HF_BIN}" download "${HF_REPO}" "${SHARD2_REL}" "${MMPROJ_REL}" --local-dir "${STRATA_MODEL_DIR}"
  if [ ! -s "${STRATA_MODEL_DIR}/Qwen4-35B-A3B-${STRATA_QUANT}-trunk40.gguf" ] || [ ! -s "${STRATA_MODEL_DIR}/mtp-rt/experts.txt" ]; then
    echo "[herlive-prepare] Downloading shard1 to ${SHARD1_BASE}..."
    "${HF_BIN}" download "${HF_REPO}" "${SHARD1_REL}" --local-dir "${SHARD1_BASE}"
  fi
fi

SHARD1="${SHARD1_BASE}/${SHARD1_REL}"
TRUNK="${STRATA_MODEL_DIR}/Qwen4-35B-A3B-${STRATA_QUANT}-trunk40.gguf"
PACK_DIR="${STRATA_MODEL_DIR}/pack"
MTP_DIR="${STRATA_MODEL_DIR}/mtp-rt"

if [ ! -s "${TRUNK}" ]; then
  echo "[herlive-prepare] Step 1/3: splitting 40-layer trunk -> ${TRUNK}"
  "${STRATA_PYTHON}" "${STRATA_ROOT}/terminal/tools/qwen4_split_gguf.py" \
    --in "${SHARD1}" \
    --out "${TRUNK}"
fi

if [ ! -s "${MTP_DIR}/experts.txt" ]; then
  echo "[herlive-prepare] Step 2/3: extracting native Q5_K/Q5_K MTP -> ${MTP_DIR}"
  "${STRATA_PYTHON}" "${STRATA_ROOT}/terminal/tools/qwen4_mtp_rt.py" \
    --gguf "${SHARD1}" \
    --out "${MTP_DIR}" \
    --experts native
fi

if [ "${STRATA_DELETE_SHARD1}" = "1" ] && [ -f "${SHARD1}" ]; then
  echo "[herlive-prepare] Removing shard1 (${SHARD1}) to reclaim disk space..."
  rm -f "${SHARD1}"
fi

if [ ! -s "${PACK_DIR}/index.txt" ]; then
  echo "[herlive-prepare] Step 3/3: building pack + tokenizer -> ${PACK_DIR}"
  "${STRATA_PYTHON}" "${STRATA_ROOT}/terminal/tools/iq_pack.py" \
    "${TRUNK}" \
    --out "${PACK_DIR}" \
    --compat-bf16
fi

echo "[herlive-prepare] Done! Ready in ${STRATA_MODEL_DIR} (STRATA_QUANT=${STRATA_QUANT})."
du -sh "${STRATA_MODEL_DIR}"/* 2>/dev/null || true
