# Strata (HerLive Edition) — Container & One-Command Deployment

This directory packages **Strata (`release/herlive`)** with SM-aware auto-optimization (`STRATA_AUTO_OPT=1`, `STRATA_VISION_FAST=1`) and native **Live Responses Extension v1** (`GET /v1/capabilities`, `prompt_cache`, `kv_compression`, gzip).

## Prebuilt Images (GHCR)

| Tag | CUDA Toolchain | Supported NVIDIA Architectures |
| --- | --- | --- |
| `ghcr.io/kermit-c/strata-herlive:cuda13` (`:latest`) | CUDA 13.2 | `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120` (A100, 3090, 4090, L40S, H100, **5090 / PRO Blackwell**) |
| `ghcr.io/kermit-c/strata-herlive:cuda12` | CUDA 12.8 | `sm_80`, `sm_86`, `sm_89`, `sm_90` (hosts on older NVIDIA drivers / CUDA 12.x) |

## Quick Start (Docker)

```bash
# 1. Download & preprocess weights once into host /data/models (auto-picks UD-Q4_K_XL on >=32GB, UD-IQ4_XS on 24GB)
#    In mainland China, add: -e HF_ENDPOINT=https://hf-mirror.com  (or -e STRATA_DOWNLOAD_SOURCE=modelscope)
docker run --rm --gpus '"device=0"' \
  -v /data/models:/data/models \
  -e STRATA_DELETE_SHARD1=1 \
  ghcr.io/kermit-c/strata-herlive:cuda13 prepare

# 2. Run the Live Responses v1 server (--shm-size=2g is REQUIRED for STRATA_VISION_SHM=1)
docker run -d --name strata-herlive --restart unless-stopped \
  --gpus '"device=0"' \
  --shm-size=2g \
  -p 127.0.0.1:8080:8080 \
  -v /data/models:/data/models \
  -e STRATA_API_KEY="$(openssl rand -hex 24)" \
  ghcr.io/kermit-c/strata-herlive:cuda13 serve
```

## Quick Start (Bare Metal / Cloud GPU Container)

After building `strata` (`-DSTRATA_ENABLE_CUDA=ON`) and `strata-vision` (`-DSTRATA_VISION_CUDA=ON`):

```bash
# 1. Download & preprocess (auto-selects tier from nvidia-smi)
STRATA_DELETE_SHARD1=1 ./deploy/herlive/prepare_qwen4.sh

# 2. Launch with universal SM auto-opt defaults
STRATA_API_KEY="$(openssl rand -hex 24)" ./deploy/herlive/start_qwen4.sh
```

## Optional China Mirror Dual-Push (Aliyun ACR Personal Edition)

The GitHub Actions workflow (`.github/workflows/herlive-docker.yml`) pushes to GHCR automatically using `GITHUB_TOKEN`. To mirror builds automatically to a free Aliyun ACR Personal Edition repository as well, add three repository secrets:

- `ALIYUN_ACR_IMAGE` (e.g. `crpi-xxxx.cn-hangzhou.personal.cr.aliyuncs.com/<namespace>/strata-herlive`)
- `ALIYUN_ACR_USERNAME`
- `ALIYUN_ACR_PASSWORD`
