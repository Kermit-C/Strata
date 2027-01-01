# Multi-stage CUDA image for Strata (HerLive Edition) with Live Responses Extension v1.
#
# Build CUDA 13 (all sm_80..sm_120 GPUs including RTX 5090 / PRO Blackwell):
#   docker build -f deploy/herlive/Dockerfile -t strata-herlive:cuda13 .
#
# Build CUDA 12 (sm_80..sm_90 GPUs on CUDA 12.x hosts: RTX 3090/4090, L40S, A100, H100):
#   docker build -f deploy/herlive/Dockerfile \
#     --build-arg CUDA_DEVEL_IMAGE=nvidia/cuda:12.8.2-devel-ubuntu24.04 \
#     --build-arg CUDA_RUNTIME_IMAGE=nvidia/cuda:12.8.2-runtime-ubuntu24.04 \
#     --build-arg CUDA_ARCHS="80-real;86-real;89-real;90-real" \
#     --build-arg VIT_ARCHS="75-real;80-real;86-real;89-real;90-real" \
#     -t strata-herlive:cuda12 .

ARG CUDA_DEVEL_IMAGE=nvidia/cuda:13.2.1-devel-ubuntu24.04
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:13.2.1-runtime-ubuntu24.04

FROM ${CUDA_DEVEL_IMAGE} AS builder

ARG CUDA_ARCHS="80-real;86-real;89-real;90-real;120-real;120a-real"
ARG VIT_ARCHS="75-real;80-real;86-real;89-real;90-real;120-real"
ARG BUILD_JOBS=4

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      git \
      python3 \
      python3-pip \
      python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/Strata
COPY terminal/requirements.txt terminal/requirements-build.txt ./terminal/
RUN python3 -m venv /opt/Strata/terminal/.venv \
    && /opt/Strata/terminal/.venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/Strata/terminal/.venv/bin/pip install --no-cache-dir \
         -r /opt/Strata/terminal/requirements.txt \
         -r /opt/Strata/terminal/requirements-build.txt \
         huggingface_hub

COPY engine ./engine
COPY terminal/tools/vision ./terminal/tools/vision

ENV PATH="/usr/local/cuda/bin:/opt/Strata/terminal/.venv/bin:${PATH}"

RUN cmake -S /opt/Strata/engine -B /opt/Strata/build-cuda -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_GEOMETRY=q4_lite \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
    && cmake --build /opt/Strata/build-cuda --target strata -j "${BUILD_JOBS}"

RUN cmake -S /opt/Strata/terminal/tools/vision -B /opt/Strata/build-vision-cuda -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_VISION_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${VIT_ARCHS}" \
    && cmake --build /opt/Strata/build-vision-cuda --target strata-vision -j "${BUILD_JOBS}"


FROM ${CUDA_RUNTIME_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    STRATA_ROOT=/opt/Strata \
    STRATA_PYTHON=/opt/Strata/terminal/.venv/bin/python \
    STRATA_ENGINE_BIN=/opt/Strata/build-cuda/strata \
    STRATA_VISION_BIN=/opt/Strata/build-vision-cuda/bin/strata-vision \
    STRATA_HOST=0.0.0.0 \
    STRATA_PORT=8080 \
    STRATA_LOG_DIR=/var/log/strata

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      python3 \
      python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/Strata

COPY --from=builder /opt/Strata/build-cuda/strata /opt/Strata/build-cuda/strata
COPY --from=builder /opt/Strata/build-vision-cuda/bin/strata-vision /opt/Strata/build-vision-cuda/bin/strata-vision
COPY terminal /opt/Strata/terminal
COPY --from=builder /opt/Strata/terminal/.venv /opt/Strata/terminal/.venv
COPY deploy/herlive /opt/Strata/deploy/herlive

# Keep runtime venv clean without build-only cmake/ninja packages.
RUN /opt/Strata/terminal/.venv/bin/pip uninstall -y cmake ninja >/dev/null 2>&1 || true \
    && chmod +x /opt/Strata/deploy/herlive/*.sh \
    && ln -sf /opt/Strata/deploy/herlive/prepare_qwen4.sh /usr/local/bin/herlive-prepare \
    && ln -sf /opt/Strata/deploy/herlive/start_qwen4.sh /usr/local/bin/herlive-start \
    && mkdir -p /data/models /var/log/strata

VOLUME ["/data/models"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD curl -sf ${STRATA_API_KEY:+-H "Authorization: Bearer ${STRATA_API_KEY}"} "http://127.0.0.1:${STRATA_PORT}/health" || exit 1

ENTRYPOINT ["/opt/Strata/deploy/herlive/entrypoint.sh"]
CMD ["serve"]
