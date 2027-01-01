# Multi-stage CUDA image for Strata (HerLive Edition) with Live Responses Extension v1.
#
# Follows upstream Strata's portable slim packaging pattern:
#   - Compiles with -DSTRATA_PORTABLE=ON (AVX2 baseline) so images built on AVX-512 CI runners
#     never crash with SIGILL on AVX2-only CPUs.
#   - Appends a virtual PTX arch (120-virtual / 90-virtual) for forward GPU compatibility.
#   - Runtime stage uses slim ubuntu:24.04 + tini + only the exact CUDA libs linked by strata
#     (libcudart, libcublas, libcublasLt), cutting compressed image size from ~2.5 GB to ~0.9 GB.
#
# Build CUDA 13 (sm_80..sm_120 including RTX 5090 / PRO Blackwell; NVIDIA driver >= 580):
#   docker build -f deploy/herlive/Dockerfile -t strata-herlive:cuda13 .
#
# Build CUDA 12 (sm_80..sm_90 on older NVIDIA drivers 575..579):
#   docker build -f deploy/herlive/Dockerfile \
#     --build-arg CUDA_DEVEL_IMAGE=nvidia/cuda:12.8.2-devel-ubuntu24.04 \
#     --build-arg CUDA_ARCHS="80-real;86-real;89-real;90-real;90-virtual" \
#     --build-arg VIT_ARCHS="75-real;80-real;86-real;89-real;90-real;90-virtual" \
#     -t strata-herlive:cuda12 .

ARG CUDA_DEVEL_IMAGE=nvidia/cuda:13.0.3-devel-ubuntu24.04
ARG RUNTIME_BASE=ubuntu:24.04

FROM ${CUDA_DEVEL_IMAGE} AS builder

ARG CUDA_ARCHS="80-real;86-real;89-real;90-real;120-real;120a-real;120-virtual"
ARG VIT_ARCHS="75-real;80-real;86-real;89-real;90-real;120-real;120-virtual"
ARG BUILD_JOBS=4

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      git \
      libatomic1 \
      libgomp1 \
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
      -DSTRATA_PORTABLE=ON \
      -DSTRATA_Q6K_EXPERTS=ON \
      -DSTRATA_GEOMETRY=q4_lite \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
    && cmake --build /opt/Strata/build-cuda --target strata -j "${BUILD_JOBS}"

RUN cmake -S /opt/Strata/terminal/tools/vision -B /opt/Strata/build-vision-cuda -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_VISION_CUDA=ON \
      -DSTRATA_PORTABLE=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${VIT_ARCHS}" \
    && cmake --build /opt/Strata/build-vision-cuda --target strata-vision -j "${BUILD_JOBS}"

# Collect only the exact CUDA runtime shared libraries linked by strata & strata-vision.
RUN mkdir -p /opt/cuda-libs \
    && for bin in /opt/Strata/build-cuda/strata /opt/Strata/build-vision-cuda/bin/strata-vision; do \
         ldd "$bin" | awk '/=> \/usr\/local\/cuda/ {print $3}' | while read -r lib; do \
           cp -Lv "$lib" /opt/cuda-libs/; \
         done; \
       done \
    && ls -lh /opt/cuda-libs/


FROM ${RUNTIME_BASE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    STRATA_IN_DOCKER=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_LIB_DIR=/opt/Strata/lib \
    LD_LIBRARY_PATH=/opt/Strata/lib \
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
      libatomic1 \
      libgomp1 \
      libnuma1 \
      python3 \
      python3-venv \
      tini \
      zlib1g \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/*

WORKDIR /opt/Strata

COPY --from=builder /opt/cuda-libs/ /opt/Strata/lib/
COPY --from=builder /opt/Strata/build-cuda/strata /opt/Strata/build-cuda/strata
COPY --from=builder /opt/Strata/build-vision-cuda/bin/strata-vision /opt/Strata/build-vision-cuda/bin/strata-vision
COPY terminal /opt/Strata/terminal
COPY --from=builder /opt/Strata/terminal/.venv /opt/Strata/terminal/.venv
COPY deploy/herlive /opt/Strata/deploy/herlive

# Strip build-only cmake/ninja from runtime venv and verify every shared lib resolves cleanly.
RUN /opt/Strata/terminal/.venv/bin/pip uninstall -y cmake ninja >/dev/null 2>&1 || true \
    && chmod 0755 /opt/Strata/deploy/herlive/*.sh \
    && ln -sf /opt/Strata/deploy/herlive/prepare_qwen4.sh /usr/local/bin/herlive-prepare \
    && ln -sf /opt/Strata/deploy/herlive/start_qwen4.sh /usr/local/bin/herlive-start \
    && mkdir -p /data/models /var/log/strata \
    && for bin in /opt/Strata/build-cuda/strata /opt/Strata/build-vision-cuda/bin/strata-vision; do \
         miss="$(LD_LIBRARY_PATH=/opt/Strata/lib ldd "$bin" | grep 'not found' | grep -v -E 'libcuda\.so|libnvidia' || true)"; \
         if [ -n "$miss" ]; then echo "MISSING LIBS for $bin: $miss" >&2; exit 1; fi; \
       done

VOLUME ["/data/models"]
EXPOSE 8080
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD curl -sf ${STRATA_API_KEY:+-H "Authorization: Bearer ${STRATA_API_KEY}"} "http://127.0.0.1:${STRATA_PORT}/health" || exit 1

ENTRYPOINT ["/usr/bin/tini", "--", "/opt/Strata/deploy/herlive/entrypoint.sh"]
CMD ["serve"]
