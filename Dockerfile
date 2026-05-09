# syntax=docker/dockerfile:1.7

# DeepSeek-V4-Flash on RunPod (Serverless Load Balancer).
#
# Builds a single image containing:
#   - SGLang fork (KT-Kernel patched) installed from ktransformers/third_party
#   - kt-kernel C++ extension built with portable AVX512 + VBMI flags
#     (Skylake-X / Ice Lake / Cascade Lake / Zen 4 baseline; AMX disabled
#     because Sapphire Rapids isn't on RunPod yet)
#   - flashinfer 0.6.9 (overrides sglang-kt's 0.6.3 pin; MXFP4 MoE in
#     V4-Flash imports symbols added in 0.6.9)
#   - transformers 4.57.1 (5.x BREAKS the DeepSeekV4Config dataclass init)
#   - tilelang 0.1.8 (manual; not in sglang-kt's pyproject)
#   - Caddy 2.8.4 sidecar for the LB readiness shim
#
# Hardware target: 1x RTX 5090 (32GB, SM_120) primary, with H100/H200 (SM_90),
# B100/B200 (SM_100), 4090/L20/L40 (SM_89) all also valid. Ampere SM_80/86
# (A100/A6000) is NOT supported by V4-Flash's MXFP4 MoE path.

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ARG KT_REF=37db9a3b839ebfdff2da26d0b708865844ad218e
ARG TRANSFORMERS_VERSION=4.57.1
ARG FLASHINFER_VERSION=0.6.9
ARG TILELANG_VERSION=0.1.8
ARG CADDY_VERSION=2.8.4
ARG TARGETARCH=amd64

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

# --------------------------------------------------------------------------
# System deps
# --------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev python3-venv \
        curl ca-certificates git \
        build-essential cmake ninja-build pkg-config \
        libhwloc-dev libnuma-dev numactl \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/local/bin/python && \
    ln -sf /usr/bin/python3 /usr/local/bin/python3

# --------------------------------------------------------------------------
# Caddy (binary release; no compilation needed)
# --------------------------------------------------------------------------
RUN curl -fsSL "https://github.com/caddyserver/caddy/releases/download/v${CADDY_VERSION}/caddy_${CADDY_VERSION}_linux_${TARGETARCH}.tar.gz" \
        | tar -xz -C /usr/local/bin caddy \
    && chmod +x /usr/local/bin/caddy \
    && /usr/local/bin/caddy version

# --------------------------------------------------------------------------
# Python core: pin tooling, then install torch nightly-compatible wheels
# bundled with CUDA. We rely on the wheels that sglang-kt[all] resolves to
# rather than pinning torch ourselves.
# --------------------------------------------------------------------------
RUN python3 -m pip install --upgrade "pip>=24.0" "setuptools>=70" wheel packaging

# --------------------------------------------------------------------------
# Clone ktransformers (pinned commit) with submodules.
# --------------------------------------------------------------------------
ENV KT_HOME=/opt/ktransformers
RUN git clone --filter=blob:none https://github.com/kvcache-ai/ktransformers.git "$KT_HOME" \
    && git -C "$KT_HOME" checkout "$KT_REF" \
    && git -C "$KT_HOME" submodule update --init --recursive --depth 1

# --------------------------------------------------------------------------
# Install the SGLang fork (sglang-kt) shipped under third_party.
# This pulls torch, flashinfer 0.6.3, transformers 4.x etc.
# --------------------------------------------------------------------------
RUN python3 -m pip install "${KT_HOME}/third_party/sglang/python[all]"

# --------------------------------------------------------------------------
# Override flashinfer to 0.6.9 (V4-Flash MXFP4 MoE imports
# mxfp8_quantize / trtllm_fp4_block_scale_routed_moe added in 0.6.9).
# Both python and cubin packages MUST share the same version.
# --------------------------------------------------------------------------
RUN python3 -m pip install --upgrade \
        "flashinfer-python==${FLASHINFER_VERSION}" \
        "flashinfer-cubin==${FLASHINFER_VERSION}"

# --------------------------------------------------------------------------
# Pinned auxiliary deps.
# - transformers 4.57.1: 5.x crashes DeepSeekV4Config dataclass init.
# - tilelang 0.1.8: required by sglang-kt at runtime, not declared.
# - hf_transfer: turbo downloads.
# --------------------------------------------------------------------------
RUN python3 -m pip install \
        "transformers==${TRANSFORMERS_VERSION}" \
        "tilelang==${TILELANG_VERSION}" \
        "huggingface_hub" \
        "hf_transfer"

# --------------------------------------------------------------------------
# Build kt-kernel in --manual mode with portable AVX512 features.
# Default mode uses -march=native and would lock the binary to the
# build host's CPU. The flags below produce a binary that runs on
# Skylake-X / Ice Lake / Cascade Lake / Zen 4 (RunPod Secure Cloud hosts).
# AMX is disabled because Sapphire Rapids isn't on RunPod yet.
# VBMI is required for FP8 MoE.
# --------------------------------------------------------------------------
ENV CPUINFER_CPU_INSTRUCT=AVX512 \
    CPUINFER_ENABLE_AMX=OFF \
    CPUINFER_ENABLE_AVX512_VNNI=ON \
    CPUINFER_ENABLE_AVX512_BF16=ON \
    CPUINFER_ENABLE_AVX512_VBMI=ON \
    FLASHINFER_CUDA_ARCH_LIST=12.0a \
    TORCH_CUDA_ARCH_LIST=12.0+PTX

RUN python3 -m pip install -v "${KT_HOME}/kt-kernel"

# --------------------------------------------------------------------------
# Runtime layout: scripts, Caddyfile, dirs.
# --------------------------------------------------------------------------
RUN mkdir -p /etc/caddy /data/models /data/logs

COPY Caddyfile /etc/caddy/Caddyfile
COPY runpod-entrypoint.sh /usr/local/bin/runpod-entrypoint.sh
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/runpod-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# --------------------------------------------------------------------------
# Defaults the operator can override via the endpoint env editor or .env.
# Overrides are detected by docker-entrypoint.sh's "sentinel" comparison.
# --------------------------------------------------------------------------
ENV MODEL_DIR=/data/models \
    LOG_DIR=/data/logs \
    MODEL_REPO=deepseek-ai/DeepSeek-V4-Flash \
    PORT=30000 \
    PUBLIC_PORT=8000 \
    CONTEXT_LENGTH=16384 \
    KT_METHOD=MXFP4 \
    KT_NUM_GPU_EXPERTS=10 \
    KT_CPUINFER=60 \
    KT_THREADPOOL_COUNT=2 \
    KT_GPU_PREFILL_TOKEN_THRESHOLD=4096 \
    MEM_FRACTION_STATIC=0.85 \
    CHUNKED_PREFILL_SIZE=2048 \
    MAX_PREFILL_TOKENS=2048 \
    MAX_RUNNING_REQUESTS=2 \
    ATTENTION_BACKEND=flashinfer \
    WATCHDOG_TIMEOUT=1200 \
    MTP_ENABLED=0 \
    MTP_NUM_STEPS=3 \
    MTP_EAGLE_TOPK=1 \
    MTP_NUM_DRAFT_TOKENS=4 \
    MTP_MOE_BACKEND=auto \
    MODEL_DOWNLOAD=0 \
    SGLANG_DSV4_MODE=2604 \
    SGLANG_DSV4_2604_SUBMODE=2604B \
    HF_HUB_ENABLE_HF_TRANSFER=1

EXPOSE 8000 30000

ENTRYPOINT ["/usr/local/bin/runpod-entrypoint.sh"]
CMD ["serve"]
