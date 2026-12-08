#!/bin/bash
set -euo pipefail

# llama.cpp ROCm server launcher
LLAMA_CPP_DIR="llama.cpp"

# Shared helpers + the (backend-agnostic) model menu (see common.sh);
# select_llama_model sets the menu globals and resolves MODEL_TAG.
. "$(dirname "$0")/common.sh"

# Preflight: only supported GPUs (ROCm runs on both).
require_gpu gfx1152 gfx1201

# Per-backend build/run inputs consumed by the common.sh helpers.
DOCKERFILE="$LLAMA_CPP_DIR/.devops/rocm.Dockerfile"
IMAGE_NAME="local/llama.cpp:server-rocm"
MODEL_DIR="/models/gguf"
SERVER_NAME="llama-rocm-server"
# ROCm needs both nodes: /dev/dri (KMD, what rocm-smi lists) and /dev/kfd, the
# HSA compute queue. With only /dev/dri the backend finds no agent and logs
# "ggml_cuda_init: failed to initialize ROCm: no ROCm-capable device is
# detected", then silently serves from the CPU. Same flag set as hipfire and
# radiance; no --group-add needed, docker creates the container's root user with
# the host user's supplementary groups (video/render) by default.
EXTRA_RUN_ARGS=(
  --device /dev/kfd
  --device /dev/dri
  --security-opt seccomp=unconfined
)

select_llama_model ROCm "${1:-}"
MODEL_NAME="$MODEL_TAG"
MODEL_PATH="$MODEL_DIR/$MODEL_NAME"

deploy_llama
