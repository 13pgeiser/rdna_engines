#!/bin/bash
set -euo pipefail

# FastFlowLM -- NPU (AMD Ryzen AI XDNA2) inference runtime.
#
# Unlike hipfire (HIP/GPU) and llama.cpp (Vulkan/GPU), FLM computes on the NPU
# (/dev/accel), not the GPU. This is a separate process, so it can run alongside
# the others on different ports -- but it is NOT concurrent GPU+NPU of the same
# model: the model runs on the NPU. See the AMD XDNA driver + AMD XRT stack docs.
#
# Flow (mirrors FastFlowLM/Dockerfile + the install flow; OpenFlowLM-Next is an
# open fork of FastFlowLM and factors the same steps differently):
#   1. Build the "builder" image (installs the XRT/Boost build stack, builds the
#      flm binary with the vendored prebuilt NPU engine libs).
#   2. Stage the install tree out of the builder and build the "runtime" image
#      from it (installs the flm binary + engine libs + model list + xclbins).
#   3. Pull the model into the data dir.
#   4. Serve the OpenAI-compatible API with the NPU passed through.

FLM_DIR="FastFlowLM"
IMAGE_BUILDER="fastflowlm:builder"
IMAGE_RUNTIME="fastflowlm:runtime"
SERVER_NAME="flm_server"

# Shared helpers (DEFAULT_PORT, select_model, preflights) -- sourced before the
# PORT default is read so `set -u` does not trip on the unset DEFAULT_PORT.
# shellcheck source=./common.sh
. "$(dirname "$0")/common.sh"

PORT="${PORT:-9932}"
NPU_CACHE="./npu-cache" # NPU runtime cache

# Models are FLM's own Q4NX format, pulled through the flm CLI into $FLM_MODEL_PATH
# (/root/.config/flm inside the runtime image; the catalog resolves the model
# files as $FLM_MODEL_PATH/models/<Name>).
DATA_DIR="/models/fastflowlm"

# --- Model selection menu ----------------------------------------------------
# Each choice is "label|flm-tag"; the tag is the "<family>:<size>" registry key
# the runtime model_list.json knows (e.g. qwen3.6-moe:35b-a3b). Most of the
# supported FastFlowLM models are listed; add entries for more.
CHOICES=(
  # flagship / reasoning
  "qwen3.6-35b-a3b|qwen3.6-moe:35b-a3b"
  "qwen4-35b-a3b|qwen4:35b-a3b"
  "qwen3.5-9b|qwen3.5:9b"
  "gpt-oss-20b|gpt-oss:20b"
  # gemma
  "gemma4-it-12b|gemma4-it:12b"
  # nemotron (reasoning / speculative)
  "nemotron3.5-bolt-dflash-e4b|nemotron3.5-bolt-dflash:e4b"
  "inkling-2-mini|inkling-2:mini"
)
MENU_TITLE="FastFlowLM model selection (runs on the AMD Ryzen AI XDNA2 NPU):"
MODEL_DEFAULT_INDEX=1 # qwen3.6-moe:35b-a3b
# Preflight: only supported GPUs (FastFlowLM runs on gfx1152 only).
require_gpu gfx1152

select_model "$MODEL_DEFAULT_INDEX" "${1:-}" "${FLM_MODEL:-}"
mkdir -p "$DATA_DIR"

# Context length per model tag: the model's max context (RoPE max, per the
# FastFlowLM docs), not the engine's low default_context_length (1k-32k).
declare -A MODEL_CTX=(
  ["qwen3.6-moe:35b-a3b"]=262144
  ["qwen4:35b-a3b"]=131072
  ["qwen3.5:9b"]=32768
  ["gpt-oss:20b"]=131072
  ["gemma4-it:12b"]=131072
  ["nemotron3.5-bolt-dflash:e4b"]=32768
  ["inkling-2:mini"]=65536
)

# Preflight: FLM needs the AMD XDNA NPU. Without it the run fails inside anyway.
require_accel_device

# 0. Clone FastFlowLM if not present (mirrors the hipfire / llama.cpp clones),
#    then initialise git submodules (third_party/tokenizers-cpp is needed to configure).
clone_repo "$FLM_DIR" "https://github.com/ROCm/FastFlowLM.git" --recurse-submodules
if [ -d "$FLM_DIR/.git" ]; then
  (cd "$FLM_DIR" && git submodule update --init --recursive >/dev/null 2>&1)
fi

# 1. Build the "builder" image (installs the XRT/Boost build stack and builds the
#    flm binary). Cached by docker across runs.
docker build --progress=plain --build-arg BASE_IMAGE=ubuntu:26.04 -t "$IMAGE_BUILDER" "$FLM_DIR"

# 2. Build the "runtime" image from the staged install tree. The builder image
#    compiles and installs into /opt/fastflowlm; stage that tree out of a builder
#    container and package it into a runtime image (flm binary + engine libs +
#    model list + xclbins).
#    First run is slow (compiler toolchain); cached afterwards via the marker.
if [ ! -f "$FLM_DIR/.flm-built" ] || [ "${FLM_REBUILD:-0}" = "1" ]; then
  # FLM_REBUILD=1 forces a clean rebuild. Delete any stale CMake build tree
  # first: it is often left owned by root from an earlier run, and the
  # unprivileged container builder user (uid 1001, matching the host user)
  # cannot write into root-owned files, which makes CMake fail with
  # "Permission denied". The 'src/' parent is host-owned, so plain rm clears
  # most of it; the leftover root-owned nested dirs fall back to sudo. The
  # rebuild then recreates src/build under uid 1001, which the container can
  # write to.
  if [ "${FLM_REBUILD:-0}" = "1" ]; then
    rm -rf "$FLM_DIR/src/build" 2>/dev/null || sudo rm -rf "$FLM_DIR/src/build"
  fi
  FLM_STAGE="flm_build_stage"
  FLM_BUILD_CTX="$(mktemp -d)"
  cat >"$FLM_BUILD_CTX/Dockerfile" <<'DOCKER'
FROM fastflowlm:builder
ENV FLM_MODEL_PATH=/root/.config/flm \
    NPU_CACHE_HOME=/root/.npu/cache
WORKDIR /opt/fastflowlm
COPY fastflowlm /opt/fastflowlm/
EXPOSE 52625
ENTRYPOINT ["/opt/fastflowlm/bin/flm"]
CMD ["serve", "--host", "0.0.0.0", "--port", "52625"]
DOCKER
  docker rm -f "$FLM_STAGE" >/dev/null 2>&1 || true
  # Create the NPU cache dir up front: docker would otherwise auto-create a
  # missing bind source root-owned, and the unprivileged builder user below
  # cannot write into it (EACCES).
  mkdir -p "$PWD/$NPU_CACHE"
  docker run --name "$FLM_STAGE" \
    --user root \
    -e CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)" \
    -e NPU_CACHE_HOME=/root/.npu/cache \
    -v "$PWD/$FLM_DIR:/src" \
    "$IMAGE_BUILDER" \
    bash -eu -c 'cmake -S /src/src -B /src/src/build --preset linux-default -DFLM_USE_HRX=OFF && cmake --build /src/src/build -j"$CMAKE_BUILD_PARALLEL_LEVEL" && cmake --install /src/src/build'
  docker cp "$FLM_STAGE:/opt/fastflowlm" "$FLM_BUILD_CTX"
  docker rm -f "$FLM_STAGE"
  docker build -t "$IMAGE_RUNTIME" "$FLM_BUILD_CTX"
  rm -rf "$FLM_BUILD_CTX"
  touch "$FLM_DIR/.flm-built"
else
  echo "FastFlowLM runtime image already built; skipping build (set FLM_REBUILD=1 to force)."
fi

# 3. Install the model into the shared data dir (idempotent; flm pull re-verifies).
#    Runs as root: FLM_MODEL_PATH (/root/.config/flm) and NPU_CACHE_HOME
#    (/root/.npu/cache) live under /root, whose mode-700 dirs are unreachable
#    for the builder image's unprivileged uid 1001.
docker rm -f flm_pull >/dev/null 2>&1 || true
docker run --rm --name flm_pull \
  --user root \
  -e FLM_MODEL_PATH=/root/.config/flm \
  -e NPU_CACHE_HOME=/root/.npu/cache \
  -v "$DATA_DIR":/root/.config/flm \
  "$IMAGE_RUNTIME" \
  pull "$MODEL_TAG"

# 4. Serve the OpenAI-compatible API on $PORT with the NPU passed through.
#    --ctx-len defaults to the model's max context; override with FLM_CTX_LEN.
CTX_LEN="${FLM_CTX_LEN:-${MODEL_CTX[$MODEL_TAG]:-32768}}"

# Engine-specific env for the shared serve_npu: the FLM config/model paths inside
# the runtime image. TRIM_MODEL_BASES=1 -> keep the served entry's base_model
# chain in the trimmed registry (FLM resolves the model through those entries).
# The trimmed registry is exposed at FLM_CONFIG_PATH so /v1/models lists only
# the served tag (FastFlowLM otherwise lists its whole catalog; FLM reads it via
# find_model_list). An explicit FLM_MODEL_LIST pointing at your own registry
# wins instead (see serve_npu in common.sh).
NPU_RUN_ENV=(
  -e FLM_MODEL_PATH=/root/.config/flm
)
TRIM_MODEL_BASES=1
serve_npu "$FLM_DIR" "FLM_CONFIG_PATH" "/flm-config/model_list.json" \
  "/root/.config/flm" ".flm-model-list" "$IMAGE_RUNTIME"
