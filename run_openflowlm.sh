#!/bin/bash
set -euo pipefail

# OpenFlowLM -- NPU (AMD Ryzen AI XDNA2) inference runtime.
#
# Unlike hipfire (HIP/GPU) and llama.cpp (Vulkan/GPU), OFLM computes on the NPU
# (/dev/accel), not the GPU. This is a separate process, so it can run alongside
# the others on different ports -- but it is NOT concurrent GPU+NPU of the same
# model: the model runs on the NPU. See the AMD XDNA driver + AMD XRT stack docs.
#
# Flow (mirrors OpenFlowLM-Next/build_in_docker.sh + Dockerfile + compose.yaml):
#   1. Build the "builder" image (installs XRT/Boost, builds the mlir-aie
#      toolchain, exports the NPU kernels) and package a .deb.
#   2. Build the "runtime" image from that .deb (installs the oflm binary +
#      libxrt-npu2 runtime).
#   3. Pull the model into the data dir.
#   4. Serve the OpenAI-compatible API with the NPU passed through.
#
# The builder image (step 1) compiles the mlir-aie/Peano toolchain and all NPU
# kernels; this is the expensive step (tens of minutes, first run only, cached
# by docker). The runtime image is quick.

OFLM_DIR="OpenFlowLM-Next"
IMAGE_RUNTIME="openflowlm:runtime"

OFLM_HF_OWNER="${OFLM_HF_OWNER:-Atomic-Germ}" # both Atomic-Germ/ and FastFlowLM/ host the model

# Shared helpers (DEFAULT_PORT, select_model, preflights) -- sourced before the
# PORT default is read so `set -u` does not trip on the unset DEFAULT_PORT.
. "$(dirname "$0")/common.sh"

PORT="${PORT:-9932}"
DEB_BUILT="$OFLM_DIR/.oflm-deb-built" # outside build/ so clean-build keeps it

# Models are OFLM's own Q4NX format (not GGUF), so they live in /models/openflowlm
# rather than /models/gguf. This is mounted at the runtime image's OFLM_MODEL_PATH
# (/root/.config/oflm), where the registry overlay + xclbin symlinks also live.
DATA_DIR="/models/openflowlm"
NPU_CACHE="./npu-cache" # NPU runtime cache

# Local GGUF models served via `oflm add` (GGUF-direct), not the pulled q4nx
# containers. Keyed by the serve tag; the value is the host path of the .gguf.
# The served tag is deliberately not in the shipped catalog, so the trimmed
# registry ships no models for it and the settings.json overlay (written by
# `oflm add`) supplies the served model -- the same path the ornith entry uses.
declare -A OFLM_GGUF=(
  ["gemma3-12b-it-gguf:12b"]="https://huggingface.co/ggml-org/gemma-3-12b-it-GGUF/resolve/main/gemma-3-12b-it-Q4_K_M.gguf?download=true"
)

# Base repo the tokenizer + config for a GGUF install come from, keyed by serve
# tag. Needed only when the GGUF's tokenizer is sentencepiece-style (no BPE
# merges to extract, so `oflm add` can't build tokenizer.json from the file
# itself) and the base repo is gated (Gemma 3): the launcher pulls the files
# with HF_TOKEN before `oflm add`.
declare -A OFLM_GGUF_BASE=(
  ["gemma3-12b-it-gguf:12b"]="google/gemma-3-12b-it"
)

# Temp dir that stages the GGUF (and, for gated sentencepiece models such as
# Gemma 3, its tokenizer/config from OFLM_GGUF_BASE) before `oflm add` (which
# installs from a directory of files, not a bare .gguf). Cleared on exit.
OFLM_GGUF_STAGE=""

# --- Model selection menu ----------------------------------------------------
# Each choice is "label|oflm-tag"; the tag is the registry key (family:size) the
# runtime model_list.json knows. ornith is shape-identical to qwen3.6-35b-a3b, so
# it installs at runtime with `oflm add`, which links the matching family kernels
# instead of shipping its own xclbins (see oflm-add README).
#
# Curated, not exhaustive: the shipped catalog lists ~33 families. This picks one
# per slot that suits Open WebUI (chat + vision upload) on the NPU's RAM, from a
# fast small model up to the flagship. Everything here is a real, in-catalog
# model -- add entries to expose more.
CHOICES=(
  # flagship (35B MoE, ~22GB)
  "qwen3.6-35b-a3b|qwen3.6-moe:35b-a3b"
  "ornith1.5-35b-a3b|ornith-1.5:35b-a3b"
  # large, strong reasoning (20-27B)
  "gpt-oss-20b|gpt-oss:20b"
  "qwen3.8-27b|qwen3.8:27b"
  # vision (Open WebUI image upload)
  "gemma4-it:12b|gemma4-it:12b"
  "qwen3.5:9b|qwen3.5:9b"
  # local GGUF (served via `oflm add`, see OFLM_GGUF) -- gemma3 ships a GGUF-direct
  # kernel build, so the Q4_K_M installs straight from the GGUF. The tokenizer is
  # sentencepiece-style, so the launcher pulls tokenizer.json/config from the gated
  # base repo (OFLM_GGUF_BASE, needs HF_TOKEN) -- see OFLM_GGUF_BASE.
  "gemma3-12b-it-gguf|gemma3-12b-it-gguf:12b"
  # mid / fast
  "qwen3:8b|qwen3:8b"
  "qwen3:1.7b|qwen3:1.7b"
)
MENU_TITLE="OpenFlowLM model selection (runs on the AMD Ryzen AI XDNA2 NPU):"
MODEL_DEFAULT_INDEX=1 # qwen3.6-35b-a3b
# Preflight: only supported GPUs (OpenFlowLM runs on gfx1152 only).
require_gpu gfx1152

select_model "$MODEL_DEFAULT_INDEX" "${1:-}" "${OFLM_MODEL:-}"
mkdir -p "$DATA_DIR"

# Context length per model tag: the model's max context (RoPE max, per the
# FastFlowLM docs), not the engine's low default_context_length. qwen3.6 /
# ornith run at 262144; gemma4 and gpt-oss cap at 131072. The rest are unknown
# RoPE maxes, so use the catalog's default_context_length as a safe floor;
# override any model with OFLM_CTX_LEN.
declare -A MODEL_CTX=(
  ["qwen3.6-moe:35b-a3b"]=262144
  ["ornith-1.5:35b-a3b"]=262144
  ["gemma4-it:12b"]=131072
  ["gpt-oss:20b"]=131072
  ["qwen3.8:27b"]=32768
  ["qwen3.5:9b"]=32768
  # gemma3 uses sliding attention for most layers; the NPU kernel is tuned for a
  # bounded full-attention KV cache, so 8192 is safe on NPU RAM -- the model
  # supports more via OFLM_CTX_LEN.
  ["gemma3-12b-it-gguf:12b"]=8192
  ["qwen3:8b"]=16384
  ["qwen3:1.7b"]=32768
)

# Preflight: OFLM needs the AMD XDNA NPU. Without it the run fails inside anyway.
require_accel_device

# 0. Clone OpenFlowLM-Next if not present (mirrors the hipfire / llama.cpp clones),
#    then initialise git submodules (third_party/tokenizers-cpp is needed to configure).
if [ ! -d "$OFLM_DIR" ]; then
  echo "Cloning $OFLM_DIR ..."
  git clone https://github.com/Atomic-Germ/OpenFlowLM-Next.git "$OFLM_DIR"
fi
if [ -d "$OFLM_DIR/.git" ]; then
  (cd "$OFLM_DIR" && git submodule update --init --recursive >/dev/null 2>&1)
fi

# 1. Build the builder image, export the kernels, and package the .deb.
#    Requires a clean build: a stale host build/CMakeCache.txt (left by a run
#    outside docker) points at the wrong source path and cmake aborts, so wipe
#    build/ first. (Requires the NPU at build time for the BERT embedding kernel
#    sets; the language-model kernels such as qwen36 are compile-only.)
#    build_in_docker.sh uses `docker run -it` (needs a TTY), so run this script
#    in the foreground; backgrounding it fails on that flag.
if [ ! -f "$DEB_BUILT" ] || [ "${OFLM_REBUILD:-0}" = "1" ]; then
  rm -rf "$OFLM_DIR/build"
  echo "Building builder image + packaging .deb (first run is slow: mlir-aie toolchain)..."
  (cd "$OFLM_DIR" && NPU_CACHE_HOME="$PWD/$NPU_CACHE" run_interactive ./build_in_docker.sh linux-package-deb)
  : >"$DEB_BUILT"
else
  echo "Builder image already packaged; skipping build (set OFLM_REBUILD=1 to force)."
fi

# 2. Build the runtime image from the packaged .deb.
docker build --target runtime -f "$OFLM_DIR/Dockerfile" -t "$IMAGE_RUNTIME" "$OFLM_DIR"

# 3. Install the model into the shared data dir (idempotent).
#    Official models download via the registry `pull`; ornith is shape-identical
#    to qwen3.6-35b-a3b, so `oflm add` links the matching family's kernels rather
#    than rebuilding them (see oflm-add README). `oflm add` exits non-zero when
#    the model is already installed, so only run it if the tag is not registered.
docker rm -f oflm_pull 2>/dev/null || true
if [[ "$MODEL_TAG" == ornith-* ]]; then
  if grep -qwF "$MODEL_TAG" < <(docker run --rm -v "$DATA_DIR":/root/.config/oflm openflowlm:runtime \
    list --filter installed 2>/dev/null); then
    echo "Model already installed: $MODEL_TAG"
  else
    docker run --rm --name oflm_pull \
      -e OFLM_HF_OWNER="$OFLM_HF_OWNER" \
      -v "$DATA_DIR":/root/.config/oflm \
      "$IMAGE_RUNTIME" \
      add "Atomic-Germ/Ornith-1.5-35B-A3B-NPU2" \
      --family qwen3.6-moe \
      --tag "$MODEL_TAG" \
      --xclbin-from Qwen3.6-35B-A3B-NPU2
  fi
elif [[ -n "${OFLM_GGUF[$MODEL_TAG]:-}" ]]; then
  # GGUF-direct: install the local/remote .gguf with `oflm add`, which links the
  # family's kernel set and writes the model entry to the settings.json overlay.
  # The served tag is not in the shipped catalog, so the trimmed registry ships
  # no models and the overlay supplies the served model (same as the ornith path
  # above). `oflm add` installs from a *directory* of model files -- a bare
  # .gguf path is read as a HuggingFace repo id -- so the GGUF is staged in an
  # empty dir and that dir is passed. The tokenizer/config come from the base
  # repo (OFLM_GGUF_BASE) when the GGUF can't yield a BPE tokenizer itself.
  GGUF_SRC="${OFLM_GGUF[$MODEL_TAG]}"
  OFLM_GGUF_STAGE="$(mktemp -d "$PWD/.oflm-gguf.XXXXXX")"
  trap 'rm -rf "$OFLM_GGUF_STAGE"' EXIT
  if grep -qF "$MODEL_TAG" < <(docker run --rm -v "$DATA_DIR":/root/.config/oflm openflowlm:runtime \
    list --filter installed 2>/dev/null); then
    echo "GGUF already installed: $MODEL_TAG"
  else
    # Fetch the GGUF into the stage dir: a URL is downloaded, a local path is
    # copied (-L) so it lands as a regular file, which is what `oflm add` needs
    # (its isdir() local-file gate does not follow a bare-file bind mount).
    if [[ "$GGUF_SRC" =~ ^https?:// ]]; then
      GGUF_BASE="$(basename "${GGUF_SRC%%\?*}")"
      echo "Downloading GGUF $GGUF_BASE ..."
      curl -fsSL -o "$OFLM_GGUF_STAGE/$GGUF_BASE" "$GGUF_SRC"
    else
      GGUF_BASE="$(basename "$GGUF_SRC")"
      [ -f "$GGUF_SRC" ] || die "GGUF '$GGUF_SRC' not found. Put it in $(dirname "$GGUF_SRC")."
      cp -L "$GGUF_SRC" "$OFLM_GGUF_STAGE/$GGUF_BASE"
    fi
    # Tokenizer + config: only needed when the GGUF's tokenizer is
    # sentencepiece-style (no BPE merges) and the base repo is gated (Gemma 3).
    # Pull them with HF_TOKEN into the stage dir; `oflm add` copies them from
    # there. Without HF_TOKEN the gated repo is unreachable.
    if [[ -n "${OFLM_GGUF_BASE[$MODEL_TAG]:-}" ]]; then
      if [[ -z "${HF_TOKEN:-}" ]]; then
        die "GGUF '$MODEL_TAG' needs its tokenizer from the gated repo '${OFLM_GGUF_BASE[$MODEL_TAG]}'; set HF_TOKEN (accept the model's HF license first)."
      fi
      BASE="${OFLM_GGUF_BASE[$MODEL_TAG]}"
      for f in config.json tokenizer.json tokenizer_config.json; do
        echo "Fetching $f from $BASE ..."
        curl -fsSL -H "Authorization: Bearer $HF_TOKEN" \
          -o "$OFLM_GGUF_STAGE/$f" \
          "https://huggingface.co/$BASE/resolve/main/$f" ||
          die "failed to fetch $f from $BASE (check HF_TOKEN)."
      done
    fi
    echo "Installing GGUF $GGUF_BASE via oflm add (GGUF-direct)..."
    docker run --rm --name oflm_pull \
      -e OFLM_HF_OWNER="$OFLM_HF_OWNER" \
      -e HF_TOKEN="$HF_TOKEN" \
      -v "$DATA_DIR":/root/.config/oflm \
      -v "$OFLM_GGUF_STAGE":/oflm-stage \
      "$IMAGE_RUNTIME" \
      add "/oflm-stage" \
      --family gemma3 \
      --xclbin-from Gemma3-12B-NPU2 \
      --tag "$MODEL_TAG"
  fi
else
  docker run --rm --name oflm_pull \
    -e OFLM_HF_OWNER="$OFLM_HF_OWNER" \
    -v "$DATA_DIR":/root/.config/oflm \
    "$IMAGE_RUNTIME" \
    pull "$MODEL_TAG"
fi

# 4. Serve the OpenAI-compatible API on $PORT with the NPU passed through.
#    --ctx-len defaults to the model's max context; override with OFLM_CTX_LEN.
CTX_LEN="${OFLM_CTX_LEN:-${MODEL_CTX[$MODEL_TAG]:-32768}}"
stop_server oflm_server
require_free_port "$PORT"

# Expose only the served tag to /v1/models so Open WebUI shows just that one
# (OpenFlowLM otherwise lists its whole registry -- hence the huge dropdown).
# OFLM reads the registry from OFLM_CONFIG_PATH (utils.cpp find_shipped_registry)
# -- the same whole-registry override FastFlowLM uses with FLM_CONFIG_PATH. Build
# a trimmed registry for $MODEL_TAG, keeping the shipped top-level keys (defaults,
# hf_owner, ...) and dropping every other family. A `oflm add` overlay tag (ornith,
# or a local GGUF via OFLM_GGUF) is absent from the shipped catalog, so its trimmed
# registry ships no models and the user settings.json overlay supplies the served
# model instead.
if [ -n "${OFLM_MODEL_LIST:-}" ]; then
  TRIMMED_MODEL_LIST="${OFLM_MODEL_LIST}"
  [ -f "$TRIMMED_MODEL_LIST" ] || die "OFLM_MODEL_LIST '$TRIMMED_MODEL_LIST' not found."
else
  TRIMMED_MODEL_LIST="$(mktemp "$PWD/.oflm-model-list.XXXXXX")"
  python3 - "$TRIMMED_MODEL_LIST" "$MODEL_TAG" "$OFLM_DIR/src/model_list.json" "$OFLM_HF_OWNER" <<'PY'
import json, sys
out_path, tag, catalog_path, hf_owner = sys.argv[1:5]
with open(catalog_path) as f:
    catalog = json.load(f)
models = {}
family, _, size = tag.partition(":")
subset = catalog.get("models", {}).get(family)
if subset and size in subset:
    models[family] = {size: subset[size]}
# overlay tag (e.g. ornith) -> empty shipped registry; the overlay provides it
trimmed = {**catalog, "models": models, "hf_owner": hf_owner}
with open(out_path, "w") as f:
    json.dump(trimmed, f, indent=1)
PY
  trap 'rm -f "$TRIMMED_MODEL_LIST"; rm -rf "${OFLM_GGUF_STAGE:-}"' EXIT
fi
echo "Serving $MODEL_TAG; /v1/models exposes only it (Open WebUI shows one model)."

docker run --rm --name oflm_server --init \
  --cap-add=IPC_LOCK \
  --ulimit memlock=-1:-1 \
  --device /dev/accel/accel0 \
  --security-opt seccomp=unconfined \
  -e OFLM_HF_OWNER="$OFLM_HF_OWNER" \
  -e OFLM_CONFIG_PATH="/oflm-config/model_list.json" \
  -v "$DATA_DIR":/root/.config/oflm \
  -v "$PWD/$NPU_CACHE":/root/.npu/cache \
  -v "${TRIMMED_MODEL_LIST}:/oflm-config/model_list.json:ro" \
  -p "$PORT:$PORT" \
  "$IMAGE_RUNTIME" \
  serve "$MODEL_TAG" --host 0.0.0.0 --port "$PORT" --ctx-len "$CTX_LEN"
echo "OpenAI-compatible API: http://127.0.0.1:${PORT}/v1"
