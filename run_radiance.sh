#!/bin/bash
set -euo pipefail

# radiance server (C++ + HIP, AMD RDNA)
RADIANCE_DIR="radiance"
IMAGE_NAME="radiance:latest"
MODELS_DIR="/models/rad"

# --- Model selection menu ----------------------------------------------------
# Same mechanism as run_openflowlm.sh / run_llama_*.sh (see common.sh); each
# engine keeps its own CHOICES. Here the value is the .rad filename; MODEL_URLS
# maps that name to the HuggingFace download so it can be fetched on demand.
# Gemma-4-12B is hosted by the "keptn" org; the rest by StillDeadcode.
# This radiance build refuses block fp8 / MXFP4 / M2XFP4 / ParoQuant containers at startup
# (README, "Not served by this version"), so the menu lists only int8 and IQR-V4 (4-bit)
# containers. Ornith-1.5-35B-A3B is not listed: its fp8 container is refused and no int8
# container exists yet. Qwen3.6-35B-A3B is not listed either: its 35 GiB container
# outgrows one 32 GiB card and radiance documents no one-card config for it.
# Flash-Next's 113 GiB container does run on one 32 GiB card: its routed experts sit in a
# pinned host pool (placement: expert_tiered, MODEL_EXTRA below) and its n-gram table is
# read from the file, so the card holds the int8 trunk, the resident experts and the cache.
# Qwen4-35B-A3B (IQR-V4, 39.3 GiB) is served the same tiered way: its 16 GiB routed experts
# spill into a pinned host pool and its 19 GiB PLE n-gram table is read from the container
# file, leaving room on the 32 GiB card for the ~4 GiB trunk, vision and the int8 KV cache.
CHOICES=(
  "qwen3.8-27b|qwen3.8-27b-iq4r-l-v4.rad"
  "qwen3.8-flash-next|qwen3.8-next-flash-iqr-v4.rad"
  "minicpm5-2b|minicpm5-2b-iq8r.rad"
  "gemma4-12b|gemma4-12b-i8g.rad"
  "qwen4-35b-a3b|qwen4-35b-a3b-iqr-v4.rad"
)
MENU_TITLE="radiance model selection (runs on the AMD Radeon GPU via HIP):"
MODEL_DEFAULT_INDEX=1 # qwen3.8-27b (IQ4R-L, 4.9 bits)
# label -> download URL, keyed by .rad filename; add entries for extra models.
declare -A MODEL_URLS=(
  ["qwen3.8-27b-iq4r-l-v4.rad"]="https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4/resolve/main/qwen3.8-27b-iq4r-l-v4.rad"
  ["qwen3.8-next-flash-iqr-v4.rad"]="https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4/resolve/main/qwen3.8-next-flash-iqr-v4.rad"
  ["minicpm5-2b-iq8r.rad"]="https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r/resolve/main/minicpm5-2b-iq8r.rad"
  ["gemma4-12b-i8g.rad"]="https://huggingface.co/keptn/gemma4-12b-i8g/resolve/main/gemma4-12b-i8g.rad"
  ["qwen4-35b-a3b-iqr-v4.rad"]="https://huggingface.co/zihaomu/Qwen4-35B-A3B-Radiance-IQR-V4/resolve/main/qwen4-35b-a3b-iqr-v4.rad"
)
# Serve keys beyond the generic max-model-len / max-num-seqs / kv-cache-dtype trio,
# keyed by .rad filename. The Flash-Next values are radiance's one-card fleet config
# (radiance/deploy/compose/tp1.radiance.yaml, validated on a 32 GiB card). The
# RADIANCE_MAX_MODEL_LEN / MAX_NUM_SEQS env overrides still win over these defaults.
declare -A MODEL_MAX_MODEL_LEN=(
  ["qwen3.8-next-flash-iqr-v4.rad"]=200000
  # Qwen4-35B-A3B at 196608 (192k) tokens reserves a ~13 GiB int8 KV cache alongside the ~20 GiB
  # of weights on the 32 GiB card (override with RADIANCE_MAX_MODEL_LEN to go further).
  ["qwen4-35b-a3b-iqr-v4.rad"]=196608
)
declare -A MODEL_MAX_NUM_SEQS=(
  ["qwen3.8-next-flash-iqr-v4.rad"]=4
)
declare -A MODEL_EXTRA=(
  ["qwen3.8-next-flash-iqr-v4.rad"]="    placement: expert_tiered
    host-pool-mib: 43000
    prefix-cache-mib: 1024
    num-speculative-tokens: 3
    max-num-batched-tokens: 4096
    checkpoint-interval: 4096"
  # Qwen4-35B-A3B IQR-V4: the 39.3 GiB container does not fit one 32 GiB card, so the trunk and
  # vision stay resident while the routed experts tier into a pinned host pool and the 19 GiB PLE
  # n-gram table is read from the container file (ngram-placement: disk), not locked in RAM. The
  # native MTP block drafts (num-speculative-tokens: 3). checkpoint-slots: 0 keeps the engine from
  # pinning its auto 320 linear-attention slots (~19.8 GiB) on a model with no linear attention.
  ["qwen4-35b-a3b-iqr-v4.rad"]="    placement: expert_tiered
    host-pool-mib: 8192
    ngram-placement: disk
    num-speculative-tokens: 3
    checkpoint-slots: 0"
)
# Shared interactive menu mechanism (see common.sh); resolves MODEL_TAG from CHOICES.
. "$(dirname "$0")/common.sh"

# Preflight: only supported GPUs (radiance runs on both).
require_gpu gfx1152 gfx1201

# Per-engine build/run flags (defaults match radiance's one-card fleet,
# radiance/deploy/compose/tp1.radiance.yaml).
# GPU_TARGETS defaults to the detected GPU: building several families ships kernel plugins that
# register the same ops with different schemas, which the loader refuses at startup (duplicate
# registration). A library that serves none of the targets is not built at all.
GPU_TARGETS="${GPU_TARGETS:-$GPU_ARCH}"

select_model "$MODEL_DEFAULT_INDEX" "${1:-}" "${RADIANCE_MODEL:-}"
MODEL_NAME="$MODEL_TAG"

# Per-model serve defaults from the MODEL_* arrays above; the env overrides win.
# radiance's own default of 256 sequences cannot fit a 32 GiB card: the linear/conv state
# alone is ~290 MiB a sequence for qwen3.8-27b (74 GiB at 256) against a ~10.5 GiB
# vram_kv budget, so startup dies with "vram_kv does not fit its fixed costs". 1
# sequence (single user) keeps the fixed cost near 0.3 GiB; raise MAX_NUM_SEQS for
# concurrent requests (~290 MiB VRAM + ~1.5 GiB pinned host RAM each). Flash-Next takes
# the fleet's 4, its recurrent state per sequence being the same cost class.
MAX_MODEL_LEN="${RADIANCE_MAX_MODEL_LEN:-${MODEL_MAX_MODEL_LEN[$MODEL_NAME]:-262144}}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-${MODEL_MAX_NUM_SEQS[$MODEL_NAME]:-1}}"

# 1. Clone radiance if not present
if [ ! -d "$RADIANCE_DIR" ]; then
  echo "Cloning $RADIANCE_DIR ..."
  git clone https://codeberg.org/StillDeadcode/radiance.git "$RADIANCE_DIR"
fi

# 2. Build the image locally from the clone. The context is the working tree (the
#    repo's .dockerignore drops build/, .git, *.rad, so this is as clean as a
#    `git archive`); GPU_TARGETS selects the RDNA kernel families to compile.
#    --load puts the result in the local image store (tagged via -t).
#    TEST_EXCLUDE skips the host test suite: radiance's CI asserts RDNA defaults
#    that this hardware isn't, so every update adds a failing test; the build
#    only needs the host-tests marker, which an empty run still writes.
docker buildx build --progress=plain \
  --load \
  --build-arg GPU_TARGETS="$GPU_TARGETS" \
  --build-arg TEST_EXCLUDE=".*" \
  -t "$IMAGE_NAME" \
  "$RADIANCE_DIR"

# 3. Download the model if it is not present yet (fetch on demand via MODEL_URLS)
MODEL_DIR="$MODELS_DIR"
download_model "$MODEL_NAME"

# 4. Run the server (GPU passthrough + OpenAI-compatible API on $PORT)
PORT="${PORT:-${DEFAULT_PORT}}"
# radiance >= 2.0 serves from a YAML config file only; the old command-line flags are gone.
# The models entry name is the model id requests name (the container's name minus .rad);
# the file is mounted read-only into the container.
# In $MODELS_DIR, not $TMPDIR: the docker daemon must see the file, and only the
# directories this script mounts are guaranteed to be shared with it.
CONFIG_FILE="$(mktemp -p "$MODELS_DIR" ".radiance-config.XXXXXX")"
trap 'rm -f "$CONFIG_FILE"' EXIT
cat >"$CONFIG_FILE" <<EOF
server:
  host: 0.0.0.0
  port: ${PORT}
models:
  ${MODEL_NAME%.rad}:
    model: /models/${MODEL_NAME}
    max-model-len: ${MAX_MODEL_LEN}
    max-num-seqs: ${MAX_NUM_SEQS}
    # i8, not fp8: the qwen35 plugin serves an int8 K/V cache; fp8 (E4M3) is only the
    # latent cache of a few models (GLM-5.3), and radiance refuses it for the rest.
    kv-cache-dtype: ${RADIANCE_KV_CACHE_DTYPE:-i8}
${MODEL_EXTRA[$MODEL_NAME]:-}
EOF
stop_server radiance_server
require_free_port "$PORT"
docker run --rm --name radiance_server \
  --init \
  --ulimit memlock=-1:-1 \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" \
  --security-opt seccomp=unconfined \
  -v "$MODELS_DIR":/models:ro \
  -v "$CONFIG_FILE":/config.yaml:ro \
  -p "$PORT:$PORT" \
  "$IMAGE_NAME" \
  --config /config.yaml
echo "OpenAI-compatible API: http://127.0.0.1:${PORT}/v1"
