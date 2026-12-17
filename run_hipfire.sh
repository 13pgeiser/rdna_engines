#!/bin/bash
set -euo pipefail

HIPFIRE_DIR="hipfire"

# --- Model selection menu ----------------------------------------------------
# Same mechanism as run_openflowlm.sh / run_llama_*.sh (see common.sh); each
# engine keeps its own CHOICES. The value after the | is the hipfire model tag
# passed to `hipfire serve`.
CHOICES=(
  "qwen3.8:27b-mq4-xts|qwen3.8:27b-mq4-xts"
  "qwen3.6:35b-a3b|qwen3.6:35b-a3b"
  "ornith-1.5:35b-a3b|ornith-1.5:35b-a3b"
  "qwen4:35b-a3b-mq4-xts|qwen4:35b-a3b-mq4-xts"
)
MENU_TITLE="hipfire model selection (runs on the AMD Radeon GPU via ROCm):"
MODEL_DEFAULT_INDEX=1 # qwen3.8:27b-mq4-xts
# Shared interactive menu mechanism (see common.sh); resolves MODEL_TAG from CHOICES.
. "$(dirname "$0")/common.sh"

# Preflight: only supported GPUs (hipfire runs on both).
require_gpu gfx1152 gfx1201

# Per-engine inputs.
DOCKERFILE="$HIPFIRE_DIR/Containerfile"
IMAGE_NAME="local/hipfire:full"
MODELS_DIR="/models/hipfire"
SERVER_NAME="hipfire_server"
PORT="${PORT:-${DEFAULT_PORT}}" # same as llama.cpp -- run alone on it

# gfx1152 (Strix APU) resolves its KV cache to BF16 by default -- 2x the
# bandwidth cost of q8, and the tax compounds every decode step on a
# memory-bandwidth-bound APU. Default it to q8 there; gfx1201 keeps fp8.
# An explicit HIPFIRE_KV_MODE in the environment wins.
if [ "${HIPFIRE_KV_MODE:-}" = "" ] && [ "$GPU_ARCH" = "gfx1152" ]; then
  HIPFIRE_KV_MODE="q8"
else
  HIPFIRE_KV_MODE="fp8"
fi

# Spec-decode passthrough for `hipfire serve --spec` (off|auto|ngram|mtp|
# dflash|dspark). Empty = the registry/config default. Qwen3.5-class models
# (ornith, qwen3.6:35b-a3b) ship an MTP head but `auto` stays AR (no measured
# AR floor); qwen4:35b-a3b-mq4-xts auto-arms MTP on gfx1201 but stays AR on
# gfx1152. HIPFIRE_SPEC=mtp opts in.
SPEC_ARGS=()
if [ -n "${HIPFIRE_SPEC:-}" ]; then
  SPEC_ARGS=(--spec "$HIPFIRE_SPEC")
fi

select_model "$MODEL_DEFAULT_INDEX" "${1:-}" "${HIPFIRE_MODEL:-}"
MODEL_NAME="$MODEL_TAG"

# 1. Clone hipfire if not present
if [ ! -d "$HIPFIRE_DIR" ]; then
  echo "Cloning $HIPFIRE_DIR ..."
  git clone https://github.com/warpfront/hipfire.git "$HIPFIRE_DIR"
fi

# 2. Build the image locally from the clone (full carries hipcc; gfx1152 is
#    JIT-only and compiles its kernels at serve time, so the runtime target
#    cannot be used here).
docker build --progress=plain -f "$DOCKERFILE" --target full -t "$IMAGE_NAME" "$HIPFIRE_DIR"

# 3. Pull the model into the mounted models dir (idempotent; skips already-verified files)
mkdir -p "$MODELS_DIR"
docker run --rm --name hipfire-pull \
  -v "$MODELS_DIR":/home/hipfire/.hipfire/models \
  "$IMAGE_NAME" \
  pull --yes "$MODEL_NAME"

# 4. Run the serve (GPU passthrough + loopback API on $PORT).
#    Kernels compile once into these dirs on the first run (slow on gfx1152);
#    the named volumes persist the compiled kernels so later starts reuse them.
#    Named (not bind) volumes so the container's uid 1000 owns the writes even
#    though this host user is not 1000. Wipe with: docker volume rm ...-compiled ...-runtime
docker volume create --name "${SERVER_NAME}-kcache-compiled" >/dev/null 2>&1 || true
docker volume create --name "${SERVER_NAME}-kcache-runtime" >/dev/null 2>&1 || true
stop_server "$SERVER_NAME"
require_free_port "${PORT:-${DEFAULT_PORT}}"
docker run --rm --name "$SERVER_NAME" \
  --init \
  --network host \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" \
  --security-opt seccomp=unconfined \
  --env "HIPFIRE_KV_MODE=${HIPFIRE_KV_MODE}" \
  -v "$MODELS_DIR":/home/hipfire/.hipfire/models \
  -v "${SERVER_NAME}-kcache-compiled":/home/hipfire/.hipfire/bin/kernels/compiled \
  -v "${SERVER_NAME}-kcache-runtime":/var/cache/hipfire \
  "$IMAGE_NAME" \
  serve \
  "$MODEL_NAME" \
  "0.0.0.0:$PORT" \
  --max-seq "${HIPFIRE_MAX_SEQ:-262144}" \
  --idle-timeout "${HIPFIRE_IDLE_TIMEOUT:-0}" \
  "${SPEC_ARGS[@]}"
echo "OpenAI-compatible API: http://127.0.0.1:${PORT:-${DEFAULT_PORT}}/v1"
