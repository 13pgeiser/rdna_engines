#!/bin/bash
# common.sh -- shared helpers (model-selection menu, preflight checks) for
# run_*.sh launchers.
#
# Each launcher defines its own CHOICES array ("label|value" pairs) and calls
# select_model to resolve which one. The selection mechanism is identical across
# engines; only the choices (and how a value maps to files/serve command) differ
# per engine, so each script keeps its own list here:
#
#   # in run_<engine>.sh:
#     CHOICES=( "label|value" ... )
#     MODEL_DEFAULT_INDEX=1
#     . "$(dirname "$0")/common.sh"
#     MENU_TITLE="..."            # optional, per-engine header
#     select_model "$MODEL_DEFAULT_INDEX" "${1:-}" "${OFLM_MODEL:-}"
#     # -> MODEL_TAG (the value after the |) is set
#
# Priority for the chosen model: override tag > numeric first arg > interactive
# prompt (when attached to a terminal) > default index.

# Shared helpers also provided here (see their doc comments below): die,
# DEFAULT_PORT, stop_server, require_free_port, and the deploy_llama flow used by
# the llama.cpp launchers.

# select_model <default_index> <arg1> <override_tag>
# Resolves the model and sets global MODEL_TAG to the value (after the |) of the
# CHOICES entry it selects. An empty override means "no explicit tag given".
# A provided value (first argument or interactive selection) must be a valid entry
# number (1..n); an invalid value stops with an error. The default index is used
# when no value is given at all in a non-interactive session, or when the user
# just presses Enter at the interactive prompt.
select_model() {
  local default_index="$1"
  local arg="${2:-}"
  local override="${3:-}"
  local n="${#CHOICES[@]}"

  # An explicit override tag (e.g. OFLM_MODEL=... on the command line) wins outright,
  # but must match one of the current CHOICES entries.
  if [ -n "$override" ]; then
    local entry tag matched=0
    for entry in "${CHOICES[@]}"; do
      tag="${entry#*|}"
      if [ "$tag" = "$override" ]; then
        matched=1
        break
      fi
    done
    if [ "$matched" -eq 0 ]; then
      local valid="" e
      for e in "${CHOICES[@]}"; do
        valid+="${e#*|}, "
      done
      valid="${valid%, }"
      die "unknown model override '$override' (valid model tags: $valid)." \
        "Note: the menu shows labels; the override takes the tag after the |."
    fi
    MODEL_TAG="$override"
    echo "Selected model: $MODEL_TAG"
    return 0
  fi

  local choice
  # A numeric first argument is taken as-is (validated below); without one, prompt
  # if interactive. With no value at all and no terminal, use the default index.
  if [ -n "$arg" ]; then
    choice="$arg"
  elif [ -t 0 ]; then
    echo "${MENU_TITLE:-Model selection}"
    for idx in "${!CHOICES[@]}"; do
      printf "  %d) %s\n" "$((idx + 1))" "${CHOICES[idx]%|*}"
    done
    read -rp "Choose a model [1-$n] (default $default_index): " choice
    choice="${choice:-$default_index}"
  else
    choice="$default_index"
  fi

  # An invalid value (non-numeric or out of range) stops instead of selecting a
  # default.
  if [[ ! "$choice" =~ ^[0-9]+$ ]] || [ "$choice" -lt 1 ] || [ "$choice" -gt "$n" ]; then
    die "invalid model selection '$choice' (expected 1-$n)."
  fi

  MODEL_TAG="${CHOICES[$((choice - 1))]#*|}"
  echo "Selected model: $MODEL_TAG"
}

# run_interactive <cmd> [args...]
# docker run -it needs a TTY. In a non-interactive session (CI, ssh without a
# pty) there is no TTY, so allocate a pseudo-TTY with `script` to satisfy it. A
# real interactive terminal already has one and is used as-is.
run_interactive() {
  if [ -t 0 ] && [ -t 1 ]; then
    "$@"
  else
    # `script -c` re-parses the command through `sh -c`, so a plain "${@:2}"
    # join would word-split / eat quotes in arguments containing spaces.
    # printf %q quotes every argument so the re-parse round-trips exactly.
    local quoted=""
    printf -v quoted '%q ' "$@"
    script -qec "${quoted% }" /dev/null
  fi
}

# die <message>...
# Print each argument as an ERROR line to stderr and exit 1. Shared error exit
# for preflights and validation, so launchers do not repeat the wording.
die() {
  local msg
  for msg in "$@"; do
    echo "ERROR: $msg" >&2
  done
  exit 1
}

# DEFAULT_PORT -- shared by every engine; override with the PORT env var.
DEFAULT_PORT="${DEFAULT_PORT:-9931}"

# MODEL_MMPROJ / MODEL_MMPROJ_URLS are populated by select_llama_model; declare
# them empty up front so ${MODEL_MMPROJ[$name]:-} in download_model is a safe
# associative lookup for every launcher (an undeclared name would make bash
# evaluate the subscript as arithmetic, e.g. "qwen3.8-27b-mxfp4.rad").
declare -A MODEL_MMPROJ=()
declare -A MODEL_MMPROJ_URLS=()
declare -A MODEL_EXTRA_ARGS=()

# stop_server <name>
# Remove a stale server container before a new one is started (idempotent).
stop_server() {
  docker rm -f "$1" >/dev/null 2>&1 || true
}

# run_mode_args
# Echo the docker run flags for the serve step: DAEMON=1 detaches the container
# and lets Docker's restart policy bring it back (including after a host
# reboot); the default keeps the foreground/self-removing behavior.
run_mode_args() {
  if [ "${DAEMON:-0}" = "1" ]; then
    echo "--restart unless-stopped -d"
  else
    echo "--rm"
  fi
}

# daemon_hint <server_name>
# In DAEMON=1 mode, print how to follow the detached container's logs.
daemon_hint() {
  if [ "${DAEMON:-0}" = "1" ]; then
    echo "Detached as $1 (restart=unless-stopped); follow logs with: docker logs -f $1"
  fi
}

# GPU_DEVICE_ARGS -- docker device flags for a container that computes on the
# AMD GPU through ROCm/HIP (/dev/kfd + /dev/dri), shared by run_llama_rocm.sh,
# run_hipfire.sh and run_radiance.sh. /dev/dri alone is not enough: ROCm
# enumerates agents through kfd, and seccomp=unconfined is required for the
# compute queues. No --user/--group-add here: the llama_rocm and hipfire images
# run as root (root bypasses the device group checks), and hipfire's entrypoint
# grants the host device GIDs itself before dropping to uid 1000.
# run_radiance.sh passes its own --user/--group-add: its image runs
# unprivileged since 2.12.1, and the process needs the device groups plus the
# host uid (to read the 0600 config file) explicitly.
# Consumed by the launchers that source this file (run_llama_rocm.sh,
# run_hipfire.sh, run_radiance.sh); the dynamic source path is not visible to
# the checker.
# shellcheck disable=SC2034
GPU_DEVICE_ARGS=(
  --device /dev/kfd
  --device /dev/dri
  --security-opt seccomp=unconfined
)

# clone_repo <dir> <url> [git-args...]
# Clone <url> into <dir> if the directory is not present yet (idempotent).
# Extra git-args (e.g. --recurse-submodules) are passed to the clone.
clone_repo() {
  local dir="$1" url="$2"
  shift 2
  if [ ! -d "$dir" ]; then
    echo "Cloning $dir ..."
    git clone "$@" "$url" "$dir"
  fi
}

# require_free_port <port>
# Fail early (instead of deep inside docker at bind time) if the API port is taken.
require_free_port() {
  local port="$1"
  if ! [[ "$port" =~ ^[0-9]+$ ]]; then
    die "invalid port '$port'."
  fi
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    die "port $port is already in use -- set PORT=... to run on another port."
  fi
}

# --- SearXNG shared helpers ---------------------------------------------------
# Used by run_searxng.sh (standalone) and run_openwebui.sh (bundled web-search
# backend for the webui's RAG web search). The caller must set: SEARXNG_IMAGE,
# SEARXNG_PORT (host port; the container itself listens on 8080) and
# SEARXNG_CONTAINER_NAME.

# ensure_searxng_image
# Pull the official SearXNG image if not present locally. SearXNG ships a
# maintained multi-stage docker image, so unlike the LLM engines there is no
# clone/build step -- pull once, reuse afterwards.
ensure_searxng_image() {
  docker image inspect "$SEARXNG_IMAGE" >/dev/null 2>&1 ||
    docker pull "$SEARXNG_IMAGE"
}

# searxng_settings_file
# Echo the path to the SearXNG settings file, generating it on first use. The
# random server secret is generated once and kept (gitignored repo-root path),
# so restarts do not invalidate the session/limiter state. limiter is off:
# this is a local single-user box queried from the Open WebUI container -- do
# not expose SEARXNG_PORT publicly with the limiter disabled. The json search
# format is what Open WebUI's web search consumes (/search?q=<query>&format=json).
searxng_settings_file() {
  local path="$PWD/.searxng-settings.yml"
  if [ ! -f "$path" ]; then
    local secret
    secret="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
    cat >"$path" <<EOF
use_default_settings: true

server:
  secret_key: "$secret"
  # Local single-user box, queried from the Open WebUI container: no rate
  # limiting. Do not expose SEARXNG_PORT publicly with the limiter off.
  limiter: false
  public_instance: false

search:
  # Open WebUI's web search calls /search?q=<query>&format=json.
  formats:
    - html
    - json
EOF
  fi
  echo "$path"
}

# start_searxng <run-mode-args> [extra-docker-args...]
# Pull (once) + run the SearXNG container: generated settings mounted
# read-only at /etc/searxng/settings.yml, host port SEARXNG_PORT -> container
# port 8080. <run-mode-args> is normally $(run_mode_args), but
# run_openwebui.sh passes forced-detached flags when the webui holds the
# terminal. Extra args (e.g. --network ...) are passed through.
start_searxng() {
  local mode_args="$1"
  shift
  ensure_searxng_image
  local settings_file
  settings_file="$(searxng_settings_file)"
  stop_server "$SEARXNG_CONTAINER_NAME"
  require_free_port "$SEARXNG_PORT"
  # shellcheck disable=SC2046 # intentional word-splitting of the run-mode + extra flags
  # shellcheck disable=SC2086 # mode_args/"$@" arrive as words by design (mirrors run_mode_args usage)
  docker run \
    $mode_args \
    "$@" \
    --name "$SEARXNG_CONTAINER_NAME" \
    --init \
    -v "$settings_file:/etc/searxng/settings.yml:ro" \
    -p "${SEARXNG_PORT}:8080" \
    "$SEARXNG_IMAGE"
}

# require_accel_device
# FastFlowLM / OpenFlowLM compute on the AMD XDNA NPU (/dev/accel), not the GPU.
# Without the device the run fails inside the runtime anyway, so bail out early.
require_accel_device() {
  if [ ! -e /dev/accel/accel0 ]; then
    die "no NPU device /dev/accel/accel0." \
      "FastFlowLM and OpenFlowLM run on the AMD Ryzen AI XDNA2 NPU. Requires the amdxdna driver" \
      "+ AMD XRT stack (libxrt-npu2) before this can run."
  fi
}

# require_gpu <arch>...
# Preflight: identify the host GPU from its PCI device id and bail out unless
# it matches one of the given RDNA architectures. Only two GPUs are supported
# by any engine in this repo; any other hardware stops here even if an engine
# might support it:
#   0x1114 -> gfx1152   (FastFlowLM / OpenFlowLM only)
#   0x7551 -> gfx1201   (all GPU engines)
# Sets global GPU_ARCH to the detected architecture on success.
require_gpu() {
  local path="/sys/class/drm/card0/device/device"
  local id arch
  if [ ! -r "$path" ]; then
    die "cannot read $path -- no accessible AMD GPU?"
  fi
  id="$(cat "$path")"
  case "$id" in
  0x1114) arch="gfx1152" ;;
  0x7551) arch="gfx1201" ;;
  *) arch="unknown ($id)" ;;
  esac
  # Consumed by launchers that source this file (run_radiance.sh); the dynamic
  # source path is not visible to shellcheck.
  # shellcheck disable=SC2034
  GPU_ARCH="$arch"

  local supported
  for supported in "$@"; do
    if [ "$arch" = "$supported" ]; then
      echo "GPU: $arch"
      return 0
    fi
  done
  die "GPU '$arch' is not supported by this engine (need: $*)."
}

# --- llama.cpp shared helpers ------------------------------------------------
# Used by run_llama_vulkan.sh and run_llama_rocm.sh. Both backends serve the
# same GGUF models, so the model menu itself (CHOICES, MODEL_URLS, default) is
# shared via select_llama_model; each launcher only sets the backend-specific
# globals these read before calling them (see the per-backend section of the
# launcher scripts):
#   LLAMA_CPP_DIR, DOCKERFILE, IMAGE_NAME -> build_llama_server
#   MODEL_DIR                             -> download_model <name>
#   SERVER_NAME, EXTRA_RUN_ARGS, PORT, MODEL_PATH -> run_llama_server

# select_llama_model <backend> [arg1]
# Shared menu for the two llama.cpp launchers: sets the globals select_model /
# download_model expect (backend only customizes MENU_TITLE), then resolves
# MODEL_TAG like select_model does.
select_llama_model() {
  local backend="$1"
  CHOICES=(
    "ornith1.5-35b-a3b|Ornith-1.5-35B-Q4_K_M.gguf"
    "qwen3.8-27b|Qwen3.8-27B-UD-Q4_K_M.gguf"
    "qwen2.5-7b-vl|Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
    "ornith1.5-9b|Ornith-1.5-9B-Q4_K_M.gguf"
    "gemma4-12b-it|gemma-4-12b-it-Q4_K_M.gguf"
    "gemma4-26b-a4b|gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"
    "gemma4-31b-it|gemma-4-31B-it-Q4_K_M.gguf"
    "gemma4-e4b-it|gemma-4-E4B-it-Q4_K_M.gguf"
    "gemma4-e2b-it|gemma-4-E2B-it-Q4_K_M.gguf"
    "gemma4-12b-it-qat|gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"
    "gpt-oss-20b|gpt-oss-20b-Q4_K_M.gguf"
    "qwen3-coder-30b|Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
    "qwen3.6-35b-a3b-ud|Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    "flint|flint-v1.1-UD-Q4_K_XL.gguf"
    "Inkling-2-Mini-UD-Q4_K_M.gguf"
    "qwen3.5-9b|Qwen_Qwen3.5-9B-Q4_1.gguf"
    "hermes4.3-36b|hermes-4_3_36b-Q4_K_M.gguf"
    "qwen4-35b-a3b|Qwen4-35B-A3B-Q4_K_M.gguf"
    "qwen4-35b-a3b-uncensored|Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"
  )
  MENU_TITLE="llama.cpp model selection (runs on the AMD GPU via $backend):"
  # Global (not local): download_model runs after this function returns.
  declare -gA MODEL_URLS=(
    ["Ornith-1.5-35B-Q4_K_M.gguf"]="https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/main/Ornith-1.5-35B-Q4_K_M.gguf?download=true"
    ["Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"]="https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf?download=true"
    ["Qwen3.8-27B-UD-Q4_K_M.gguf"]="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf?download=true"
    ["Ornith-1.5-9B-Q4_K_M.gguf"]="https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf?download=true"
    ["gemma-4-12b-it-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/main/gemma-4-12b-it-Q4_K_M.gguf?download=true"
    ["gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf?download=true"
    ["gemma-4-31B-it-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/main/gemma-4-31B-it-Q4_K_M.gguf?download=true"
    ["gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"]="https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF/resolve/main/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf?download=true"
    ["gemma-4-E4B-it-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf?download=true"
    ["gemma-4-E2B-it-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf?download=true"
    ["gpt-oss-20b-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q4_K_M.gguf?download=true"
    ["Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"]="https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf?download=true"
    ["Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"]="https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf?download=true"
    ["flint-v1.1-UD-Q4_K_XL.gguf"]="https://huggingface.co/unsloth/flint-v1.1-GGUF/resolve/main/flint-v1.1-UD-Q4_K_XL.gguf?download=true"
    ["Inkling-2-Mini-UD-Q4_K_M.gguf"]="https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_M.gguf?download=true"
    ["Qwen_Qwen3.5-9B-Q4_1.gguf"]="https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF/resolve/main/Qwen_Qwen3.5-9B-Q4_1.gguf?download=true"
    ["hermes-4_3_36b-Q4_K_M.gguf"]="https://huggingface.co/NousResearch/Hermes-4.3-36B-GGUF/resolve/main/hermes-4_3_36b-Q4_K_M.gguf?download=true"
    ["Qwen4-35B-A3B-Q4_K_M.gguf"]="https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf?download=true"
    ["Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"]="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf?download=true"
  )
  # Multimodal (vision) models: text-only GGUF plus a separate image-text
  # projection file, kept under the model's own subdirectory. Keyed by GGUF
  # filename -> mmproj path relative to $MODEL_DIR (empty for text-only models).
  declare -gA MODEL_MMPROJ=(
    ["Qwen3.8-27B-UD-Q4_K_M.gguf"]="Qwen3.8-27B-UD-Q4_K_M/mmproj-BF16.gguf"
    ["Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"]="Qwen2.5-VL-7B-Instruct-Q4_K_M/mmproj-BF16.gguf"
    ["Ornith-1.5-35B-Q4_K_M.gguf"]="Ornith-1.5-35B-Q4_K_M/mmproj-Ornith-1.5-35B-BF16.gguf"
    ["Ornith-1.5-9B-Q4_K_M.gguf"]="Ornith-1.5-9B-Q4_K_M/mmproj-Ornith-1.5-9B-BF16.gguf"
    ["gemma-4-12b-it-Q4_K_M.gguf"]="gemma-4-12b-it-Q4_K_M/mmproj-BF16.gguf"
    ["gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"]="gemma-4-26B-A4B-it-UD-Q4_K_M/mmproj-BF16.gguf"
    ["gemma-4-31B-it-Q4_K_M.gguf"]="gemma-4-31B-it-Q4_K_M/mmproj-BF16.gguf"
    ["gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"]="gemma-4-12B-it-qat-UD-Q4_K_XL/mmproj-BF16.gguf"
    ["gemma-4-E4B-it-Q4_K_M.gguf"]="gemma-4-E4B-it-Q4_K_M/mmproj-BF16.gguf"
    ["gemma-4-E2B-it-Q4_K_M.gguf"]="gemma-4-E2B-it-Q4_K_M/mmproj-BF16.gguf"
    ["Qwen4-35B-A3B-Q4_K_M.gguf"]="mmproj-Qwen4-35B-A3B-bf16.gguf"
    ["Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"]="mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf"
  )
  # Per-model extra server flags, appended to the serve command in
  # run_llama_server (word-split on whitespace). Empty = no extras.
  declare -gA MODEL_EXTRA_ARGS=(
    # Qwen4-35B-A3B keeps its per-layer token embeddings on the CPU; the
    # mmap/lazy-mode pairing avoids pulling the whole model into VRAM up front.
    ["Qwen4-35B-A3B-Q4_K_M.gguf"]="-ngl 99 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -ctk q4_0 -ctv q4_0"
    ["Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"]="-ngl 99 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -ctk q4_0 -ctv q4_0"
  )
  # Download URLs for the mmproj projection files, keyed like MODEL_URLS.
  declare -gA MODEL_MMPROJ_URLS=(
    ["Qwen3.8-27B-UD-Q4_K_M.gguf"]="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/mmproj-BF16.gguf?download=true"
    ["Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"]="https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/mmproj-BF16.gguf?download=true"
    ["Ornith-1.5-35B-Q4_K_M.gguf"]="https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/main/mmproj-Ornith-1.5-35B-BF16.gguf?download=true"
    ["Ornith-1.5-9B-Q4_K_M.gguf"]="https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF/resolve/main/mmproj-Ornith-1.5-9B-BF16.gguf?download=true"
    ["gemma-4-12b-it-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/main/mmproj-BF16.gguf?download=true"
    ["gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/mmproj-BF16.gguf?download=true"
    ["gemma-4-31B-it-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/main/mmproj-BF16.gguf?download=true"
    ["gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"]="https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF/resolve/main/mmproj-BF16.gguf?download=true"
    ["gemma-4-E4B-it-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/mmproj-BF16.gguf?download=true"
    ["gemma-4-E2B-it-Q4_K_M.gguf"]="https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-BF16.gguf?download=true"
    ["Qwen4-35B-A3B-Q4_K_M.gguf"]="https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-bf16.gguf?download=true"
    ["Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"]="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf?download=true"
  )
  select_model 1 "${2:-}" "${LLAMA_MODEL:-}" # 1 = ornith1.5-35b-a3b
}

# clone_llama_cpp <dir>
# Clone llama.cpp if the directory is not present.
clone_llama_cpp() {
  local dir="$1"
  if [ ! -d "$dir" ]; then
    echo "Cloning $dir ..."
    git clone https://github.com/ggml-org/llama.cpp.git "$dir"
  fi
}

# build_llama_server
# Build the backend server image (target server) from the local llama.cpp clone.
build_llama_server() {
  docker build --progress=plain -f "$DOCKERFILE" --target server -t "$IMAGE_NAME" "$LLAMA_CPP_DIR"
}

# download_model <name>
# Download a GGUF model via MODEL_URLS if it is not already present.
download_model() {
  local name="$1"
  local path="$MODEL_DIR/$name"
  if [ ! -f "$path" ]; then
    mkdir -p "$(dirname "$path")"
    if [ -z "${MODEL_URLS[$name]:-}" ]; then
      die "no download URL for '$name' in MODEL_URLS."
    fi
    echo "Downloading $name ..."
    wget -O "$path" "${MODEL_URLS[$name]}"
  fi
  # Vision (multimodal) models also need the image-text projection file.
  local mmproj="${MODEL_MMPROJ[$name]:-}"
  if [ -n "$mmproj" ] && [ ! -f "$MODEL_DIR/$mmproj" ]; then
    if [ -z "${MODEL_MMPROJ_URLS[$name]:-}" ]; then
      die "no download URL for the mmproj of '$name' in MODEL_MMPROJ_URLS."
    fi
    echo "Downloading $mmproj ..."
    mkdir -p "$(dirname "$MODEL_DIR/$mmproj")"
    wget -O "$MODEL_DIR/$mmproj" "${MODEL_MMPROJ_URLS[$name]}"
  fi
}

# run_llama_server
# Run the backend server with the GPU passed through. EXTRA_RUN_ARGS holds the
# per-backend device flags (e.g. --device /dev/dri).
# --parallel: single user, 1 slot (LLAMA_PARALLEL overrides); llama.cpp's
# default (auto) is 4 slots with a unified KV pool, splitting the card across
# sequences that never exist here.
run_llama_server() {
  stop_server "$SERVER_NAME"
  require_free_port "${PORT:-${DEFAULT_PORT}}"
  local port="${PORT:-${DEFAULT_PORT}}"
  local mmproj_args=()
  local mmproj="${MODEL_MMPROJ[$MODEL_NAME]:-}"
  if [ -n "$mmproj" ]; then
    mmproj_args=(--mmproj "$MODEL_DIR/$mmproj")
  fi
  # Per-model extra flags (MODEL_EXTRA_ARGS, set in select_llama_model); empty
  # for models without an entry. Word-splitting is intended here.
  local extra_args=()
  # shellcheck disable=SC2206
  extra_args=(${MODEL_EXTRA_ARGS[$MODEL_NAME]:-})
  # shellcheck disable=SC2046 # intentional word-splitting of the run-mode flags
  docker run $(run_mode_args) --name "$SERVER_NAME" \
    "${EXTRA_RUN_ARGS[@]}" \
    -v /models:/models \
    -p "${port}:${port}" \
    "$IMAGE_NAME" \
    --model "$MODEL_PATH" \
    "${mmproj_args[@]}" \
    --host 0.0.0.0 \
    --port "$port" \
    --parallel "${LLAMA_PARALLEL:-1}" \
    --reasoning-effort "${LLAMA_REASONING_EFFORT:-low}" \
    --reasoning-format deepseek \
    -fa "${LLAMA_FA:-on}" -ctk "${LLAMA_CTK:-q8_0}" -ctv "${LLAMA_CTV:-q8_0}" \
    --batch-size "${LLAMA_BATCH_SIZE:-2048}" --ubatch-size "${LLAMA_UBATCH_SIZE:-512}" \
    "${extra_args[@]}"
  echo "OpenAI-compatible API: http://127.0.0.1:${port}/v1"
  daemon_hint "$SERVER_NAME"
}

# deploy_llama
# Shared clone -> build -> download -> serve flow for the two llama.cpp launchers
# (see the per-backend section of the launcher scripts). The caller resolves the
# model first and has set the backend-specific globals these helpers read:
#   LLAMA_CPP_DIR, DOCKERFILE, IMAGE_NAME -> build_llama_server
#   MODEL_DIR                             -> download_model <name>
#   SERVER_NAME, EXTRA_RUN_ARGS, PORT, MODEL_PATH -> run_llama_server
deploy_llama() {
  # 1. Clone llama.cpp if not present
  clone_llama_cpp "$LLAMA_CPP_DIR"
  # 2. Build the backend server image from the local llama.cpp clone
  build_llama_server
  # 3. Download the model if it is not present yet (fetch on demand via MODEL_URLS)
  download_model "$MODEL_NAME"
  # 4. Run the backend server (PORT default 9931, shared with hipfire/OFLM -- run alone on it)
  run_llama_server
}

# --- NPU (FastFlowLM / OpenFlowLM) shared helpers ----------------------------
# The two NPU launchers differ only in their engine directory, registry env var
# names and container paths; the serve flow (device flags, trimmed model list,
# DAEMON mode, NPU cache dir) is identical and lives here.

# trim_model_list <out> <catalog> <tag> <hf_owner> <resolve_bases:0|1>
# Write a registry exposing only <tag> (keeping the catalog's top-level keys --
# defaults, hf_owner, ...) so Open WebUI lists just the served model instead of
# the engine's whole catalog.
#   resolve_bases=0 (OpenFlowLM): the entry verbatim; tags installed via
#     `oflm add` (ornith, local GGUFs) are absent from the shipped catalog, so
#     an empty model set is fine -- the settings.json overlay supplies the model.
#   resolve_bases=1 (FastFlowLM): follow the entry's base_model chain and keep
#     every base too, because FLM resolves the model through those entries.
trim_model_list() {
  local out="$1" catalog="$2" tag="$3" hf_owner="$4" resolve_bases="$5"
  python3 - "$out" "$catalog" "$tag" "$hf_owner" "$resolve_bases" <<'PY'
import json, sys
out_path, catalog_path, tag, hf_owner, resolve_bases = sys.argv[1:6]
with open(catalog_path) as f:
    catalog = json.load(f)
models, seen = {}, set()
if resolve_bases == "1":
    stack = [tag]
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        family, _, size = t.partition(":")
        subset = catalog.get("models", {}).get(family)
        if not subset or size not in subset:
            sys.exit(f"model '{t}' not found in {catalog_path}")
        entry = subset[size]
        models.setdefault(family, {})[size] = entry
        base = entry.get("base_model")
        if base:
            stack.append(base)
else:
    family, _, size = tag.partition(":")
    subset = catalog.get("models", {}).get(family)
    if subset and size in subset:
        models[family] = {size: subset[size]}
trimmed = {**catalog, "models": models, "hf_owner": hf_owner}
with open(out_path, "w") as f:
    json.dump(trimmed, f, indent=1)
PY
}

# serve_npu <engine_dir> <config_env_var> <config_container_path> <data_container_path> <list_prefix> <image>
# Shared serve step for the two NPU launchers: preflight the port, expose only
# the served tag through a trimmed registry (see trim_model_list), then run the
# container with the NPU device passed through. The trimmed registry is mounted
# read-only at <config_container_path> and pointed at by <config_env_var>
# (FLM_CONFIG_PATH / OFLM_CONFIG_PATH); <engine_dir>/src/model_list.json is the
# shipped catalog it is trimmed from; the engine's model data dir mounts at
# <data_container_path>. <list_prefix> is the trimmed-list file-name prefix
# (".flm-model-list" / ".oflm-model-list"); its uppercased form is the caller's
# registry override env var (FLM_MODEL_LIST / OFLM_MODEL_LIST) and wins when it
# points at a file. In DAEMON=1 mode the file lives at a stable path inside the
# engine clone and outlives the launcher (repeated switches accumulate one file
# per tag); in foreground mode a temp file is cleaned up on exit. See AGENTS.md.
# Reads globals set by the caller: MODEL_TAG, CTX_LEN, DATA_DIR, PORT, NPU_CACHE,
# SERVER_NAME, TRIM_MODEL_BASES (0/1, see trim_model_list) and NPU_RUN_ENV (an
# array of engine-specific `-e VAR=...` entries, e.g. FLM_MODEL_PATH).
serve_npu() {
  local engine_dir="$1" config_env_var="$2" config_path="$3" data_path="$4" list_prefix="$5" image="$6"

  stop_server "$SERVER_NAME"
  require_free_port "$PORT"
  # Docker auto-creates a missing bind source as root, which the unprivileged
  # build/runtime writes into the NPU cache then hit EACCES on; create it here
  # (host-owned) so the mount always lands on an existing directory.
  mkdir -p "$NPU_CACHE"

  local trimmed_list override_var
  override_var="$(printf '%s' "${list_prefix#.}" | tr 'a-z-' 'A-Z_')"
  if [ -n "${!override_var:-}" ]; then
    trimmed_list="${!override_var}"
    [ -f "$trimmed_list" ] || die "$override_var '$trimmed_list' not found."
  elif [ "${DAEMON:-0}" = "1" ]; then
    # Detached container: the file must outlive the launcher (and a post-reboot
    # restart), so use a stable, gitignored path inside the engine clone
    # instead of a temp file.
    trimmed_list="$PWD/$engine_dir/$list_prefix.${MODEL_TAG//:/-}.json"
  else
    trimmed_list="$(mktemp "$PWD/$list_prefix.XXXXXX")"
    # The trap runs after the function returns, so the path must live in a
    # global (a local would be gone -- and unbound under set -u -- by then).
    NPU_TRIMMED_LIST="$trimmed_list"
    trap 'rm -f "$NPU_TRIMMED_LIST"' EXIT
  fi
  trim_model_list "$trimmed_list" "$engine_dir/src/model_list.json" \
    "$MODEL_TAG" "${OFLM_HF_OWNER:-}" "${TRIM_MODEL_BASES:-0}"

  # shellcheck disable=SC2046 # intentional word-splitting of the run-mode flags
  docker run \
    $(run_mode_args) \
    --name "$SERVER_NAME" --init \
    --user root \
    --cap-add=IPC_LOCK \
    --ulimit memlock=-1:-1 \
    --device /dev/accel/accel0 \
    --security-opt seccomp=unconfined \
    -e "$config_env_var=$config_path" \
    -e NPU_CACHE_HOME=/root/.npu/cache \
    "${NPU_RUN_ENV[@]}" \
    -v "$DATA_DIR":"$data_path" \
    -v "$PWD/$NPU_CACHE":/root/.npu/cache \
    -v "$trimmed_list":"$config_path":ro \
    -p "$PORT:$PORT" \
    "$image" \
    serve "$MODEL_TAG" --host 0.0.0.0 --port "$PORT" --ctx-len "$CTX_LEN"
  echo "OpenAI-compatible API: http://127.0.0.1:${PORT}/v1"
  daemon_hint "$SERVER_NAME"
}
