#!/bin/bash
set -euo pipefail

# Open WebUI -- the web frontend + OpenAI-compatible proxy for local LLM backends.
#
# Open WebUI ships no local inference of its own: it serves the frontend and
# proxies OpenAI-compatible requests (/v1/chat/completions, /v1/models, ...) to
# an upstream OpenAI-compatible backend that is already running on this host
# (llama.cpp via run_llama_*.sh, hipfire via run_hipfire.sh, radiance via
# run_radiance.sh). The backend holds the AMD GPU; the webui container itself
# only needs to reach it over the docker bridge.
#
# By default the launcher also brings up SearXNG (metasearch engine) alongside
# the webui and enables the webui's RAG web search against it. Both containers
# join a private docker network; the webui reaches SearXNG at its container name.
# Set OPENWEBUI_SEARXNG=0 to skip SearXNG, or export SEARXNG_QUERY_URL to point
# the webui at an externally managed SearXNG instead.
#
# Flow (mirrors the other engines: clone -> build -> run):
#   1. Clone open-webui if not present.
#   2. Build the webui image locally from the clone (frontend + backend build;
#      USE_SLIM=true swaps in the slim requirements and drops the extras).
#   3. Start SearXNG on a private network (unless disabled) -- pulled, not built.
#   4. Run the webui container, pointing OPENAI_API_BASE_URL at the backend and
#      the web-search query URL at SearXNG.
#   5. Serve the Open WebUI frontend + the proxied OpenAI-compatible API.

OPENWEBUI_DIR="open-webui"
IMAGE_NAME="local/open-webui:latest"
OPENWEBUI_PORT="${OPENWEBUI_PORT:-3001}" # host port for the webui UI + proxied /v1 API
SEARXNG_IMAGE="${SEARXNG_IMAGE:-searxng/searxng:latest}"
SEARXNG_PORT="${SEARXNG_PORT:-8081}"
SEARXNG_CONTAINER_NAME="searxng"
OPENWEBUI_NETWORK="openwebui-net" # private bridge shared by webui + searxng

# shellcheck source=./common.sh
. "$(dirname "$0")/common.sh"

PORT="${PORT:-${DEFAULT_PORT}}" # backend API port (llama.cpp / hipfire / radiance)

# Upstream OpenAI-compatible backend the webui proxies to; defaults to the
# shared API port. Override with OPENAI_API_BASE_URL to point elsewhere.
OPENAI_API_BASE_URL="${OPENAI_API_BASE_URL:-http://host.docker.internal:${PORT}/v1}"
OPENAI_API_KEY="${OPENAI_API_KEY:-sk-no-key-needed}"
WEBUI_AUTH="${WEBUI_AUTH:-false}" # local single-user box: no login wall

# Preflight: Open WebUI is a proxy frontend -- the actual inference still needs
# an AMD GPU, which the backend launchers enforce via require_gpu (gfx1152 / gfx1201).
require_gpu gfx1152 gfx1201

# Best-effort probe of the upstream backend (warning only): the webui starts
# fine even when nothing listens there, and then fails every request.
backend_host_port="${OPENAI_API_BASE_URL#*://}"
backend_host_port="${backend_host_port%%/*}"
backend_host="${backend_host_port%%:*}"
backend_port="${backend_host_port##*:}"
if [ "$backend_host" = "$backend_host_port" ]; then
  backend_port="$PORT"
fi
if ! (exec 3<>"/dev/tcp/$backend_host/$backend_port") 2>/dev/null; then
  echo "WARNING: no backend detected at $OPENAI_API_BASE_URL -- the webui will start but" >&2
  echo "WARNING: every request will fail until an engine (llama.cpp / hipfire / radiance)" >&2
  echo "WARNING: is running on port $PORT (or set OPENAI_API_BASE_URL)." >&2
fi

# WEBUI_AUTH defaults to false: the webui (and the backend it proxies) are
# unauthenticated on this box. Only reachable from localhost here, but do not
# expose OPENWEBUI_PORT beyond it without WEBUI_AUTH=true + OPENAI_API_KEY.
if [ "$WEBUI_AUTH" = "false" ]; then
  echo "WARNING: WEBUI_AUTH=false -- no login wall on the webui or the proxied API." >&2
fi

# 1. Clone open-webui if not present (mirrors the other launchers, see common.sh).
clone_repo "$OPENWEBUI_DIR" "https://github.com/open-webui/open-webui.git"

# 2. Build the image locally from the clone. Multi-stage build (node frontend +
#    python backend); USE_SLIM=true uses the slim requirements and drops the
#    git/build/pandoc/ffmpeg extras.
docker build --progress=plain \
  --build-arg "USE_SLIM=${OPENWEBUI_SLIM:-false}" \
  -f "$OPENWEBUI_DIR/Dockerfile" \
  -t "$IMAGE_NAME" \
  "$OPENWEBUI_DIR"

# 3. SearXNG for the webui's RAG web search.
#    - SEARXNG_QUERY_URL exported externally -> webui uses it as-is (no container).
#    - OPENWEBUI_SEARXNG=0 -> web search disabled entirely.
#    - otherwise: start a SearXNG container on the private network and point the
#      webui at it by container name. The webui holds the terminal, so SearXNG
#      always runs detached here regardless of DAEMON (its restart policy still
#      honors the normal DAEMON=1 semantics).
searxng_env=()
if [ -n "${SEARXNG_QUERY_URL:-}" ]; then
  echo "Using external SearXNG at SEARXNG_QUERY_URL=$SEARXNG_QUERY_URL"
  searxng_env=(
    -e ENABLE_RAG_WEB_SEARCH=true
    -e RAG_WEB_SEARCH_ENGINE=searxng
    -e SEARXNG_QUERY_URL="$SEARXNG_QUERY_URL"
  )
elif [ "${OPENWEBUI_SEARXNG:-1}" = "0" ]; then
  echo "OPENWEBUI_SEARXNG=0 -- skipping SearXNG; web search stays disabled."
else
  docker network create "$OPENWEBUI_NETWORK" >/dev/null 2>&1 || true
  stop_server "$SEARXNG_CONTAINER_NAME"
  start_searxng "--restart unless-stopped -d" --network "$OPENWEBUI_NETWORK"
  echo "SearXNG: http://127.0.0.1:${SEARXNG_PORT}/ (json: /search?q=test&format=json)"
  searxng_env=(
    -e ENABLE_RAG_WEB_SEARCH=true
    -e RAG_WEB_SEARCH_ENGINE=searxng
    -e SEARXNG_QUERY_URL="http://${SEARXNG_CONTAINER_NAME}:8080/search?q=<query>&format=json"
  )
fi

# 4. Run the webui container.
docker volume create --name open-webui_data >/dev/null 2>&1 || true
stop_server open-webui
require_free_port "${OPENWEBUI_PORT}"
# Join the private webui+searxng network when SearXNG is enabled (see above);
# the empty case is word-split away on purpose.
net_arg=()
if [ -n "${OPENWEBUI_NETWORK:-}" ]; then
  net_arg=(--network "$OPENWEBUI_NETWORK")
fi
# DAEMON=1 -> detached, managed by Docker's restart policy (survives host reboot);
# default keeps the original foreground/self-removing behavior.
# shellcheck disable=SC2046 # intentional word-splitting of the run-mode flags
docker run \
  $(run_mode_args) \
  "${net_arg[@]}" \
  --name open-webui \
  --init \
  --add-host host.docker.internal:host-gateway \
  -e OPENAI_API_BASE_URL="$OPENAI_API_BASE_URL" \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  -e WEBUI_AUTH="$WEBUI_AUTH" \
  "${searxng_env[@]}" \
  -e PORT=8080 \
  -v open-webui_data:/app/backend/data \
  -p "${OPENWEBUI_PORT}:8080" \
  "$IMAGE_NAME"
echo "Open WebUI: http://127.0.0.1:${OPENWEBUI_PORT}/"
echo "OpenAI-compatible API: http://127.0.0.1:${OPENWEBUI_PORT}/v1"
if [ -n "${SEARXNG_QUERY_URL:-}" ]; then
  echo "Web search: external SearXNG ($SEARXNG_QUERY_URL)"
elif [ "${OPENWEBUI_SEARXNG:-1}" != "0" ]; then
  echo "Web search: SearXNG via http://127.0.0.1:${SEARXNG_PORT}/"
fi
daemon_hint open-webui
if [ "${OPENWEBUI_SEARXNG:-1}" != "0" ] && [ -z "${SEARXNG_QUERY_URL:-}" ]; then
  daemon_hint "$SEARXNG_CONTAINER_NAME"
fi
