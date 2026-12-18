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
# Flow (mirrors the other engines: clone -> build -> run):
#   1. Clone open-webui if not present.
#   2. Build the webui image locally from the clone (frontend + backend build;
#      USE_SLIM=true swaps in the slim requirements and drops the extras).
#   3. Run the webui container, pointing OPENAI_API_BASE_URL at the backend.
#   4. Serve the Open WebUI frontend + the proxied OpenAI-compatible API.

OPENWEBUI_DIR="open-webui"
IMAGE_NAME="local/open-webui:latest"
OPENWEBUI_PORT="${OPENWEBUI_PORT:-3001}" # host port for the webui UI + proxied /v1 API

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

# 3. Run the webui container.
docker volume create --name open-webui_data >/dev/null 2>&1 || true
stop_server open-webui
require_free_port "${OPENWEBUI_PORT}"
# DAEMON=1 -> detached, managed by Docker's restart policy (survives host reboot);
# default keeps the original foreground/self-removing behavior.
if [ "${DAEMON:-0}" = "1" ]; then
  RUN_MODE=(--restart unless-stopped -d)
else
  RUN_MODE=(--rm)
fi
docker run \
  --name open-webui \
  "${RUN_MODE[@]}" \
  --init \
  --add-host host.docker.internal:host-gateway \
  -e OPENAI_API_BASE_URL="$OPENAI_API_BASE_URL" \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  -e WEBUI_AUTH="$WEBUI_AUTH" \
  -e PORT=8080 \
  -v open-webui_data:/app/backend/data \
  -p "${OPENWEBUI_PORT}:8080" \
  "$IMAGE_NAME"
echo "Open WebUI: http://127.0.0.1:${OPENWEBUI_PORT}/"
echo "OpenAI-compatible API: http://127.0.0.1:${OPENWEBUI_PORT}/v1"
if [ "${DAEMON:-0}" = "1" ]; then
  echo "Detached as open-webui (restart=unless-stopped); follow logs with: docker logs -f open-webui"
fi
