#!/bin/bash
set -euo pipefail

# SearXNG -- metasearch engine used as the web-search backend for Open WebUI's
# RAG web search.
#
# SearXNG ships an official docker image (no clone/build step, unlike the LLM
# engines): pull it once, generate a settings.yml with the json search format
# enabled, and run it. The container listens on 8080 internally; SEARXNG_PORT
# is the host port (default 8081 -- 8080 belongs to other containers here).
#
# Normally you do not run this standalone: run_openwebui.sh starts a SearXNG
# container automatically and points the webui at it. Use this launcher when
# you want SearXNG on its own (e.g. shared by several tools, or on a different
# host).

SEARXNG_IMAGE="${SEARXNG_IMAGE:-searxng/searxng:latest}"
SEARXNG_PORT="${SEARXNG_PORT:-8081}"
SEARXNG_CONTAINER_NAME="searxng"

# shellcheck source=./common.sh
. "$(dirname "$0")/common.sh"

start_searxng "$(run_mode_args)"
echo "SearXNG UI:       http://127.0.0.1:${SEARXNG_PORT}/"
echo "SearXNG JSON API: http://127.0.0.1:${SEARXNG_PORT}/search?q=test&format=json"
echo "Open WebUI web-search setting: ${SEARXNG_PORT} -> ENABLE_RAG_WEB_SEARCH_QUERY_URL" \
  "http://host.docker.internal:${SEARXNG_PORT}/search?q=<query>&format=json"
daemon_hint "$SEARXNG_CONTAINER_NAME"
