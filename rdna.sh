#!/bin/bash
set -euo pipefail

# Single entry point for all launchers: ./rdna.sh <engine> [model-index]
# e.g. ./rdna.sh llama_vulkan 3  ->  ./scripts/run_llama_vulkan.sh 3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$SCRIPT_DIR/scripts"

usage() {
  cat <<'EOF'
Usage: ./rdna.sh <engine> [args...]

Engines:
  hipfire        GPU (ROCm) - hipfire server
  llama_rocm     GPU (ROCm) - llama.cpp server
  llama_vulkan   GPU (Vulkan) - llama.cpp server
  radiance       GPU (HIP) - radiance server
  fastflowlm     NPU (XDNA2) - FastFlowLM server
  openflowlm     NPU (XDNA2) - OpenFlowLM server
  openwebui      Web UI (frontend + OpenAI proxy) for a running backend
  searxng        SearXNG metasearch (standalone)

Utilities:
  check          shell hygiene: shfmt + shellcheck over all *.sh (docker)

Examples:
  ./rdna.sh llama_vulkan        interactive model menu
  ./rdna.sh llama_vulkan 3      serve model #3 from the menu
  ./rdna.sh help                show this help
EOF
}

engine="${1:-help}"
[ $# -gt 0 ] && shift

case "$engine" in
help | -h | --help)
  usage
  exit 0
  ;;
check)
  target="$SCRIPTS_DIR/check.sh"
  if [ ! -x "$target" ]; then
    echo "rdna.sh: internal error: $target is missing or not executable" >&2
    exit 1
  fi
  exec "$target" "$@"
  ;;
hipfire | llama_rocm | llama_vulkan | radiance | fastflowlm | openflowlm | openwebui | searxng)
  target="$SCRIPTS_DIR/run_${engine}.sh"
  if [ ! -x "$target" ]; then
    echo "rdna.sh: internal error: $target is missing or not executable" >&2
    exit 1
  fi
  exec "$target" "$@"
  ;;
*)
  echo "rdna.sh: unknown engine: $engine" >&2
  echo >&2
  usage >&2
  exit 1
  ;;
esac
