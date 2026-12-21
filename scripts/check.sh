#!/bin/bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

# The host shell passes glob-expanded arguments to `docker run` already
# quoted, so file arguments are produced by globbing inside a container.
# The shfmt/shellcheck images are distroless (no shell), so a busybox
# container with the docker CLI + socket mounted does the globbing and
# launches the lint containers itself.
DOCKER_BIN="$(command -v docker)"

exit_code=0

docker run --rm \
  --entrypoint /bin/busybox \
  -v "$DOCKER_BIN:/usr/bin/docker:ro" \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v "$REPO_DIR:$REPO_DIR" \
  busybox \
  sh -c "
    set -e
    docker run --rm --user \"\$(id -u):$(id -g)\" \
      -v '$REPO_DIR:$REPO_DIR' -w '$REPO_DIR' \
      mvdan/shfmt -i 2 -w '$REPO_DIR'/scripts/*.sh '$REPO_DIR'/*.sh
    docker run --rm \
      -v '$REPO_DIR:$REPO_DIR' -w '$REPO_DIR' \
      koalaman/shellcheck -x -P '$REPO_DIR/scripts' '$REPO_DIR'/scripts/*.sh '$REPO_DIR'/*.sh
  " || exit_code=1

exit $exit_code
