# AGENTS.md

User-facing overview (engines, quick start, ports, hardware basics, `DAEMON`,
model selection): see `README.md`. Maintenance notes: `MAINTENANCE.md`.

## Repo layout rule
Engine source lives in gitignored subdirectories that are re-cloned
automatically if missing — never commit changes into `hipfire/`,
`llama.cpp/`, `radiance/`, `FastFlowLM/`, `OpenFlowLM-Next/`, or `open-webui/`.
`./rdna.sh <engine>` dispatches to `scripts/run_<engine>.sh`; the scripts in
`scripts/` can also be invoked directly.

## Hardware preflights (enforced in common.sh, exit 1)
- GPU id from `/sys/class/drm/card0/device/device`: `0x1114` = gfx1152,
  `0x7551` = gfx1201. Any other id stops **every** engine, even if it might
  support the hardware. On success `require_gpu` sets global `GPU_ARCH` to
  the detected architecture.
- Memory expectations per card:
  - **gfx1152**: 64 GB unified memory, 32 GB reserved at boot as VRAM
    (the remainder is host RAM shared with the APU).
  - **gfx1201**: 32 GB dedicated VRAM + 128 GB system RAM (host-pool
    spillover budget).

## Tuning knobs (env overrides)
- llama.cpp server (`common.sh` `run_llama_server`): `LLAMA_PARALLEL`, `LLAMA_REASONING_EFFORT`, `LLAMA_FA`, `LLAMA_CTK`, `LLAMA_CTV`, `LLAMA_BATCH_SIZE`, `LLAMA_UBATCH_SIZE`.
- llama.cpp per-model extra flags (`common.sh` `MODEL_EXTRA_ARGS`, set in
  `select_llama_model`, keyed by GGUF filename, word-split): appended to the
  serve command for that model. Qwen4-35B-A3B (both variants) needs
  `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` to keep its
  per-layer token embeddings on the CPU.
- hipfire: `HIPFIRE_MAX_SEQ`, `HIPFIRE_IDLE_TIMEOUT`. `HIPFIRE_MAX_SEQ` is
  empty by default (no `--max-seq` flag): an explicit max-seq must fit whole
  at load or the load is refused, so the engine's automatic context sizing
  (min model window, measured card capacity) is the default; set it to pin a
  context. No `/dev/accel` (NPU) passthrough: hipfire's NPU trunk is
  hard-gated to gfx1151, inert on gfx1152. `HIPFIRE_KV_MODE`
  defaults to `q8` on gfx1152 (whose auto KV resolves to BF16, 2x the
  bandwidth cost of q8 on a bandwidth-bound APU); set it to override.
  `HIPFIRE_SPEC` passes through `serve --spec` (off|auto|ngram|mtp|dflash|
  dspark); empty = engine default. Qwen3.5-class models (ornith,
  qwen3.6:35b-a3b) ship an MTP head but `auto` stays AR, so
  `HIPFIRE_SPEC=mtp` is the opt-in.
- radiance: `RADIANCE_MAX_MODEL_LEN`, `RADIANCE_KV_CACHE_DTYPE`, `MAX_NUM_SEQS`,
  `GPU_HEADROOM_MIB` (emitted as `gpu-headroom-mib` under `memory:` — the key is
  refused anywhere else and the container exits at startup — default 160, the
  engine's own one-card fleet value, vs the engine default 96),
  `GPU_TARGETS` (RDNA kernel families to build; default the detected GPU via `GPU_ARCH`).
  Per-model context defaults (`MODEL_MAX_MODEL_LEN`) are the containers' training
  windows capped at 262144; Flash-Next is forced to `max-num-seqs: 1`.
  Inspect a `.rad` container with `rad-info`, which the image ships at
  `/opt/radiance/bin/rad-info` (not on the default PATH):
  `docker run --rm -v /models/rad:/models:ro --entrypoint /opt/radiance/bin/rad-info
  radiance:latest --meta /models/<name>.rad` prints the metadata table —
  `n_ctx_train` (the training context window), layers, heads, expert counts, rope
  settings. Use it before setting `max-model-len` or sizing the memory budget; the
  header layout on disk is not the checked-out `RadFileHeader` struct, so parsing
  `.rad` files by hand is not reliable. Other modes: `--vocab`, `--recipe`,
  `--profile N`, `-v` (every tensor), `--help`.
  In `DAEMON=1` mode the generated server YAML lives at a stable path
  (`.radiance-config.<model>` in `/models/rad`) instead of a temp file, so the
  detached container (and post-reboot restarts) keep mounting it; repeated model
  switches accumulate one file per model — delete stale ones by hand.
  Large MoE models (Qwen4-35B-A3B, Qwen3.8-Flash-Next) exceed one 32 GiB card, so their
  `.rad` entries set `placement: expert_tiered` + `host-pool-mib` (routed experts spill
  into a pinned host pool) and the trunk, vision and int8 KV cache stay resident. Qwen4's
  PLE n-gram table (19.07 GiB) tier is host-dependent: `ngram-placement: disk` on the
  32 GiB gfx1152 APU (read from the container file), overridden to `ngram-placement: auto`
  on the 128 GB gfx1201 box, whose RAM takes the table as a host copy at load instead of
  streaming it from the SSD. Flash-Next is expected to run on the gfx1201 box only: its
  `host-pool-mib` is raised 14000 -> 46000 there (the fleet/32 GiB-APU pool leaves 25.30 GiB
  of routed experts unplaceable and startup dies `DID NOT FIT`; the larger pool fits every
  expert in VRAM + pinned RAM, so no disk tier and no drive-paced decode. 46000 is the
  startup ledger's worst-case ask (44.68 GiB) plus a small margin — more only pins host RAM).
  Its `prefix-cache-mib` is 3072 (holds a full 262144-token session's KV; the 1024 default
  held 75360 tokens) and `checkpoint-dtype: bf16` halves the recurrent-state snapshot pins.
  `run_radiance.sh` refuses Flash-Next on gfx1152 outright (exit 1 right after the model is
  selected, before clone/build/download): the expert pool cannot place every routed expert on a
  32 GiB host at any context/sequence count.
- NPU context length: `OFLM_CTX_LEN` / `FLM_CTX_LEN`.
- NPU model list: FastFlowLM (`FLM_MODEL_LIST` + `FLM_CONFIG_PATH`) and
  OpenFlowLM (`OFLM_MODEL_LIST` + `OFLM_CONFIG_PATH`) both trim the served
  backend's `/v1/models` to the one selected model, so Open WebUI shows a single
  entry instead of the engine's whole catalog. `OFLM_MODEL_LIST` / `FLM_MODEL_LIST`
  point at a ready-made registry; otherwise each launcher derives a trimmed one
  from its engine's catalog for the served tag. In `DAEMON=1` mode the derived
  file lives at a stable path (`.flm-model-list.<tag>.json` /
  `.oflm-model-list.<tag>.json` in the repo root) and outlives the launcher:
  repeated model switches accumulate one file per tag with no automatic cleanup,
  and each running container bind-mounts its own file for its lifetime. Delete
  stale files by hand (`rm .flm-model-list.*.json`).
- Open WebUI: `OPENWEBUI_PORT` (host port for the UI + proxied API, default 3001),
  `OPENAI_API_BASE_URL` (upstream backend the webui proxies to, default
  `http://host.docker.internal:9931/v1`), `OPENAI_API_KEY`, `WEBUI_AUTH`
  (defaults to `false`: the webui and the backend it proxies are unauthenticated
  -- the launcher warns about this), `OPENWEBUI_SLIM` (build arg, default false
  -> slim requirements). The launcher also warns (without failing) when no
  backend is listening on the proxied port. The webui always leaves the launcher
  attached, so the bundled SearXNG runs detached (`--restart unless-stopped`)
  regardless of `DAEMON`.
- SearXNG (metasearch, the web-search backend for Open WebUI's RAG):
  `run_searxng.sh` runs it standalone (pulls `searxng/searxng:latest`, no
  build); `run_openwebui.sh` starts a SearXNG container automatically by
  default and wires `ENABLE_RAG_WEB_SEARCH` / `RAG_WEB_SEARCH_ENGINE=searxng` /
  `SEARXNG_QUERY_URL` at it. Both join a private docker network
  (`openwebui-net`); the webui reaches SearXNG at `http://searxng:8080`,
  the host port `SEARXNG_PORT` (default 8081) is for direct access only.
  Knobs: `SEARXNG_IMAGE`, `SEARXNG_PORT`, `OPENWEBUI_SEARXNG=0` (skip SearXNG,
  web search stays off), `SEARXNG_QUERY_URL` exported (use an external SearXNG,
  no container started; no container is stopped either -- run_searxng.sh's
  stale-container removal does not run). The generated settings file
  (`.searxng-settings.yml` in the repo root, gitignored: holds the random
  server secret; delete it to regenerate) enables the `json` search format
  that Open WebUI consumes and turns the limiter off (local single-user box --
  do not expose `SEARXNG_PORT` publicly with the limiter off). To verify the
  wiring after a run: the webui's Admin Panel -> Settings -> Web Search shows
  the query URL, or `curl "http://127.0.0.1:${SEARXNG_PORT}/search?q=test&format=json"`.

## Shared helpers (`common.sh`)
- `die` — shared error exit (preflights / validation).
- `DEFAULT_PORT` (9931) — single source of truth for the API port.
- `stop_server <name>` — idempotent stale-container removal before a fresh run.
- `require_free_port <port>` — fail early if the API port is taken.
- `run_mode_args` — the serve-step run flags: `DAEMON=1` detaches the container
  (`--restart unless-stopped -d`, survives host reboots), default stays
  foreground/`--rm`. Every engine's serve step uses it, so `DAEMON=1` works
  uniformly across all launchers.
- `daemon_hint <name>` — post-run note on how to follow a detached container.
- `GPU_DEVICE_ARGS` — the `/dev/kfd` + `/dev/dri` + `seccomp=unconfined` docker
  flags shared by the three ROCm/HIP launchers (llama.cpp ROCm, hipfire, radiance).
- `clone_repo <dir> <url> [git-args...]` — idempotent clone used by every launcher.
- `trim_model_list` + `serve_npu` — the shared NPU serve flow (trimmed registry,
  NPU device passthrough, `DAEMON=1` handling) used by both NPU launchers.
- `ensure_searxng_image` + `searxng_settings_file` + `start_searxng` — the shared
  SearXNG flow (pull-once, generated settings with json format + secret, run)
  used by `run_searxng.sh` and the bundled SearXNG start in `run_openwebui.sh`.
- `deploy_llama` — shared clone -> build -> download -> serve flow for the two
  llama.cpp launchers (they only set backend-specific globals beforehand).

## Gotchas
- **GPU engines** need `/dev/dri` and `video`/`render` group membership.
  **Every ROCm/HIP engine also needs `/dev/kfd` + `--security-opt
  seccomp=unconfined`** — the shared `GPU_DEVICE_ARGS` array in `common.sh`
  (used by llama.cpp ROCm, hipfire and radiance) passes all three. No
  `--group-add` is needed: docker maps the container's root user to the host
  user's supplementary groups by default, and hipfire's entrypoint grants the
  host device GIDs itself before dropping to uid 1000. `/dev/dri` alone is not
  enough: ROCm enumerates agents through kfd, so a `/dev/dri`-only llama.cpp
  container logs `ggml_cuda_init: failed to initialize ROCm: no ROCm-capable
  device is detected` and then serves from the CPU (no error, just unusably
  slow). Vulkan (`run_llama_vulkan.sh`) is the one GPU launcher that only needs
  `/dev/dri`.
- **NPU engines** need the amdxdna driver + AMD XRT stack (`/dev/accel/accel0`)
  and run with `IPC_LOCK` + memlock ulimits. They compute on the NPU, not the
  GPU.
- First NPU builds are slow (OpenFlowLM compiles the mlir-aie toolchain).
  Caching markers: `OpenFlowLM-Next/.oflm-deb-built` (force with
  `OFLM_REBUILD=1`), `FastFlowLM/.flm-built` (force with `FLM_REBUILD=1`).
- hipfire builds with target `full` — `runtime` cannot be used because gfx1152
  is JIT-only and compiles kernels at serve time.
- Model locations: `/models/hipfire`, `/models/gguf` (llama.cpp),
  `/models/rad`, `/models/openflowlm`, `/models/fastflowlm`.
- **Mirror pushes of llama.cpp/radiance use SSH** (`git@github.com:...`,
  YubiKey agent): the stored PAT lacks the `workflows` scope, so any push
  whose commits touch `.github/workflows` (llama.cpp constantly) is rejected
  over HTTPS with "Unable to determine if workflow can be created or updated
  due to timeout". The `mirror` remotes carry a `pushurl` (SSH); the fetch
  URL stays HTTPS.

## Verify shell changes
`./scripts/check.sh` — runs `shfmt` (formats in place) and `shellcheck` over all
`*.sh` (repo root + `scripts/`) via docker. There is no test suite; this is the
only check. (Note: this host's shell wrapper passes glob-expanded arguments to
`docker run` already quoted, so check.sh does the globbing inside a busybox
container that mounts the docker CLI + socket.)