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
# pinned host pool (placement: expert_tiered, MODEL_EXTRA below, sized for a 32 GiB host)
# and its n-gram table is read from the file, so the card holds the int8 trunk, the resident
# experts and the cache.
# Qwen4-35B-A3B (model_type qwen4_moe) is the Flash-Next architecture at hidden 2048 / 40 layers /
# 256 experts, served by the same qwen4exp plugin. Its rungs are IQR-V4 containers whose 19.07 GiB
# PLE n-gram table is read from the container file (ngram-placement: disk), so only the trunk, the
# vision tower and the cache need the card. Both rungs below fit one 32 GiB card fully resident
# (the repo sizes iq4r-v4 at ~21.5 GiB and iq5r-s-v4 at ~24.0 GiB of VRAM); the repo's own upper
# limit for a one-card fit is iq6r-s-v4, and nothing above it.
# IQ8R (data-free rotated int8) breaks that one-card ceiling: its 54.19 GiB container does not fit
# one 32 GiB card, so it is the tiered model of the family -- placement: expert_tiered with the
# overflow experts in a pinned host pool, the way Flash-Next runs here. It is published in its own
# repo (qwen4-35b-a3b-iq8r-rtn), a data-free export with the DFlash2-1215 drafter merged in.
CHOICES=(
  "qwen3.8-27b|qwen3.8-27b-iq4r-l-v4.rad"
  "qwen3.8-flash-next|qwen3.8-next-flash-iqr-v4.rad"
  "qwen4-35b-a3b-iq4r-v4|qwen4-35b-a3b-iq4r-v4-df2-1215.rad"
  "qwen4-35b-a3b-iq5r-s-v4|qwen4-35b-a3b-iq5r-s-v4-df2-1215.rad"
  "qwen4-35b-a3b-iq8r|qwen4-35b-a3b-iq8r-df2-1215.rad"
  "gemma4-12b|gemma4-12b-i8g.rad"
)
MENU_TITLE="radiance model selection (runs on the AMD Radeon GPU via HIP):"
MODEL_DEFAULT_INDEX=1 # qwen3.8-27b (IQ4R-L, 4.9 bits)
# label -> download URL, keyed by .rad filename; add entries for extra models.
declare -A MODEL_URLS=(
  ["qwen3.8-27b-iq4r-l-v4.rad"]="https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4/resolve/main/qwen3.8-27b-iq4r-l-v4.rad"
  ["qwen3.8-next-flash-iqr-v4.rad"]="https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4/resolve/main/qwen3.8-next-flash-iqr-v4.rad"
  ["gemma4-12b-i8g.rad"]="https://huggingface.co/keptn/gemma4-12b-i8g/resolve/main/gemma4-12b-i8g.rad"
  # StillDeadcode publishes every rung of this model in one repo (the "-df2-1215" suffix is the
  # bundled DFlash2 drafter repacked from the 1215 draft release, not a separate file; the repo's
  # containers are named accordingly). The single-rung community conversions (zihaomu, davetha)
  # are the same bytes as radiance's own validated export but predate the 2.6.0 container format.
  ["qwen4-35b-a3b-iq4r-v4-df2-1215.rad"]="https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4/resolve/main/qwen4-35b-a3b-iq4r-v4-df2-1215.rad"
  ["qwen4-35b-a3b-iq5r-s-v4-df2-1215.rad"]="https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4/resolve/main/qwen4-35b-a3b-iq5r-s-v4-df2-1215.rad"
  # IQ8R is the one qwen4-35b-a3b rung not in the iqr-v4 repo: its own repo publishes the single
  # data-free container (54.19 GiB) with the DFlash2-1215 drafter already merged.
  ["qwen4-35b-a3b-iq8r-df2-1215.rad"]="https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn/resolve/main/qwen4-35b-a3b-iq8r-df2-1215.rad"
)
# Serve keys beyond the generic max-model-len / max-num-seqs / kv-cache-dtype trio,
# keyed by .rad filename. The Flash-Next values are radiance's one-card fleet config
# (radiance/deploy/compose/tp1.radiance.yaml) with the host pool rescaled to this host.
# The RADIANCE_MAX_MODEL_LEN / MAX_NUM_SEQS env overrides still win over these defaults.
# Context windows are the containers' own training lengths (rad-info --meta, n_ctx_train), capped
# at 262144: qwen3.8-27b, qwen3.8-flash-next and gemma4-12b train at exactly 262144, so their
# entries below are the cap itself; the qwen4 rungs train at 1048576 and stop at 262144 because
# positions past the training window are extrapolated (radiance warns) and a 1M window costs ~5
# GiB of KV for prompts nobody sends. Flash-Next's 200000 was the fleet compose's value, not a
# limit: at max-num-seqs 1 the 262144 window fits the card with room to spare (see its MODEL_EXTRA
# comment). Models without an entry take the 262144 fallback below.
# Qwen4-35B-A3B: the 64k default is a comfort limit, not the ceiling. The int8 KV is only 5 KiB a
# token (10 of the 40 layers are full attention, 2 KV heads at head_dim 128, K and V), so 64k
# costs ~0.31 GiB and even the container's full 1M window costs ~5 GiB; the per-sequence
# linear-attention state is another ~63 MiB (radiance measures 1.97 GiB for 32 slots at tp 1).
# What actually binds is prefill latency, not memory: a 1M-token prompt is a long wait whatever
# the budget. 262144 (256k) is the useful step, and RADIANCE_MAX_MODEL_LEN=1048576 goes the whole
# way if you want it. One sequence by default: each extra sequence costs ~63 MiB of VRAM state
# plus its share of the KV.
declare -A MODEL_MAX_MODEL_LEN=(
  ["qwen3.8-next-flash-iqr-v4.rad"]=262144
  ["qwen4-35b-a3b-iq4r-v4-df2-1215.rad"]=262144
  ["qwen4-35b-a3b-iq5r-s-v4-df2-1215.rad"]=262144
  ["qwen4-35b-a3b-iq8r-df2-1215.rad"]=262144
)
declare -A MODEL_MAX_NUM_SEQS=(
  # Forced to 1 (single user): at 4 the fleet's value the per-sequence linear/conv state alone is
  # 882 MiB of the cache; at 1 it is ~230 MiB, and the freed VRAM goes to the experts and the KV
  # (radiance.log startup ledger). Raise it back only with a measured need for concurrency.
  ["qwen3.8-next-flash-iqr-v4.rad"]=1
  ["qwen4-35b-a3b-iq4r-v4-df2-1215.rad"]=1
  ["qwen4-35b-a3b-iq5r-s-v4-df2-1215.rad"]=1
  ["qwen4-35b-a3b-iq8r-df2-1215.rad"]=1
)
declare -A MODEL_EXTRA=(
  # INVARIANT: each value below is pasted verbatim into the YAML config and must
  # carry the 4-space indent of the models entry; changing the indent here would
  # break the generated config.
  # Fleet config is written for a 61-64 GB host; its 43000 MiB expert pool does not fit a 32 GiB
  # one. The amdgpu driver caps pinned memory at roughly RAM - RAM/64 - 1.5 GiB (~30.3 GiB here),
  # and the pool competes with prefix-cache-mib, the per-sequence recurrent state and the PLE
  # n-gram cache, so 14000 MiB leaves the host usable. Flash-Next's expert weight is ~112.5 GiB of
  # E4M3, so the pool holds only the hottest ~12% of it and decode reads the rest over the link;
  # that is the honest cost of the tiered route on this host, and radiance's own startup memory
  # ledger refuses the config outright above the pin cap.
  # ngram-placement is pinned to disk: Flash-Next's PLE n-gram table is 47.68 GiB, past the 32 GiB
  # card outright and past the pin cap (~118 GiB) on a host that already has anything else
  # pinned. Left at auto, the table's tier is decided by MemAvailable at load time: on a host with
  # enough RAM free (the 128 GB gfx1201 box) auto takes the RAM tier and maps the whole table into
  # host memory, which leaves nothing for the expert pool when another model still holds RAM (or an
  # earlier attempt of the same load left its pools pinned): auto then refuses the pool, and
  # startup dies with "DID NOT FIT ... the host pool is full" (radiance.log, 2026-12-25). Pinned
  # to disk the table never competes with the pool and the tier is host-independent: it is read
  # from the container file with io_uring (docs/DOCKER.md), which is what the menu comment above
  # has always described.
  # Do NOT add weights-disk-tier here to "fix" a DID NOT FIT: it makes startup pass, but the file
  # tier streams the 36.59 GiB of cold experts from the container per pass and radiance paces
  # every step by the drive -- measured 1.4 tok/s where the tiered config serves 70-80 (its own
  # startup report warns "weights-from-disk ... a step that needs them is paced by the drive",
  # radiance.log 2026-12-25). It is the tier for models larger than VRAM + RAM (qwen4-35b-a3b-iq8r
  # below); this model fits VRAM + pool + a host-tiered n-gram table -- provided the pool is the
  # 46000 MiB the gfx1201-host rewrite below raises it to (14000 leaves 25.30 GiB of routed
  # experts unplaceable; radiance.log 2026-12-26).
  # prefix-cache-mib: 3072 holds a full 262144-token session's KV (2718 MiB by the engine's own
  # ledger at kv-cache-dtype i8; the 1024 MiB default held 75360 tokens and warned that a longer
  # conversation keeps its first tokens in host memory and re-prefills past them once VRAM gives
  # them up -- radiance.log). The cache is host memory, not VRAM: at max-num-seqs 1 the pinned
  # total (46000 pool + 3072 cache + ~4 GiB checkpoint slots) stays far inside the ~118 GiB pin
  # cap. checkpoint-dtype: bf16 halves the per-slot checkpoint pins (~4 GiB at the auto 36 slots,
  # the fleet's own one-card setting); the live recurrent state stays f32.
  ["qwen3.8-next-flash-iqr-v4.rad"]="    placement: expert_tiered
    host-pool-mib: 14000
    ngram-placement: disk
    prefix-cache-mib: 3072
    num-speculative-tokens: 3
    max-num-batched-tokens: 4096
    checkpoint-interval: 4096
    checkpoint-dtype: bf16"
  # Qwen4-35B-A3B: both rungs are resident here (placement stays auto), so only the two host-side
  # tables need naming. The ngram-placement tier is host-dependent: the 32 GiB gfx1152 APU keeps
  # the 19.07 GiB PLE n-gram table on the SSD (ngram-placement: disk, read from the container
  # file), the 128 GB gfx1201 box has plenty of RAM for the table, so it copies it into host
  # memory at load (ngram-placement: auto: the card is out at this size, so auto takes the RAM
  # tier and never falls back to disk). checkpoint-slots: 32 caps the linear-attention
  # states radiance would otherwise pin in full: 320 auto slots are 19.8 GiB on this model at
  # tp 2 (1.97 GiB at tp 1) and at 0 the engine cannot resume a repeated prefix at all, which made
  # a 29K-token prefix cost 3.4 s to first token instead of 0.07 s (radiance docs/GUIDE.md).
  # num-speculative-tokens: this model accepts only depths 0, 1, 3 and 7 — depth 2 (and anything
  # else, e.g. 4) crashes it — and 3 gives the best decode throughput of those, with 0 (drafting
  # off) the slowest. The container ships the DFlash2 drafter (the "-df2-1215" suffix).
  ["qwen4-35b-a3b-iq4r-v4-df2-1215.rad"]="    ngram-placement: disk
    checkpoint-slots: 32
    num-speculative-tokens: 3"
  ["qwen4-35b-a3b-iq5r-s-v4-df2-1215.rad"]="    ngram-placement: disk
    checkpoint-slots: 32
    num-speculative-tokens: 3"
  # IQ8R: the one qwen4-35b-a3b rung that outgrows a 32 GiB card -- a 54.19 GiB container
  # (docs/QWEN4-35B.md, IQ8R-RTN), so the routed experts tier like Flash-Next's: overflow experts
  # spill into the pinned host pool, hot ones migrate into VRAM; the trunk, the vision tower and
  # the cache stay resident. Its own repo's two-R9700 serve config (tp: 2; tp omitted at tp 1)
  # backs the shape. The pool alone is not enough on a 32 GiB host: with 16000 MiB pinned, ~12 GiB
  # of experts still exceed VRAM + pool, and radiance refuses startup ("DID NOT FIT ... the host
  # pool is full") unless the file tier is enabled -- weights-disk-tier: true streams those cold
  # experts from the container on the SSD (docs/GUIDE.md), the intended config for a model larger
  # than VRAM + RAM. Decode reads only the experts each token routes to; prefill streams every
  # pooled layer's, which max-num-batched-tokens amortizes. Raise host-pool-mib further (the
  # driver's pin cap is ~RAM - RAM/64 - 1.5 GiB) only after freeing host RAM: the pool, the
  # prefix cache and the checkpoint pins all compete, and a host thread faulting on a swapped
  # page stalls the step. ngram-placement follows
  # the family rule: disk on the APU (the 19.07 GiB PLE table read from the container file),
  # auto on the 128 GB gfx1201 box (the conditional below rewrites it: the table never reaches
  # the card at this size, auto takes the RAM tier). checkpoint-slots: 32 caps the
  # linear-attention checkpoint pins as on the other qwen4 rungs. max-num-batched-tokens /
  # checkpoint-interval: Flash-Next's prefill chunking -- a prefill step copies every pooled
  # expert across the link once, so a longer step shares that copy among more tokens
  # (docs/GUIDE.md, Prefill Chunking). num-speculative-tokens: this container's DFlash2 drafter
  # takes depth up to 7; 3 is the family default (the sibling rungs' measured best).
  ["qwen4-35b-a3b-iq8r-df2-1215.rad"]="    placement: expert_tiered
    host-pool-mib: 16000
    weights-disk-tier: true
    prefix-cache-mib: 1024
    ngram-placement: disk
    checkpoint-slots: 32
    num-speculative-tokens: 3
    max-num-batched-tokens: 4096
    checkpoint-interval: 4096"
)
# Shared interactive menu mechanism (see common.sh); resolves MODEL_TAG from CHOICES.
# shellcheck source=./common.sh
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

# Preflight: Flash-Next cannot run on the gfx1152 APU -- not enough memory, at
# any context or sequence sizing. Its routed experts leave ~25.3 GiB unplaceable
# even with the host pool at the amdgpu pin cap (~30.3 GiB on a 32 GiB host);
# the 46000 MiB pool rewrite below exists only for the 128 GB gfx1201 box (see
# MODEL_EXTRA). Stop here -- before clone, build and download -- rather than let
# startup die with "DID NOT FIT". After select_model, because $MODEL_NAME (the
# .rad filename, not the menu label) is what it compares, and that is only set
# once a model is chosen.
if [ "$GPU_ARCH" = gfx1152 ] && [ "$MODEL_NAME" = "qwen3.8-next-flash-iqr-v4.rad" ]; then
  die "qwen3.8-flash-next does not fit the gfx1152 APU (32 GiB unified memory): the expert pool" \
    "cannot place every routed expert at any context or sequence count. Use the 128 GB gfx1201" \
    "host for this model, or pick another model from the menu."
fi

# Per-model serve defaults from the MODEL_* arrays above; the env overrides win.
# Qwen4-35B-A3B n-gram tier is host-dependent (see MODEL_EXTRA above): the gfx1201
# host has the RAM for the 19.07 GiB PLE table, the gfx1152 APU does not and keeps
# it on the SSD. Applied after select_model, so $GPU_ARCH is set.
if [ "$GPU_ARCH" = gfx1201 ] && [[ "$MODEL_NAME" == qwen4-35b-a3b-* ]]; then
  MODEL_EXTRA["$MODEL_NAME"]="${MODEL_EXTRA[$MODEL_NAME]//ngram-placement: disk/ngram-placement: auto}"
fi
# Flash-Next is only expected to run on the gfx1201 host (128 GB RAM): the 14000 MiB pool
# (sized for the 32 GiB APU) is too small even there -- the model's routed experts total
# ~58.3 GiB, of which the plan holds 20.40 GiB in VRAM and ~13.7 GiB in the pool, and the
# remaining 25.30 GiB fits neither ("DID NOT FIT ... the host pool is full and no
# --weights-disk-tier was given", radiance.log). The 128 GB box has the RAM: raise the pool
# past the startup ledger's worst-case out-of-VRAM expert ask (44.68 GiB), so every expert
# fits VRAM + pool -- no disk tier, and decode is not paced by the drive. The amdgpu pin
# cap here is ~RAM - RAM/64 - 1.5 GiB (~118 GiB); 46000 MiB pinned plus the disk-tiered
# n-gram's reclaimable page cache stays well inside it. The pool is 46000 rather than the
# 48000 it ran at: the ledger's worst-case ask is 44.68 GiB, so the extra ~3 GiB bought no
# placement headroom -- at max-num-seqs 1 it only pinned host RAM the engine's own
# host-mib ledger counts against everything else; the reclaim goes to VRAM (experts + KV).
MODEL_EXTRA["qwen3.8-next-flash-iqr-v4.rad"]="${MODEL_EXTRA["qwen3.8-next-flash-iqr-v4.rad"]//host-pool-mib: 14000/host-pool-mib: 46000}"
# IQ8R is the one qwen4-35b-a3b rung that cannot stay resident: its 54.19 GiB container spills the
# overflow routed experts into the pinned host pool. The pool size is pinned memory and competes
# with the PLE n-gram table the gfx1201 host's RAM also takes (ngram-placement: auto there,
# 19.07 GiB) and with the checkpoint pins; the amdgpu driver caps all pinned memory at
# RAM - RAM/64 - 1.5 GiB (~120 GiB on the 128 GB box, ~29 GiB on a 32 GiB APU), so the 14000 MiB
# pool fits both. The cold int8 experts the pool does not hold read over the link at decode.
# radiance's own default of 256 sequences cannot fit a 32 GiB card: the linear/conv state
# alone is ~290 MiB a sequence for qwen3.8-27b (74 GiB at 256) against a ~10.5 GiB
# vram_kv budget, so startup dies with "vram_kv does not fit its fixed costs". 1
# sequence (single user) keeps the fixed cost near 0.3 GiB; raise MAX_NUM_SEQS for
# concurrent requests (~290 MiB VRAM + ~1.5 GiB pinned host RAM each). Flash-Next is forced
# to 1 as well (MODEL_MAX_NUM_SEQS above): its per-sequence state was the fleet's 882 MiB at
# 4 sequences, ~230 MiB at 1, and the freed VRAM buys expert residency and KV. Its pool is
# 46000 MiB, see the rewrite above.
MAX_MODEL_LEN="${RADIANCE_MAX_MODEL_LEN:-${MODEL_MAX_MODEL_LEN[$MODEL_NAME]:-262144}}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-${MODEL_MAX_NUM_SEQS[$MODEL_NAME]:-1}}"

# 1. Clone radiance if not present (mirrors the llama.cpp clones, see common.sh)
clone_repo "$RADIANCE_DIR" "https://codeberg.org/StillDeadcode/radiance.git"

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
# In DAEMON=1 mode the container runs detached, so the file must outlive the
# launcher (and a post-reboot restart): use a stable per-model path instead of a
# temp file and skip the EXIT cleanup. Repeated model switches accumulate one
# file per .rad; delete stale ones by hand.
if [ "${DAEMON:-0}" = "1" ]; then
  CONFIG_FILE="$MODELS_DIR/.radiance-config.${MODEL_NAME%.rad}"
else
  CONFIG_FILE="$(mktemp -p "$MODELS_DIR" ".radiance-config.XXXXXX")"
  trap 'rm -f "$CONFIG_FILE"' EXIT
fi
cat >"$CONFIG_FILE" <<EOF
server:
  host: 0.0.0.0
  port: ${PORT}
memory:
# The engine's fleet ships 160 on its one-card configs (tp1/tp2.radiance.yaml) against the
# engine default of 96: at 96 the startup report shows the card settling ~200 MiB over the kept
# margin. The extra is left unclaimed on purpose -- for a tiered model it is speed (fewer expert
# evictions across the link); GPU_HEADROOM_MIB overrides. The key must sit under memory: -- the
# parser refuses it elsewhere ("gpu-headroom-mib belongs under memory: or a model") and the
# container exits at startup (radiance 2.x fleet config reader).
  gpu-headroom-mib: ${GPU_HEADROOM_MIB:-160}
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
# Radiance 2.12.1+ images run unprivileged (USER 65532); the upstream compose
# files override that with the host uid/gid plus the render/video device
# groups, which we mirror here. The host uid lets the server read the 0600
# config file above; the device groups grant /dev/kfd and /dev/dri access
# (pre-2.12.1 the container ran as root, which bypassed both checks). The GIDs
# come from the device nodes so unnamed groups work (this host has no `render`
# group; /dev/kfd's group is just a numeric GID).
KFD_GID=$(stat -c %g /dev/kfd) || die "cannot stat /dev/kfd -- is the ROCm driver loaded?"
DRI_GID=$(stat -c %g /dev/dri/card0) || die "cannot stat /dev/dri/card0"
# shellcheck disable=SC2046 # intentional word-splitting of the run-mode flags
docker run $(run_mode_args) --name radiance_server \
  --init \
  --ulimit memlock=-1:-1 \
  --user "$(id -u):$(id -g)" \
  --group-add "$KFD_GID" \
  --group-add "$DRI_GID" \
  "${GPU_DEVICE_ARGS[@]}" \
  -v "$MODELS_DIR":/models:ro \
  -v "$CONFIG_FILE":/config.yaml:ro \
  -p "$PORT:$PORT" \
  "$IMAGE_NAME" \
  --config /config.yaml
echo "OpenAI-compatible API: http://127.0.0.1:${PORT}/v1"
daemon_hint radiance_server
