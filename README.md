# rdna_engines

Run local LLM inference servers on AMD hardware (RDNA GPUs and Ryzen AI
XDNA2 NPUs) with a single command. Each engine runs in Docker, serves an
**OpenAI-compatible API**, and handles cloning, building, and model
downloading for you (idempotent — safe to re-run).

## Quick start

```bash
./rdna.sh help          # list engines
./rdna.sh llama_vulkan  # interactive model menu, then serving
./rdna.sh hipfire 3     # serve model #3 directly
```

## Engines

| Command       | Hardware   | What you get                          |
|---------------|------------|----------------------------------------|
| `hipfire`     | GPU (ROCm) | hipfire server                         |
| `llama_vulkan`| GPU (Vulkan)| llama.cpp server                      |
| `llama_rocm`  | GPU (ROCm) | llama.cpp server                       |
| `radiance`    | GPU (HIP)  | radiance server                        |
| `fastflowlm`  | NPU        | FastFlowLM server                      |
| `openflowlm`  | NPU        | OpenFlowLM server                      |
| `openwebui`   | —          | Web UI + proxy for a running backend   |
| `searxng`     | —          | SearXNG metasearch (standalone)        |

All engines serve on port **9931** by default; change it with `PORT=…`
or `PORT` in the environment. Run one inference engine at a time on the
default port.

## Hardware requirements

- **GPU engines**: supported AMD RDNA GPU (`gfx1152` or `gfx1201`), plus
  `/dev/dri` access and membership in the `video`/`render` groups.
- **NPU engines**: Ryzen AI (XDNA2) with the amdxdna driver and AMD XRT
  stack installed (`/dev/accel/accel0` present). NPU engines run on
  `gfx1152` machines only. Note: first NPU builds take a while.
- **openwebui**: no special hardware; it proxies an already-running
  backend engine.

## Choosing a model

Launchers show an interactive menu. You can also pass a numeric model
index as an argument (e.g. `./rdna.sh llama_rocm 2`) or override via the
`*_MODEL` environment variable.

## Open WebUI

`./rdna.sh openwebui` starts the Web UI (plus a bundled SearXNG for web
search) on port **3001** (`OPENWEBUI_PORT` to change). Start a backend
engine first; the UI lists its models automatically. Authentication is
disabled by default — don't expose the port publicly.

## Useful settings

- `PORT` — API port for inference engines (default `9931`).
- `DAEMON=1` — run the container detached so it survives terminal close
  and host reboots (e.g. `DAEMON=1 ./rdna.sh hipfire`).
- Per-engine tuning knobs (`LLAMA_*`, `HIPFIRE_*`, `RADIANCE_*`,
  `OFLM_*`, `FLM_*`, `OPENWEBUI_*`, `SEARXNG_*`) are documented in the
  scripts under `scripts/`.

## Verifying it works

Once serving, test with any OpenAI client:

```bash
curl http://127.0.0.1:9931/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "any", "messages": [{"role": "user", "content": "hi"}]}'
```