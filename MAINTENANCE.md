# Goal is to update the repositories.

Each of the repositories mentioned here have an origin and a mirror.
If the mirror remote does not exists, add it.

Process:
1. Fetch updates from origin
2. Review the changes and verify that they are compatible with the
   current shell script responsible to run the tool.
3. Fast forward to latest changes
4. Update the shell script to adapt to the changes if needed.
5. Update the mirror.

## Radiance

Origin:
- https://codeberg.org/StillDeadcode/radiance.git
Mirror:
- git@github.com:13pgeiser/radiance.git
Scripts:
- run_radiance.sh

## llama.cpp

Origin:
- https://github.com/ggml-org/llama.cpp.git
Mirror:
- git@github.com:13pgeiser/llama.cpp.git
Scripts:
- run_llama_rocm.sh
- run_llama_vulkan.sh

## hipfire

Origin:
- https://github.com/warpfront/hipfire.git
Mirror:
- git@github.com:13pgeiser/hipfire.git
Scripts:
- run_hipfire.sh


