#!/usr/bin/env bash
# Use the binary installation's torch/Kit libraries and mpx_env's JAX.
set -euo pipefail
mpx_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
mpx_conda_prefix="${CONDA_PREFIX:-$HOME/miniconda3/envs/mpx_env}"
mpx_isaac_root="${MPX_ISAAC_SIM_ROOT:-$mpx_conda_prefix/isaac-sim}"
mpx_lab_root="${MPX_ISAAC_LAB_ROOT:-$mpx_repo_root/third_party/IsaacLab}"
export PYTHONPATH="" LD_LIBRARY_PATH="" PYTHONNOUSERSITE=1
set +u
source "$mpx_isaac_root/setup_conda_env.sh"
set -u
export ISAACLAB_PATH="$mpx_lab_root"
export PYTHONPATH="$mpx_repo_root/third_party/rsl_rl:$mpx_repo_root/projects/mpc_rl:$mpx_repo_root:$mpx_conda_prefix/lib/python3.10/site-packages:$PYTHONPATH"
export LD_PRELOAD="$mpx_isaac_root/kit/libcarb.so"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_enable_command_buffer=}"
export JAX_COMPILATION_CACHE_DIR="$mpx_repo_root/jax_cache/mpc_rl"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
export JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1
mpx_headless=false
for mpx_arg in "$@"; do
    if [[ "$mpx_arg" == "--headless" ]]; then
        mpx_headless=true
        unset DISPLAY
    fi
done
if [[ "$mpx_headless" == false && -n "${DISPLAY:-}" ]]; then
    for mpx_lib in libXau.so.6 libXdmcp.so.6 libxcb.so.1 libX11.so.6 libX11-xcb.so.1; do
        export LD_PRELOAD="/lib/x86_64-linux-gnu/$mpx_lib:$LD_PRELOAD"
    done
fi
exec "$mpx_conda_prefix/bin/python" "$@"
