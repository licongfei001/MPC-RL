#!/usr/bin/env bash
# Native MuJoCo + PyTorch + JAX. No Kit, AppLauncher, or Isaac Lab imports.
set -euo pipefail
mpx_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
mpx_prefix="${CONDA_PREFIX:-$HOME/miniconda3/envs/mpx_env}"
mpx_python="$mpx_prefix/bin/python"
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH=""
export PYTHONPATH="$mpx_repo_root/projects/mpc_rl:$mpx_repo_root:$mpx_prefix/lib/python3.10/site-packages"
unset LD_PRELOAD
# This machine reuses Isaac's PyTorch wheel, but none of the simulator libraries.
# A standalone environment with torch installed does not use this fallback.
if ! "$mpx_python" -c 'import importlib.util; assert importlib.util.find_spec("torch")' 2>/dev/null; then
    mpx_torch_bundle="${MPX_ISAAC_SIM_ROOT:-$mpx_prefix/isaac-sim}/exts/omni.isaac.ml_archive/pip_prebundle"
    export PYTHONPATH="$PYTHONPATH:$mpx_torch_bundle"
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_enable_command_buffer=}"
export JAX_COMPILATION_CACHE_DIR="$mpx_repo_root/jax_cache/mpc_rl"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
export JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1
exec "$mpx_python" "$mpx_repo_root/projects/mpc_rl/scripts/deploy_mujoco.py" "$@"
