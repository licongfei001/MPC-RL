#!/usr/bin/env bash
# Isaac Lab is not required.
set -euo pipefail
mpx_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mpx_isaac_root="${MPX_ISAAC_SIM_ROOT:-$HOME/.local/share/ov/pkg/isaac-sim-4.2.0}"
: "${CONDA_PREFIX:?Activate mpx_env (Python 3.10) before running this script}"
if [[ ! -f "$mpx_isaac_root/setup_conda_env.sh" ]]; then
    echo "Isaac Sim 4.2 not found: $mpx_isaac_root; set MPX_ISAAC_SIM_ROOT" >&2
    exit 1
fi
"$CONDA_PREFIX/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Isaac Sim 4.2 requires Python 3.10"'
# Drop inherited ROS / other Isaac Lab / other CUDA environment paths.
export PYTHONPATH=""
export LD_LIBRARY_PATH=""
export PYTHONNOUSERSITE=1
set +u
source "$mpx_isaac_root/setup_conda_env.sh"
set -u
export PYTHONPATH="$mpx_repo_root:$CONDA_PREFIX/lib/python3.10/site-packages:$PYTHONPATH"
export LD_PRELOAD="$mpx_isaac_root/kit/libcarb.so"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mpx_headless=false
for mpx_argument in "$@"; do
    if [[ "$mpx_argument" == "--headless" ]]; then
        mpx_headless=true
        unset DISPLAY
        break
    fi
done
if [[ "$mpx_headless" == false ]]; then
    # Conda Python's DT_RPATH can otherwise mix its Xlib with Kit's system
    # X11/XCB libraries, crashing native plugins during GUI initialization.
    # Select a consistent system stack before Python or Kit loads either one.
    mpx_system_x11=/lib/x86_64-linux-gnu
    for mpx_library in libXau.so.6 libXdmcp.so.6 libxcb.so.1 libX11.so.6 libX11-xcb.so.1; do
        if [[ ! -f "$mpx_system_x11/$mpx_library" ]]; then
            echo "Missing system X11 library: $mpx_system_x11/$mpx_library" >&2
            exit 1
        fi
        export LD_PRELOAD="$mpx_system_x11/$mpx_library:$LD_PRELOAD"
    done
fi
exec "$CONDA_PREFIX/bin/python" "$mpx_repo_root/mpx/examples/multi_env_issac.py" "$@"
