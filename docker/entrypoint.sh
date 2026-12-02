#!/usr/bin/env bash
set -euo pipefail

if [[ "${ACCEPT_EULA:-}" != Y ]]; then
    echo 'Review the NVIDIA Omniverse License Agreement and pass -e ACCEPT_EULA=Y when running the container.' >&2
    echo 'https://docs.omniverse.nvidia.com/app_isaacsim/common/NVIDIA_Omniverse_License_Agreement.html' >&2
    exit 1
fi

# Start training by default, and forward option-only commands to the same entry point.
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- bash projects/mpc_rl/scripts/python.sh projects/mpc_rl/scripts/train.py --headless "$@"
fi

exec "$@"
