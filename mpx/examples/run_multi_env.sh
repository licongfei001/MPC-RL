#!/usr/bin/env bash
# Use this environment's pip-installed CUDA libraries instead of inherited
# system CUDA / ROS / other Conda environments. Only the child is affected.
set -euo pipefail
mpx_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$mpx_repo_root"
exec env -u LD_LIBRARY_PATH python -m mpx.examples.multi_env "$@"
