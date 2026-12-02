#!/usr/bin/env bash
set -euo pipefail
mpx_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$mpx_repo_root"
mkdir -p third_party artifacts/mpc_rl
if [[ ! -d third_party/IsaacLab/.git ]]; then
    git clone --depth 1 --branch v1.4.1 https://github.com/isaac-sim/IsaacLab.git third_party/IsaacLab
fi
if [[ ! -d third_party/rsl_rl/.git ]]; then
    git clone --depth 1 --branch v2.2.4 https://github.com/leggedrobotics/rsl_rl.git third_party/rsl_rl
fi
[[ "$(git -C third_party/IsaacLab describe --tags --exact-match)" == v1.4.1 ]]
[[ "$(git -C third_party/rsl_rl describe --tags --exact-match)" == v2.2.4 ]]
mpx_rsl_patch="$mpx_repo_root/projects/mpc_rl/patches/rsl_rl_git_diff.patch"
if git apply --check --directory=third_party/rsl_rl "$mpx_rsl_patch" 2>/dev/null; then
    git apply --directory=third_party/rsl_rl "$mpx_rsl_patch"
elif ! git apply --reverse --check --directory=third_party/rsl_rl "$mpx_rsl_patch" 2>/dev/null; then
    echo "Cannot apply the RSL-RL git snapshot encoding fix to this checkout." >&2
    exit 1
fi
mpx_py=(bash projects/mpc_rl/scripts/python.sh)
"${mpx_py[@]}" -m pip freeze > artifacts/mpc_rl/before_pip.txt
ln -sfn "${MPX_ISAAC_SIM_ROOT:-${CONDA_PREFIX:-$HOME/miniconda3/envs/mpx_env}/isaac-sim}" third_party/IsaacLab/_isaac_sim
"${mpx_py[@]}" -m pip install -r projects/mpc_rl/requirements.txt
for mpx_extension in omni.isaac.lab omni.isaac.lab_assets omni.isaac.lab_tasks; do
    "${mpx_py[@]}" -m pip install --no-deps --no-build-isolation -e "third_party/IsaacLab/source/extensions/$mpx_extension"
done
"${mpx_py[@]}" -m pip install --no-deps --no-build-isolation -e third_party/rsl_rl -e projects/mpc_rl
"${mpx_py[@]}" -m pip freeze > artifacts/mpc_rl/installed_pip.txt
