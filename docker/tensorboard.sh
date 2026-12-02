#!/usr/bin/env bash
set -euo pipefail

logdir=(--logdir "$MPX_TRAIN_LOG_ROOT")
for arg in "$@"; do
    case "$arg" in
        --logdir|--logdir=*|--logdir_spec|--logdir_spec=*)
            logdir=()
            break
            ;;
    esac
done

exec "$CONDA_PREFIX/bin/python" -m tensorboard.main "${logdir[@]}" "$@"
