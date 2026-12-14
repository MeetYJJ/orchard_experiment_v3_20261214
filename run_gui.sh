#!/usr/bin/env bash
set -eo pipefail

source "$(dirname "$0")/setup_env.sh"
set -u

cd "$(dirname "$0")"
export ORCHARD_SCENE_RUNTIME="${ORCHARD_SCENE_RUNTIME:-$PWD/simulation/mujoco/runtime/versioned}"
exec python main.py

