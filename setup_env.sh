#!/usr/bin/env bash

# Source this file in every terminal used by the orchard-picking experiment.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "请使用: source $(dirname "${BASH_SOURCE[0]}")/setup_env.sh" >&2
  exit 2
fi

ORCHARD_CONDA_SETUP=/home/nvidia/miniconda3/etc/profile.d/conda.sh
ORCHARD_REALSENSE_RELEASE=/home/nvidia/vision/librealsense-2.57.7/build-python38/Release

for orchard_required_path in \
  "$ORCHARD_CONDA_SETUP" \
  /opt/ros/foxy/setup.bash \
  "$(dirname "${BASH_SOURCE[0]}")/install/setup.bash" \
  "$ORCHARD_REALSENSE_RELEASE/pyrealsense2.cpython-38-aarch64-linux-gnu.so"; do
  if [[ ! -e "$orchard_required_path" ]]; then
    echo "缺少运行文件: $orchard_required_path" >&2
    return 1
  fi
done

source "$ORCHARD_CONDA_SETUP"
conda activate visionyolo
source /opt/ros/foxy/setup.bash
source "$(dirname "${BASH_SOURCE[0]}")/install/setup.bash"
orchard_project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$orchard_project_root/install_json_grasp/local_setup.bash" ]]; then
  source "$orchard_project_root/install_json_grasp/local_setup.bash"
fi
if [[ -f "$orchard_project_root/install_validated_pick/local_setup.bash" ]]; then
  source "$orchard_project_root/install_validated_pick/local_setup.bash"
fi

# The pip pyrealsense2 2.55.1 package fails with this machine's D405 cameras.
# Prefer the locally built 2.57.7 binding and its matching shared library.
export PYTHONPATH="$orchard_project_root:$ORCHARD_REALSENSE_RELEASE${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$ORCHARD_REALSENSE_RELEASE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# All ROS 2 nodes in this experiment run on this computer. A caller can set 0
# before sourcing when remote ROS 2 discovery is intentionally required.
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

echo "orchard environment: Python=$(python --version 2>&1), ROS_DISTRO=$ROS_DISTRO, ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
