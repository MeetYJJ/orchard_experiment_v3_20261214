#!/usr/bin/env bash
set -eo pipefail

orchard_root=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$orchard_root/setup_env.sh"
set -u

ORCHARD_SHOW_IMAGE="${SHOW_IMAGE:-false}"
ORCHARD_CAMERA_SERIAL="${CAMERA_SERIAL:-}"
ORCHARD_CONFIG="$orchard_root/apple_vision/config/apple_detector.yaml"

orchard_ros_args=(
  --ros-args
  --params-file "$ORCHARD_CONFIG"
  -p "show_image:=$ORCHARD_SHOW_IMAGE"
)
if [[ -n "$ORCHARD_CAMERA_SERIAL" ]]; then
  orchard_ros_args+=( -p "camera_serial:=$ORCHARD_CAMERA_SERIAL" )
fi

# Stop the entire camera process group before returning to the GUI.
orchard_vision_pid=""
orchard_launcher_pid=$BASHPID
orchard_vision_running() {
  kill -0 -- "-$orchard_vision_pid" 2>/dev/null || kill -0 -- "$orchard_vision_pid" 2>/dev/null
}

orchard_signal_vision() {
  # setsid may not have created the group yet when shutdown arrives.
  kill -"$1" -- "-$orchard_vision_pid" 2>/dev/null || kill -"$1" -- "$orchard_vision_pid" 2>/dev/null || true
}

orchard_cleanup() {
  local attempt
  trap - EXIT
  trap '' HUP INT TERM
  if [[ -z "$orchard_vision_pid" ]]; then
    return
  fi

  orchard_signal_vision INT
  for attempt in {1..20}; do
    if ! orchard_vision_running; then
      break
    fi
    sleep 0.1
  done
  if orchard_vision_running; then
    orchard_signal_vision TERM
    for attempt in {1..10}; do
      if ! orchard_vision_running; then
        break
      fi
      sleep 0.1
    done
  fi
  if orchard_vision_running; then
    orchard_signal_vision KILL
  fi
  wait "$orchard_vision_pid" 2>/dev/null || true
  orchard_vision_pid=""
}
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
trap orchard_cleanup EXIT

# The ROS entry-point generated during the system-Python build has a fixed
# /usr/bin/python3 shebang.  Run the node through the active visionyolo
# interpreter so torch, ultralytics and the RealSense binding are available.
if [[ "${ORCHARD_DENSE_CLOUD:-1}" == "1" ]]; then
  orchard_vision_command=(python "$orchard_root/simulation/mujoco/ros_dense_cloud_node.py")
else
  orchard_vision_command=(python -m apple_vision.apple_detector_node)
fi
setsid /usr/bin/python3 "$orchard_root/simulation/mujoco/gui_child.py" "$orchard_launcher_pid" \
  "${orchard_vision_command[@]}" "${orchard_ros_args[@]}" &
orchard_vision_pid=$!
set +e
wait "$orchard_vision_pid"
orchard_status=$?
exit "$orchard_status"
