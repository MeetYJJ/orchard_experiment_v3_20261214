#!/usr/bin/env bash
source /home/nvidia/orchard_experiment/setup_env.sh || exit 1
set -u

ORCHARD_ARM_IP="${ARM_IP:-192.168.1.18}"
ORCHARD_ARM_PORT="${ARM_PORT:-8080}"
orchard_failed=0

echo
echo "[1/4] Python/模型"
python - <<'PY' || orchard_failed=1
import os
import pyrealsense2 as rs
from ultralytics import YOLO

model_path = '/home/nvidia/vision/ultralytics-8.4.43/best26s.pt'
print('pyrealsense2:', rs.__file__)
print('model:', model_path, 'exists=', os.path.isfile(model_path))
model = YOLO(model_path)
print('classes:', model.names)
PY

echo
echo "[2/4] RealSense（只读枚举）"
python - <<'PY' || orchard_failed=1
import pyrealsense2 as rs

devices = list(rs.context().query_devices())
print('device_count:', len(devices))
for device in devices:
    print(
        device.get_info(rs.camera_info.name),
        'serial=' + device.get_info(rs.camera_info.serial_number),
        'firmware=' + device.get_info(rs.camera_info.firmware_version))
if not devices:
    raise SystemExit(1)
PY

echo
echo "[3/4] ROS2 包"
ros2 pkg prefix apple_vision || orchard_failed=1
ros2 pkg prefix apple_interfaces || orchard_failed=1
ros2 pkg prefix orchard_picker || orchard_failed=1

echo
echo "[4/4] 机械臂网络（只读）"
ip -brief address
ip route get "$ORCHARD_ARM_IP" || orchard_failed=1
if ping -c 1 -W 1 "$ORCHARD_ARM_IP" >/dev/null 2>&1; then
  echo "ping $ORCHARD_ARM_IP: OK"
else
  echo "ping $ORCHARD_ARM_IP: FAIL"
  orchard_failed=1
fi
if nc -z -w 2 "$ORCHARD_ARM_IP" "$ORCHARD_ARM_PORT"; then
  echo "TCP $ORCHARD_ARM_IP:$ORCHARD_ARM_PORT: OK"
else
  echo "TCP $ORCHARD_ARM_IP:$ORCHARD_ARM_PORT: FAIL"
  orchard_failed=1
fi

echo
if (( orchard_failed )); then
  echo "结论: 尚未满足完整上机条件；请按以上 FAIL 项修复。"
  exit 1
fi
echo "结论: 相机、模型、ROS2 包和机械臂网络均已就绪。"
