#!/usr/bin/env bash
set -eo pipefail

if [[ "${ORCHARD_ARM_ENABLE:-}" != "YES" ]]; then
  echo "未启动机械臂。确认急停、工作区、Home 位姿和夹爪安全后执行：" >&2
  echo "ORCHARD_ARM_ENABLE=YES /home/nvidia/orchard_experiment/run_arm_stack.sh" >&2
  exit 2
fi

source "$(dirname "$0")/setup_env.sh"
set -u

ORCHARD_ARM_IP="${ARM_IP:-192.168.1.18}"
ORCHARD_ARM_PORT="${ARM_PORT:-8080}"

ping -c 1 -W 1 "$ORCHARD_ARM_IP" >/dev/null
nc -z -w 2 "$ORCHARD_ARM_IP" "$ORCHARD_ARM_PORT"

echo "机械臂网络已通过。即将连接控制器，并按配置启用工具端 24V/控制器内置夹爪协议。"
echo "start_on_target=false；本脚本本身不会调用 home、run_once 或 start。"
exec ros2 launch orchard_picker orchard_picker.launch.py \
  config:="$(dirname "$0")/orchard_picker/config/picker_params.yaml"
