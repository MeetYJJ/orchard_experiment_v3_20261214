# 苹果采摘完整复现实验（本机整合版）

完整的日常操作、安全要求、采摘步骤和故障排查请阅读：

```text
/home/nvidia/orchard_experiment/苹果采摘系统使用手册.md
```

## 已确定的实际工程

本机成功实验不是只运行 `T930 V1.0/orchard_picker` 旧目录，而是由以下三部分组合：

- `/home/nvidia/yoloros2_ws`：RealSense + YOLO/ByteTrack，发布苹果三维坐标。
- `/home/nvidia/ros2_ws/src/orchard_picker`：睿尔曼 TCP 驱动、TF、夹爪和采摘状态机。
- `/home/nvidia/vision/hand_eye_calibration-main`：生成 `tool0 -> camera_link` 手眼矩阵；结果已写入 `picker_params.yaml`。

数据链路：

```text
D405 RGB/Depth -> YOLO/ByteTrack -> /apple/target_point (camera_link)
-> base_link -> tool0 -> camera_link TF -> base_link 目标
-> 预抓取 -> 抓取 -> 夹紧 -> J6 扭转 -> 回撤 -> Home -> 松爪
```

## 2026-09-16 本机验证结果

- 两个 ROS2 工作空间均可成功编译。
- `visionyolo` 环境可导入 ROS2、CUDA PyTorch、Ultralytics 和 OpenCV。
- YOLO 权重存在，类别为 `{0: 'apple'}`。
- 原 pip `pyrealsense2 2.55.1` 与相机不兼容；已构建并验证 2.57.7，本目录脚本会优先加载它。
- D405 `123622270545` 可同时读取 640x480 彩色和深度帧。
- `/apple_positions` 已实测连续发布空数组及非空苹果坐标。
- `/apple/target_point` 已实测发布，例如：

  ```text
  frame_id: camera_link
  x: -0.3131094
  y: -0.1895734
  z:  0.4135000 m
  ```

- 历史 ROS 日志中至少有 15 次 `picker state: DONE`；日志包含控制器连接、24V、Modbus、静态 TF，以及完整的九阶段采摘状态序列。
- 当前机械臂 `192.168.1.18:8080` 不通：所有有线网口为 DOWN，路由错误地走 Wi-Fi。因此当前只完成了真实视觉链路复测，不能安全执行本次机械臂动作。
- 当前只枚举到一台 D405；另一台曾出现后掉线，需要检查 USB 线、供电或接口。

## 1. 统一环境

每个终端首先执行：

```bash
source /home/nvidia/orchard_experiment/setup_env.sh
```

不要直接使用 base 环境的 Python 3.13。ROS2 Foxy 与本项目使用 `visionyolo` 的 Python 3.8。

## 2. 编译

```bash
source /home/nvidia/orchard_experiment/setup_env.sh
cd /home/nvidia/yoloros2_ws
colcon build --packages-select apple_interfaces apple_vision

cd /home/nvidia/ros2_ws
colcon build --packages-select orchard_picker
```

编译后重新 `source /home/nvidia/orchard_experiment/setup_env.sh`。

## 3. 上机前只读检查

```bash
/home/nvidia/orchard_experiment/check_readiness.sh
```

必须看到相机、模型、三个 ROS2 包、机械臂 ping 和 TCP 8080 全部通过。若有两台 D405，先确认哪一台安装在机械臂末端，再记录其序列号。

机械臂应通过有线网口与本机直连。项目默认：

```text
本机:   192.168.1.100/24
机械臂: 192.168.1.18
端口:   8080
```

## 4. 启动真实视觉（不运动机械臂）

终端 A：

```bash
/home/nvidia/orchard_experiment/run_vision.sh
```

多相机时指定眼在手上的 D405：

```bash
CAMERA_SERIAL=实际序列号 /home/nvidia/orchard_experiment/run_vision.sh
```

需要本地图形窗口时可加 `SHOW_IMAGE=true`；默认关闭，适合稳定联调。

终端 B 验证：

```bash
source /home/nvidia/orchard_experiment/setup_env.sh
ros2 topic hz /apple_positions
ros2 topic echo /apple_positions
ros2 topic echo /apple/target_point
```

`/apple_positions` 即使没有苹果也应持续发布空数组；`/apple/target_point` 只在检测到有效深度的苹果时发布。

## 5. 启动机械臂栈（仍不自动执行采摘）

先完成以下人工确认：急停可用、人员离开工作区、Home 位姿正确、工作空间边界正确、夹爪供电和安装正确。

当前配置的关键值在：

```text
/home/nvidia/ros2_ws/src/orchard_picker/config/picker_params.yaml
```

注意：当前 `home_joint_deg` 是 `[0.5, -90, 90, -6, 90, 85]`，与旧 README 中的早期安全姿态不同；必须以示教器现场确认，不能仅凭旧文档。

终端 C：

```bash
ORCHARD_ARM_ENABLE=YES /home/nvidia/orchard_experiment/run_arm_stack.sh
```

该脚本先检查 ping 和 TCP 8080，然后启动驱动、动态 TF、静态手眼 TF 和任务状态机。它会按当前配置启用工具端 24V 和夹爪 Modbus，但不会调用运动服务；`start_on_target` 保持 `false`。

## 6. 运动前检查 TF 与目标

终端 D：

```bash
source /home/nvidia/orchard_experiment/setup_env.sh
ros2 topic echo /rm_json_bridge/connected
ros2 topic echo /pick_task_manager/state
ros2 topic echo /pick_task_manager/target_in_base
ros2 run tf2_ros tf2_echo base_link camera_link
```

确认：

- 驱动已连接 `192.168.1.18:8080`；
- TF 链为 `base_link -> tool0 -> camera_link`；
- `target_in_base` 与现场苹果位置相符；
- 目标在配置的工作空间内；
- 没有残留或跳变目标。

## 7. 人工确认后执行一次采摘

以下命令会让机械臂和夹爪真实运动：

```bash
ros2 service call /pick_task_manager/run_once std_srvs/srv/Trigger "{}"
```

预期状态：

```text
OPEN_GRIPPER -> MOVE_PRE_GRASP -> MOVE_GRASP -> CLOSE_GRIPPER
-> TWIST_J6 -> RETREAT -> HOME -> RELEASE_GRIPPER -> DONE
```

如需中止：

```bash
ros2 service call /pick_task_manager/abort std_srvs/srv/Trigger "{}"
```

注意：配置中 `return_home_on_failure: true`，失败恢复也可能使机械臂运动。不要用“无目标时试调用 run_once”的方式测试安全性。

## 关键参数与证据

- 视觉参数：`/home/nvidia/yoloros2_ws/src/apple_vision/config/apple_detector.yaml`
- 机械臂/夹爪/TF 参数：`/home/nvidia/ros2_ws/src/orchard_picker/config/picker_params.yaml`
- 手眼矩阵：

  ```text
  R = [[-0.86744386,  0.49747774,  0.00755313],
       [-0.49750175, -0.86746150, -0.00159558],
       [ 0.00575829, -0.00514177,  0.99997020]]
  t = [-0.02051589, 0.09609254, 0.03490346] m
  ```

- 一次完整历史运行证据：
  `/home/nvidia/.ros/log/python3_4106176_1780890413077.log`
- 同次驱动连接证据：
  `/home/nvidia/.ros/log/python3_4106170_1780890412988.log`
- 同次静态 TF 证据：
  `/home/nvidia/.ros/log/python3_4106174_1780890413004.log`

## 当前剩余阻塞项

1. 接好机械臂网线并把实际有线接口配置为 `192.168.1.100/24`，确保到 `192.168.1.18:8080` 可达。
2. 检查掉线的第二台 D405；若两台都使用，必须通过 `CAMERA_SERIAL` 固定眼在手相机。
3. 用示教器确认当前 Home、速度、J6 扭转 180 度和工作空间边界。
4. 完成以上条件后，才进行本次真实运动复测。
