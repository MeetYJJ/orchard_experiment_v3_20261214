# RML63-B MuJoCo 场景

当前工作区保留场景、原生碰撞检测和可视化，供后续重新设计抓取规划时使用。Viewer 可显示实际机械臂关节状态、苹果和环境观测。静态场景使用 `rml63b_mujoco_portable/rml63b.xml`。实时模式使用相机环境点云构建碰撞代理。

## 启动

在工程根目录启动静态 Viewer：

```bash
conda activate base
python simulation/mujoco/run_sim.py --contacts
```

需要实时视觉时，保持现有 GUI 和相机启动流程。在另一终端启动点云及关节状态桥接：

```bash
source /opt/ros/foxy/setup.bash
source install/setup.bash
/usr/bin/python3 simulation/mujoco/ros_trajectory_bridge.py
```

再使用 base 环境启动 Viewer：

```bash
conda activate base
python simulation/mujoco/run_sim.py --ros-bridge --contacts
```

桥接订阅 `/apple/target_cloud_observed`、`/scene/environment_cloud_observed` 和 `/mujoco/live_joint_states`。点云按采集时间戳转换到 `base_link`，与实机关节状态分别写入 `runtime/versioned/scene.json` 和 `runtime/versioned/live_arm.json`。Viewer 根据实测关节角更新模型，并用 MuJoCo 接触计算显示碰撞。

实时障碍物的局部空间滤波优先加载 `simulation/mujoco/native/libcloud_benchmark.so`。库缺失或无法加载时，默认记录一次警告并使用 Python 实现。用 `ORCHARD_OBSTACLE_FILTER=pcl` 要求原生库，用 `ORCHARD_OBSTACLE_FILTER=python` 恢复旧滤波器。重启相关 Viewer 或规划准备进程后生效。

如需重建原生库，从工程根目录运行。工程使用同一个已验证的 C++ 内核及系统 PCL。

```bash
cmake -S experiments/pointcloud_benchmark -B simulation/mujoco/native/build -DCMAKE_BUILD_TYPE=Release
cmake --build simulation/mujoco/native/build --target cloud_benchmark -j2
install -m 0755 simulation/mujoco/native/build/libcloud_benchmark.so simulation/mujoco/native/libcloud_benchmark.so
```

设置 `ORCHARD_TIMING_DIR` 后，每个接受的帧会写入 `T5_local_obstacle_filter` 事件，包含后端、原生内核毫秒数、点数和原始帧时间戳。Viewer 蓝点继续从空间代表点进行显示降采样，碰撞方盒继续使用原始支持点。候选碰撞仍读取按苹果归属校正的原环境观测。

相机与桥接运行在同一台 Jetson 时，视觉节点另外保存一份同帧 RGB-D 点云到 `runtime/versioned/observed_cloud_pair.npz`。如果两路 ROS 点云凑不成同一时间戳，桥接会读取该文件并使用原时间戳查询 TF。该通道保留全部原始 XYZ，仍使用现有场景有效期限，桥接日志中的 `transport=local_rgbd_cache` 表示使用了同机传输。更新此功能后需要重新启动视觉节点和点云桥接。

实时苹果默认显示橙红色实测点和黄色球心标记。Viewer 用 3 mm 体素选取原始测量点，最多绘制 128 个。用 `--apple-cloud-points 80` 可减少显示点，`--show-apple-fit` 可按需打开拟合球诊断。动力学回放仍显示运动中的物理苹果。

短时丢帧时，Viewer 最多保留距采集 5 秒的上一帧有效苹果显示。静止场景中球心波动不超过 2 mm、半径波动不超过 1 mm 且可见表面基本相同时，保留已有显示点。原始观测的 Viewer 校验仍使用 2 秒有效期。后台候选按目标请求、场景版本和观测流状态校验。

可使用 `--headless` 检查模型加载，使用 `validate_live_cloud.py` 回归点云接入及碰撞体更新。

### Viewer 图形会话检查

从 Jetson 已登录的桌面终端运行 Viewer。启动时会先验证继承的图形环境。若验证失败，会从当前用户的活动桌面会话查找可用显示，并用一个隐藏 GLFW 窗口验证 OpenGL 上下文。Wayland 会话可使用 GLFW 支持的 Wayland 后端，或通过该会话的 XWayland 使用 X11 后端。

```bash
conda activate base
python simulation/mujoco/run_sim.py --check-display
```

若显示套接字连接报 `EPERM`，请在能够访问 Jetson 桌面套接字的会话运行。若 GLFW 探测通过但 MuJoCo 窗口仍无法创建，启动日志会区分这两个步骤。同一用户在同一工作区只会启动一个 Viewer，关窗后即可重启。

## 抓取候选与点云碰撞过滤

实时 Viewer 使用 `--show-grasp-candidates` 或 `--valid-grasp-candidates-only` 时，只显示排名最高的一个无碰撞位姿。

```bash
python simulation/mujoco/run_sim.py --ros-bridge --contacts --show-grasp-candidates
```

桥接提供的苹果观测点、拟合球心和相机原点均使用米制 `base_link`，与当前 MuJoCo world 重合。采样以球心指向稳健可见面中心的向量为基准，观测不足时使用球心指向相机的方向，并在终端记录回退原因。每个方向上的箭头指向实际进给方向。

候选的深度由两根手指的碰撞盒远端面确定。当前模型两根手指各长 50.05 mm，实际指尖沿进给轴位于 TCP 前方 25.025 mm。候选以两指末端的中点对准球心，所以指尖从近侧表面进入的深度等于拟合半径。左上角显示该深度和指尖对齐误差。

Viewer、候选生成和碰撞检查共用同一帧拟合球的中心与半径。候选仍用可见点云确定初始进给方向，使用完整球体检查苹果遮挡侧的占据空间，并保留实测苹果表面约束。经相机射线深度和苹果实测邻点共同证实属于苹果的环境点归回苹果表面。紧邻苹果或落在拟合球内但归属不明的点仍作为障碍参与候选碰撞检查。

候选使用 MuJoCo 模型中的掌部、传动件及左右手指碰撞盒。终点和接近段均通过体素与定向盒相交测试，接近样本用半步位移覆盖样本间隔。终点仅允许两指内侧面接触。GUI 规划记录使用的苹果球心和半径。

Viewer 和 GUI 规划默认使用 B（C++ 空间哈希）查询当前场景的点和体素。底层复用 `experiments/pointcloud_benchmark/collision_query_optimization/libspatial_hash.so`，每份已验证的场景分别建索引。终点和接近段继续使用精确几何相交和净空计算。候选日志中的 `backend=B` 表示正式结果使用空间哈希。若原生库加载或建索引失败，日志会记录原因，当前帧改由 A 查询。

如需切回 A，在启动 Viewer 或 GUI 的终端中先执行 `export ORCHARD_COLLISION_QUERY_BACKEND=A`，让新进程及其规划子进程继承。执行 `unset ORCHARD_COLLISION_QUERY_BACKEND` 后再启动可恢复默认 B。历史 A/B 影子记录只在显式选择 A 并另设 `ORCHARD_SHADOW_DIR` 时启用。

如需在同一平台重建原生库，在项目根目录执行：

```bash
g++ -std=c++17 -O3 -fPIC -shared \
  experiments/pointcloud_benchmark/collision_query_optimization/spatial_hash.cpp \
  -o experiments/pointcloud_benchmark/collision_query_optimization/libspatial_hash.so
```

默认参数为 5 mm 体素、1 mm 膨胀、1 mm 安全距离和 30 mm 接近段，可通过 `--grasp-voxel-m`、`--grasp-inflation-m`、`--grasp-safety-m`、`--grasp-approach-m` 配置，参数单位为米。接近采样步长最大为体素边长的一半。

常规模式为 `BEST`。预览、GUI 仿真和真机 Plan Only 读取同一后台缓存。候选通过终点和接近段的碰撞检查后，按预抓取和抓取的六轴累计行程排序，行程相同优先使用最小净空更大的位姿。场景无有效候选时隐藏夹爪。`H` 隐藏或恢复，`D` 切换详情。

后台统一筛查 136 个位姿，使用 17 个进给方向和 8 个滚转角。Viewer 读取后台首选位姿。

需要比较候选或手动选择另一个已规划的候选时，使用 `--compare-grasp-candidates` 打开完整网格，默认进入 `FIVE`。按 `A` 切到 `ALL` 可查看全部候选。五候选模式保留初始接近方向，从原有采样方向中选出一组，使组内任意两条进给方向的最小夹角尽可能大。再为各方向选择差异较大的夹爪开合轴。五个候选保留原始碰撞分类，即使全部碰撞也可对比。左上角显示模式、当前候选编号和分类统计。

按 `V` 显示全部通过终点和接近段检查的绿色候选。在对比模式中按 `S` 进入 `STABLE`，只显示一个绿色候选。只要当前编号仍可行就优先保留该编号。指尖对齐误差小于 2 mm、旋转变化不超过 3° 且旧姿态在当前帧重新通过检查时，画面保持旧姿态。当前帧没有通过的候选或场景过期时，绿色夹爪消失。

其余快捷键适用于 `--compare-grasp-candidates` 对比模式。高亮候选更不透明。通过的候选显示实际夹爪碰撞盒，未通过的候选默认显示中点、进给方向、标签和可用的撞点。按 `D` 显示未通过候选的实体碰撞盒及详情，再按一次收起。标签依次给出 ID、倾角/方位角/滚转角、碰撞分类，以及终点距离 `E` 和接近段距离 `A`，单位为毫米。`--` 表示过滤器没有给出该阶段的最小距离。

| 颜色 | 分类 |
|---|---|
| 绿色 | `VALID`，终点与接近段通过 |
| 红色 | `ENDPOINT_COLLISION`，终点与环境或苹果发生禁止碰撞 |
| 黄色 | `APPROACH_COLLISION`，接近段发生禁止碰撞，细线表示接近段 |
| 紫色 | `UNKNOWN`，碰撞结果无法判定 |
| 灰色 | `OTHER`，其他拒绝原因 |

| 按键 | 功能 |
|---|---|
| `N` / `B` | 下一个 / 上一个候选，首尾循环 |
| `F` | 显示五个差异较大的候选 |
| `A` | 在 `ALL` 和 `SINGLE` 之间切换 |
| `V` | 仅显示通过的候选 |
| `S` | 稳定显示一个通过的候选 |
| `C` | 仅显示终点碰撞候选 |
| `P` | 仅显示接近段碰撞候选 |
| `U` | 仅显示无法判定的候选 |
| `H` | 隐藏或恢复候选 |
| `D` | 切换选中候选的详细碰撞信息 |
| `R` | 用当前有效点云重新生成候选并刷新碰撞结果 |

MuJoCo 原生 Viewer 也把 `N` 用作 Rendering → Island 的快捷键。开启后，默认透明的 XML 示意苹果 `apple_geom` 会被原生着色显示，其固定半径为 55 mm。关闭 Island 可恢复正常显示。实测点云拟合球和参与接触的 `apple_geom_collision` 使用拟合半径。

可加 `--debug-grasp-collisions` 在启动时开启详细信息。

通过过滤表示夹爪几何满足当前观测下的碰撞条件。接近段是夹爪几何检查，后续 IK 和整臂规划另行处理。以下验证同时使用人工碰撞用例和冻结实测 RGB-D。

```bash
python simulation/mujoco/validate_grasp_collision.py
```

无窗口验证将分类汇总和候选明细写入 `reports/grasp_collision_stage2/summary_visualization.json` 和 `candidates_visualization.json`。

### 冻结场景碰撞溯源

碰撞溯源使用保存的同帧点云、TF 和关节反馈。它保留生产首撞，并在独立 MuJoCo 数据中检查终点和接近段的各个夹爪部件。原始点索引对应桥接快照内的点数组。诊断结果不参与候选筛选。

```bash
conda activate base
python simulation/mujoco/collision_provenance.py
python simulation/mujoco/collision_provenance.py \
  --replay simulation/mujoco/reports/collision_provenance/frozen_capture.json \
  --candidate 103 --viewer
```

默认入口读取 `reports/cloud_occupancy_diagnosis/bridge_snapshots.tar.gz` 的第 099 帧，可用 `--archive`、`--frame` 指定其他记录。重放使用归档的模型、代码和阈值校验值，验证失败时报告无法复现。Viewer 中按 **N/B** 切换候选编号，**E/P** 切换终点和接近段，**J/K** 切换碰撞事件，**H** 隐藏或恢复诊断图元。实际窗口需要从 Jetson 桌面终端启动。

## 用 MoveIt 2 规划到绿色候选

GUI 的抓取任务区提供三个操作。规划仿真和单苹果抓取前需确认目标。

- **规划仿真**从后台读取已筛查并排序的候选，使用 MoveIt Plan Only 完成预抓取和进给两段规划。规划结果存入 `runtime/versioned/mujoco_gui_plan.json`，Viewer 校验本轮计划后执行完整动力学回放。
- **抓取苹果**和**一键自动抓取**使用已确认的单个苹果及同一候选缓存。当前 RealMan JSON 有时标轨迹执行仍处于 BLOCKED。

### GUI 与独立 Viewer

从部署目录启动 GUI。

```bash
cd /home/nvidia/orchard_experiment_v2
./run_gui.sh
```

相机通过 GUI 的「连接相机」按钮启动。关闭并重新打开 GUI 后，需要再次点击该按钮。

需要手动打开 Viewer 时，在另一终端运行下列命令。GUI 已负责启动场景桥和候选后台。

```bash
cd /home/nvidia/orchard_experiment_v2
/home/nvidia/miniconda3/bin/python simulation/mujoco/run_sim.py --ros-bridge --contacts --show-grasp-candidates
```

两种 Viewer 启动方式默认读取 `simulation/mujoco/runtime/versioned/`。隔离测试如需覆盖目录，给 GUI 和独立 Viewer 设置同一个绝对路径 `ORCHARD_SCENE_RUNTIME`。BEST 核对 GUI 与 Viewer 使用的目标、场景版本和位姿，并在确认目标后显示快照 ID。当前原始显示帧与候选同帧时显示 `CANDIDATE_READY_LIVE`，显示保留的上一份观测时标为 `CANDIDATE_LAST_VERIFIED`。未确认的候选显示 `CANDIDATE_PREVIEW_ONLY`。候选无倒计时。原始点云显示仍按其自身状态标注。

点击「抓取苹果」时，GUI 从已提交的最佳候选原子锁定预抓取和抓取位姿；JSON 任务在执行全程使用该份数据。后台可以继续更新最佳候选。候选由当前显示、待派发、执行中的引用保留，后台处理耗时和场景版本递增不会令执行中的候选过期。实际观测确认目标变化、碰撞撤销、控制器故障和人工停止仍由原有流程处理。仿真规划继续使用独立的 MoveIt 入口。

GUI 管理场景桥、候选后台和 Plan Only 进程。正常关闭时 GUI 终止子进程。GUI 意外退出时，Linux 会向受其管理的后台进程发送 SIGTERM。候选进程独占 `runtime/versioned/grasp_perception.lock`，进程退出即释放。后台输出写入同目录下的 `logs/scene_bridge.log`、`logs/resident_perception.log` 和 `logs/moveit.log`。候选错误日志包含阶段、目标请求和 traceback。

回放时 `P` 暂停或继续，`Esc` 中止。青色为实际 TCP 轨迹，紫色为规划预览。播放期间使用规划附带的冻结场景，退出回放后逐步恢复实机关节的显示同步。

回放使用六轴位置执行器、五次插值和逐步碰撞检查。两指通过模拟位置执行器限速闭合，检测到稳定的双指内侧接触后释放苹果的场景固定约束，由仿真接触力夹持苹果。碰撞、抓空或滑落会结束本轮并报告实际阶段。轨迹数据和逐步记录保存在 `simulation/mujoco/reports/trajectory_playback/`。手动 `R` 校验并选择计划候选后按 `Space`，仍可只检查六轴到达轨迹。

也可以在两个 Foxy 终端手动规划。

```bash
cd /home/nvidia/orchard_experiment_v2
source /opt/ros/foxy/setup.bash
ros2 launch simulation/mujoco/moveit/plan_only.launch.py
```

```bash
cd /home/nvidia/orchard_experiment_v2
source /opt/ros/foxy/setup.bash
/usr/bin/python3 simulation/mujoco/moveit/plan_grasp.py
```

客户端从同一次场景快照读取实测关节状态和点云。先比较绿色候选的终点与接近段中较小的障碍距离，优先选择净空大的姿态。净空相同时优先选择离当前 TCP 近的姿态。MoveIt 使用 OMPL `RRTConnect` 规划到候选最终 TCP。首选无法到达时，默认继续尝试下一候选，最多试三个。规划模型采用与 MuJoCo 一致的关节、TCP 和碰撞包络，场景包含现有障碍代理、观测地面和苹果碰撞球。起点及障碍来自该次快照，障碍覆盖以相机观测及已建代理为限。

规划结果写入 `simulation/mujoco/runtime/moveit_plan.json`，包含选中候选、关节轨迹和尝试结果。该入口只生成路径。可用 `--replay 场景文件 关节文件` 复算已保存的输入。安装路径为其他位置时，可用 `--mujoco-python` 指定 base 的 Python。

[离线路径样例](reports/moveit_offline_path.json)记录了同一冻结场景下通过 MoveIt 2/FCL 和 OMPL 验证的关节路径及 MuJoCo 复核结果。该样例仅含几何路点，实时入口负责调用 MoveGroup 生成带时间的轨迹。

### 验收已保存的轨迹

在 base 环境运行以下命令。验收离线执行，只读取轨迹并调用 MuJoCo 正向运动学和碰撞检测。

```bash
conda activate base
python simulation/mujoco/moveit/validate_trajectory.py
```

结果写入 `reports/moveit_trajectory_validation/`。报告分别检查 MoveIt 保存的路点，以及按路点中的位置、速度和加速度进行五次插值后的段内峰值。碰撞复核的采样间隔不超过 20 ms，相邻采样的任一关节位移不超过 0.01 rad。

新规划会把原始同步点云、起点关节反馈和碰撞几何校验值保存进 `moveit_plan.json`。旧轨迹可以用 `--scene` 和 `--joints` 提供原时间戳的输入。缺少对应点云时，仍会报告起终点、限位和自碰撞结果，环境、苹果接触及最小障碍间距标为未验证。命令退出码 `1` 表示验收失败，`2` 表示只有部分结果，`0` 表示全部通过。

若连续速度或加速度超限，可运行 `python simulation/mujoco/moveit/retime_trajectory.py`。该命令根据六轴连续峰值统一拉长时间，在最低所需系数之上保留至少 10% 余量，并按比例降低路点速度和加速度。原规划文件和关节几何路径保留。缩放结果与复核报告写入 `reports/moveit_trajectory_validation/`。没有原时间戳的点云时，碰撞报告标为 `UNKNOWN`，输出轨迹标为不可执行。

### 用 RealMan SDK 独立验证 IK

在 base 环境调用 [RealMan 离线算法接口](https://develop.realman-robotics.com/robot/apipython/classes/algo/)。工具读取候选 TCP，使用当前模型的 `Link6` 到 TCP 固定变换反算目标法兰位姿。它先比较三组关节姿态的 SDK 和 MuJoCo 正解，确认两者的法兰约定相容，然后用 `rm_algo_inverse_kinematics_all` 求解。返回的各支解会再做 MuJoCo 正解和关节限位校验，默认以现有规划中记录的起点作为种子。

```bash
conda activate base
python simulation/mujoco/moveit/validate_realman_ik.py
```

SDK 单独安装在目录中时，加 `--sdk-path <包含Robotic_Arm的目录>`。要验证准备文件中的绿色候选，可用 `--request <prepare_grasp_request.py的JSON输出>`，加 `--candidate-id` 可指定其中一个候选。默认报告为 `simulation/mujoco/reports/realman_ik_validation.json`。该工具只验证可达性，整臂路径和碰撞仍由现有规划流程检查。

### 独立查看 RealMan JSON 预览

以下命令用于只读预览，结果保存在 `reports/realman_json_preview.json`。

```bash
source /opt/ros/foxy/setup.bash
source install/setup.bash
/usr/bin/python3 simulation/mujoco/moveit/probe_realman_json.py
```

点云过滤参考 [GPD CloudSamples](https://github.com/atenpas/gpd_ros#3-using-advanced-messages) 和 [GraspNet ModelFreeCollisionDetector](https://github.com/graspnet/graspnet-baseline/blob/main/utils/collision_detector.py)。候选组织参考 [GPD](https://github.com/atenpas/gpd)、[GPG](https://github.com/atenpas/gpg)、[MoveIt Grasps](https://github.com/moveit/moveit_grasps)、[MoveIt Task Constructor](https://github.com/moveit/moveit_task_constructor) 和[苹果抓取位姿估计论文](https://doi.org/10.3390/s20195670)。

