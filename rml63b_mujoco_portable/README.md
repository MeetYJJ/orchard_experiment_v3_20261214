# RealMan RML63-B portable MuJoCo model

This bundle contains the standalone RML63-B Reach model used by RL-Orchard.
It does not contain or connect to RealMan hardware interfaces.

## Contents

- `rml63b.xml`: MuJoCo MJCF model, 2 ms physics timestep.
- `assets/rml63b/*.stl`: base and Link1--Link6 meshes.
- `assets/rml63b/SOURCE.md`: mesh provenance and original hashes.
- `view_model.py`: portable viewer launcher.
- `inspect_model.py`: headless load/contract check.
- `requirements.txt`: tested Python dependency.

The MJCF uses relative mesh paths, so keep `rml63b.xml` and the `assets`
directory in this layout.

## Install and view

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python inspect_model.py
python view_model.py
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python inspect_model.py
python view_model.py
```

The viewer requires a working desktop OpenGL display. The headless inspection
script only loads the model and prints its joints, actuators, and TCP site.

## Model contract

- Robot: RealMan RML63-B, six revolute joints.
- Joints: `joint1` through `joint6`, radians.
- Position actuators: `position_joint1` through `position_joint6`.
- TCP site: `robot_end`, located 10 mm along Link6 local Z.
- Physics timestep: 0.002 seconds.
- This Reach model has no gripper or apple.

The source URDF was named `rm_63_b_description.urdf` in the
`rm_63_b_description` model package. The source URDF is not present in this
bundle; this bundle contains the MJCF actually loaded by RL-Orchard.

## 苹果抓取场景

`rml63b.xml` 已加入 `gripper_tcp`、左右手指、苹果球体、左侧障碍物和后方障碍物。`simulation/mujoco/run_sim.py` 默认加载此文件，并依次检查 8 个 J6 姿态的 MuJoCo 接触结果，优先选择旋转角度最小的无障碍姿态。
