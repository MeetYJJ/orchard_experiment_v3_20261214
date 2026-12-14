#!/usr/bin/env python3
"""Compare the measured-pose gripper assembly using forward kinematics only."""
import argparse
from pathlib import Path
import math
import numpy as np
import mujoco

parser = argparse.ArgumentParser()
parser.add_argument('--before', action='store_true')
parser.add_argument('--view', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
folder = root / 'rml63b_mujoco_portable'
path = sorted(folder.glob('rml63b.before_mount_*.xml'))[-1] if args.before else folder / 'rml63b.xml'
model = mujoco.MjModel.from_xml_path(str(path))
data = mujoco.MjData(model)
degrees = [-111.237, 48.295, 116.928, -3.268, -73.377, 121.375]
for index, angle in enumerate(degrees, 1):
    data.qpos[model.joint('joint'+str(index)).qposadr[0]] = math.radians(angle)
mujoco.mj_forward(model, data)
print('MuJoCo', mujoco.__version__, 'file', path)
for name in ['Link6', 'gripper_tcp' if args.before else 'gripper_mount', 'finger_left', 'finger_right']:
    body = model.body(name)
    print(name, 'local', body.pos, 'local_quat_wxyz', body.quat,
          'world', data.xpos[body.id], 'world_rotation', data.xmat[body.id].reshape(3,3))
left = data.xpos[model.body('finger_left').id]
right = data.xpos[model.body('finger_right').id]
axis = (left-right)/np.linalg.norm(left-right)
print('opening_axis_world', axis, 'ground_angle_deg', math.degrees(math.asin(abs(axis[2]))))
if not args.before:
    tcp = model.site('gripper_tip_center')
    print('TCP local', tcp.pos, 'world', data.site_xpos[tcp.id])
    assert abs(axis[2]) < 1e-8
    assert np.allclose(model.body('gripper_mount').pos, 0)
if args.view:
    import time
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(.02)
