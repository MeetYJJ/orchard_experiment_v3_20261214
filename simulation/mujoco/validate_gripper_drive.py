#!/usr/bin/env python3
"""Force-limited symmetric finger motion under native integration."""
from pathlib import Path
import json
import numpy as np
import mujoco
from simulation_model import dynamic_model_path

m=mujoco.MjModel.from_xml_path(str(dynamic_model_path()));d=mujoco.MjData(m)
indices=[m.joint('finger_'+s+'_joint').qposadr[0] for s in ('left','right')]
controls=[m.actuator('finger_'+s+'_position').id for s in ('left','right')]
assert np.allclose(m.jnt_axis[m.joint('finger_left_joint').id],-m.jnt_axis[m.joint('finger_right_joint').id])
command=0.;max_speed=0
for _ in range(1500):
    previous=command;command=max(-.015,command-.006*m.opt.timestep)
    max_speed=max(max_speed,abs(command-previous)/m.opt.timestep)
    d.ctrl[controls]=command;mujoco.mj_step(m,d)
closed=d.qpos[indices].copy()
assert np.allclose(closed,-.015,atol=.0003)
assert max_speed<=.006001
assert np.max(np.abs(d.actuator_force[controls]))<=8.001
for _ in range(1500):
    command=min(0,command+.006*m.opt.timestep);d.ctrl[controls]=command;mujoco.mj_step(m,d)
opened=d.qpos[indices].copy();assert np.allclose(opened,0,atol=.0003)
report=dict(closed_qpos_m=closed.tolist(),opened_qpos_m=opened.tolist(),command_speed_m_s=max_speed,
            actuator_force_limit_N=8,opposite_joint_axes=True,physics_steps=3000)
Path('simulation/mujoco/reports/gripper_drive_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
