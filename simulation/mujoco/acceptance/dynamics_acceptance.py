#!/usr/bin/env python3
from pathlib import Path
import json
import sys

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM / 'moveit')]
import mujoco
import numpy as np
from trajectory_playback import TrajectoryPlayback, prepare_gui_trajectory
from live_cloud_scene import LiveCloudScene, load_model
from moveit.planning_model import ARM_JOINTS, FINGER_JOINTS, MODEL

for file in sys.argv[1:]:
    name = Path(file).stem
    prepared = prepare_gui_trajectory(Path(file), reports=Path('evidence') / name)
    model = load_model(MODEL, grasp_playback=True)
    data = mujoco.MjData(model)
    indices = [int(model.joint(joint).qposadr[0]) for joint in ARM_JOINTS + FINGER_JOINTS]
    data.qpos[indices] = prepared.report['start_rad_m']
    mujoco.mj_forward(model, data)
    player = TrajectoryPlayback(model, data, LiveCloudScene(model, data), prepared, full_grasp=True)
    player.start()
    phases = set()
    bilateral = 0
    max_penetration = 0.
    while player.state == 'RUNNING':
        player.step()
        phases.add(player.grasp.phase)
        bilateral += int(player.grasp.both_contacts)
        for contact in data.contact:
            if player.grasp.apple_geom in (contact.geom1, contact.geom2) and (
                    contact.geom1 in player.grasp.finger_boxes or contact.geom2 in player.grasp.finger_boxes):
                max_penetration = max(max_penetration, -contact.dist)
    summary = dict(status=player.state, phases=sorted(phases), bilateral_samples=bilateral,
                   max_finger_apple_penetration_m=max_penetration, carry_m=player.grasp.carried_m,
                   first_collision=player.first_collision)
    (prepared.directory/'grasp_acceptance.json').write_text(json.dumps(summary, indent=2))
    print(name, summary, prepared.directory, flush=True)
