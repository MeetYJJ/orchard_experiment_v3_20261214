#!/usr/bin/env python3
"""Native contact tests, using temporary in-memory state only."""
from pathlib import Path
import json
import sys
import numpy as np
import mujoco
from collision_checker import CollisionChecker, ROBOT_BODIES

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'rml63b_mujoco_portable/rml63b.xml'


def main():
    assert sys.version_info[:2] == (3, 13), sys.version
    assert mujoco.__version__ == '4.0.1', mujoco.__version__
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    checker = CollisionChecker(model)
    mujoco.mj_forward(model, data)
    for body in ROBOT_BODIES:
        body_id = model.body(body).id
        assert any(model.geom_bodyid[i] == body_id and model.geom_contype[i] for i in range(model.ngeom)), body
    results = {'environment': sys.version, 'mujoco': mujoco.__version__, 'model_load': 'PASS', 'tests': []}
    # Controlled collision fixtures use MuJoCo temporary body offsets followed by
    # mj_forward. These exercise native broad/narrow phase and classifier,
    # independently of IK reachability. A fresh forward call restores poses.
    def fixture(label, first, second, category):
        mujoco.mj_forward(model, data)
        a = model.geom(first).id
        b = model.geom(second).id
        body_id = int(model.geom_bodyid[a])
        parent_id = int(model.body_parentid[body_id])
        original = model.body_pos[body_id].copy()
        desired = np.array([2, 2, -0.002]) if second == 'ground_collision' else data.geom_xpos[b].copy()
        delta = desired-data.geom_xpos[a]
        original_qpos = data.qpos.copy()
        if model.body(body_id).name == 'apple':
            address = model.joint('apple_free').qposadr[0]
            data.qpos[address:address+3] += delta
        else:
            model.body_pos[body_id] += data.xmat[parent_id].reshape(3,3).T @ delta
        mujoco.mj_forward(model, data)
        found = [c for c in checker.read(data) if {c.geom1,c.geom2} == {first,second}]
        assert found, label
        assert all(c.category == category for c in found), (label, found)
        if category == 'legal_grasp':
            assert not any(c.forbidden for c in found)
        else:
            assert any(c.forbidden for c in found)
        results['tests'].append({'name': label, 'result': 'PASS', 'category': category,
                                 'minimum_distance': min(c.distance for c in found),
                                 'forbidden': any(c.forbidden for c in found)})
        model.body_pos[body_id] = original
        data.qpos[:] = original_qpos
        mujoco.mj_forward(model, data)

    fixture('arm_ground', 'Link2_collision_3', 'ground_collision', 'environment')
    fixture('gripper_ground', 'finger_left_geom_collision', 'ground_collision', 'environment')
    for obstacle, link in [('obstacle_left_collision','Link3_collision_2'),
                           ('obstacle_back_collision','Link4_collision_3')]:
        fixture(link+'_'+obstacle, link, obstacle, 'environment')
    fixture('nonadjacent_self', 'Link5_collision_3', 'Link2_collision_3', 'self_collision')
    for side in ['left','right']:
        fixture('apple_'+side, 'apple_geom_collision', 'finger_'+side+'_geom_collision', 'legal_grasp')
    # Also exercise collision detection with physically consistent articulated
    # body transforms from joint samples, without relocating any world geometry.
    rng=np.random.default_rng(63)
    found_categories=set()
    for _ in range(500):
        data.qpos[:6]=rng.uniform(model.jnt_range[:6,0],model.jnt_range[:6,1])
        mujoco.mj_forward(model,data)
        found_categories.update(c.category for c in checker.read(data) if c.forbidden)
    results['joint_pose_sampling']={'samples':500,'observed_forbidden_categories':sorted(found_categories)}
    mujoco.mj_resetData(model,data)
    mujoco.mj_forward(model,data)
    assert np.allclose(data.qpos,model.qpos0)
    print(json.dumps(results,indent=2))
    (ROOT/'simulation/mujoco/reports/collision_validation.json').write_text(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
