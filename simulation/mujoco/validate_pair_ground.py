#!/usr/bin/env python3
"""Exact-stamp pairing and recorded live-floor native collision regression."""
import json
from pathlib import Path
from types import SimpleNamespace as Obj
import time
import numpy as np
import mujoco
from cloud_pairing import CloudPairs,stamp_ns
from cloud_transport import unpack_points
from cloud_quality import filter_cloud
from observed_ground import estimate_ground,plane_height
from live_cloud_scene import load_model,LiveCloudScene
from simulation_model import MODEL


def item(stamp):
    return dict(message=Obj(header=Obj(stamp=Obj(sec=stamp//1000000000,nanosec=stamp%1000000000))),
                monotonic=time.monotonic())


def main():
    pairs=CloudPairs(capacity=3)
    pairs.add('target',item(100));pairs.add('target',item(200));pairs.add('obstacles',item(100))
    first=pairs.pop();assert stamp_ns(first['target'])==stamp_ns(first['obstacles'])==100
    pairs.commit(100);pairs.add('obstacles',item(200));second=pairs.pop()
    assert stamp_ns(second['target'])==stamp_ns(second['obstacles'])==200
    pairs.commit(200);pairs.add('target',item(100));assert pairs.pop() is None
    for stamp in range(300,400):pairs.add('target',item(stamp))
    assert pairs.status()['target']['count']==3
    pairs.add('obstacles',item(399));assert stamp_ns(pairs.pop()['target'])==399
    root=Path(__file__).resolve().parents[2]
    path=root/'backups/cloud_pair_floor_20261203_164204/scene_evidence.json'
    snapshot=json.loads(path.read_text());target=unpack_points(snapshot['target']);environment=unpack_points(snapshot['obstacles'])
    ground=estimate_ground(environment,float(np.median(target[:,2])))
    assert ground is not None and ground['position'][2]<-.5
    model=load_model(MODEL);data=mujoco.MjData(model);scene=LiveCloudScene(model,data)
    scene.refine_obstacles=False  # fixed historical coarse geometry for the mask regression
    scene.apple_clearance_m=0.  # historical pre-clearance policy for this negative fixture
    scene.local_obstacle_range_m=None  # original full-scene negative fixture
    before_joints=(model.jnt_pos.copy(),model.jnt_axis.copy(),model.jnt_range.copy())
    before_qpos=data.qpos[:8].copy()
    scene.apply(snapshot,require_fresh=False)
    floor=model.geom('ground_collision').id
    assert model.geom_contype[floor]!=0 and model.geom_conaffinity[floor]!=0
    assert np.allclose(data.geom_xpos[floor],ground['position'])
    assert np.array_equal(data.qpos[:8],before_qpos),'Floor refresh changed arm/finger posture'
    for field,original in zip(('jnt_pos','jnt_axis','jnt_range'),before_joints):
        assert np.array_equal(getattr(model,field),original)
    assert np.array_equal(scene.target,filter_cloud(target,.003,2,min_z=-2))
    assert (scene.target@np.asarray(ground['normal'])-np.dot(ground['position'],ground['normal'])).min()>.5
    # Native plane contact at the measured height, not at old z=0. The apple
    # placement here is a collision fixture only, never a grasp attachment.
    probe=mujoco.MjData(model)
    probe.qpos[:]=data.qpos
    probe.mocap_pos[:]=data.mocap_pos
    probe.mocap_quat[:]=data.mocap_quat
    radius=scene.sphere_radius
    point=np.array([.8,.3,float(plane_height(ground,[.8,.3]))])
    address=int(model.joint('apple_free').qposadr[0])
    probe.qpos[address:address+3]=point+np.asarray(ground['normal'])*(radius-.002)
    mujoco.mj_forward(model,probe)
    contacts=[c for c in probe.contact[:probe.ncon] if floor in (c.geom1,c.geom2)]
    assert contacts and any(c.dist<-.001 for c in contacts)
    report=dict(pair_interleaving_passed=True,late_frame_dropped=True,bounded_pair_queues=True,
                historical_scene_stamps=snapshot.get('source_stamps'),ground=ground,
                points_unchanged=True,fitted_apple_center=scene.sphere_center.tolist(),
                fitted_apple_radius_m=scene.sphere_radius,geometry_quality=scene.completion_metrics,
                ground_native_contact_distances_m=[float(c.dist) for c in contacts],
                note='Historical floor geometry and native ground contact')
    output=Path(__file__).with_name('reports')/'pair_ground_validation.json'
    output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
