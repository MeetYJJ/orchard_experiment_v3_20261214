#!/usr/bin/env python3
"""Replay recorded observations with production refinement; no ROS or hardware."""
import json
import time
from pathlib import Path
import numpy as np
import mujoco
from live_cloud_scene import load_model,LiveCloudScene
from simulation_model import MODEL, dynamic_model_path
from cloud_transport import unpack_points
from cloud_quality import filter_cloud,local_obstacle_cloud
from apple_reconstruction import supported_raw_points,clear_apple_region
from geometry_completion import distance_to_box


def main():
    root=Path(__file__).resolve().parents[2]
    backup=root/'backups/sphere_cloud_20261203_184427'
    snapshot=json.loads((backup/'scene.json').read_text())
    before=json.dumps(snapshot,sort_keys=True)
    models=[];results=[]
    for dynamic in (False,True):
        model=load_model(dynamic_model_path() if dynamic else MODEL)
        data=mujoco.MjData(model);scene=LiveCloudScene(model,data);scene.physics_enabled=dynamic
        began=time.perf_counter();scene.apply(snapshot,require_fresh=False)
        elapsed=time.perf_counter()-began
        raw=unpack_points(snapshot['obstacles'])
        assert not scene.environment_correction['sensor_origin_known']
        assert scene.environment_correction['reassigned_apple_points']==0
        corrected,cleared=clear_apple_region(raw,scene.observed_center,scene.observed_radius,scene.apple_clearance_m)
        assert scene.environment_correction['apple_region_cleared_points']==cleared
        corrected,filtered,_=local_obstacle_cloud(corrected,scene.observed_center,scene.observed_radius,
                                                scene.local_obstacle_range_m)
        local=supported_raw_points(corrected,filtered)
        assert np.all(np.linalg.norm(scene.obstacles-scene.observed_center,axis=1)<=scene.observed_radius+.10+1e-12)
        covered=np.zeros(len(local),bool)
        for box in scene.completion_boxes:
            center,half=box
            center,half=np.asarray(center),np.asarray(half)
            covered|=(np.abs(local-center)<=half+1e-10).all(1)
            clearance = 0. if box is scene.support_box else scene.apple_clearance_m
            assert distance_to_box(scene.sphere_center,center-half,center+half)>=scene.sphere_radius+clearance-1e-10
        assert covered.all(),'Measured local obstacle points were removed'
        assert len(scene.completed_target)==80
        assert np.allclose(np.linalg.norm(scene.completed_target-scene.sphere_center,axis=1),scene.sphere_radius)
        active=scene.voxel_bodies[:len(scene.completion_boxes)]
        assert (model.body_contype[active]==1).all()
        assert (model.body_conaffinity[active]==1).all()
        results.append(dict(dynamic=dynamic,build_ms=elapsed*1000,boxes=len(scene.completion_boxes),
                            local_measured_points=len(local),local_coverage=float(covered.mean()),
                            inferred_points=len(scene.completed_target),sphere_radius_m=scene.sphere_radius,
                            cleared_region_points=cleared,clearance_m=scene.apple_clearance_m,
                            correction=scene.environment_correction))
        models.append((model,data,scene))
    assert json.dumps(snapshot,sort_keys=True)==before
    for attr in ('sphere_center','completed_target','voxel_bodies'):
        assert np.array_equal(getattr(models[0][2],attr),getattr(models[1][2],attr))
    assert all(np.array_equal(a,b) and np.array_equal(c,d) for (a,c),(b,d) in zip(
        models[0][2].completion_boxes,models[1][2].completion_boxes))
    report=dict(mujoco=mujoco.__version__,source_unchanged=True,production_refinement=True,
                geometry_equal_between_viewer_and_dynamic_model=True,models=results,
                note='Frozen real clouds; absent camera origin is not guessed; no live GUI or hardware test')
    output=Path(__file__).with_name('reports')/'reconstructed_scene_validation.json'
    output.write_text(json.dumps(report,indent=2))
    print('PASS production geometry parity, 100% supported local observations covered, full sphere')


if __name__=='__main__':main()
