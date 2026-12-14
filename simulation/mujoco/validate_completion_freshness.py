#!/usr/bin/env python3
"""Offline geometric separation, display isolation and scene age."""
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import mujoco
from geometry_completion import sphere_from_cloud,complete_boxes,distance_to_box,uniform_sample
from scene_freshness import SceneError,scene_age
from live_cloud_scene import load_model,LiveCloudScene
from simulation_model import MODEL
from cloud_transport import unpack_points


def check_coverage(points,boxes):
    covered=np.zeros(len(points),bool)
    for position,half in boxes:
        covered|=(np.abs(points-position)<=np.asarray(half)+1e-10).all(1)
    assert covered.all(),int((~covered).sum())


def main():
    report={}
    rng=np.random.default_rng(63)
    normal=rng.normal(size=(2000,3));normal/=np.linalg.norm(normal,axis=1)[:,None]
    center=np.array([.4,.3,.3]);target=center+normal*.03
    fitted,radius=sphere_from_cloud(target,True)
    assert np.allclose(fitted,center) and abs(radius-.03)<1e-10
    sample=uniform_sample(target,64)
    assert sample.shape==(64,3)
    assert np.allclose(sample.min(0),target.min(0),atol=.002)
    assert np.allclose(sample.max(0),target.max(0),atol=.002)
    # Tangent surface: full inferred boxes would penetrate the target sphere.
    x,y=np.meshgrid(np.linspace(-.025,.025,25),np.linspace(-.025,.025,25))
    environment=center+np.column_stack([x.ravel(),y.ravel(),np.full(x.size,-.0305)])
    boxes,radius,metrics=complete_boxes(environment,center,radius,.01,6000)
    assert all(distance_to_box(center,p-h,p+h)>=radius-1e-10 for p,h in boxes)
    check_coverage(environment,boxes)
    conflict=center+np.array([[0,0,-.02]])
    try:complete_boxes(conflict,center,.03,.01,6000)
    except SceneError as exc:assert exc.code=='GEOMETRY_CONFLICT'
    else:raise AssertionError('Measured overlap silently discarded')
    report['synthetic']=dict(display_points=len(sample),box_count=len(boxes),all_environment_points_covered=True,
                             sphere_box_overlap=False,large_observation_conflict_rejected=True)
    # Monotonic age is unaffected by wall-clock changes.
    stamp=time.monotonic()
    assert abs(scene_age(dict(received_monotonic=stamp,received_wall=0),now_monotonic=stamp+.2,now_wall=1e12)-.2)<1e-5
    report['freshness']=dict(wall_clock_independent=True)
    # Real saved camera observations: replay only, never change their timestamps on disk.
    saved=Path(__file__).with_name('runtime')/'scene.json'
    if saved.exists():
        snapshot=json.loads(saved.read_text())
        original_metadata={key:snapshot.get(key) for key in ('source_stamps','received_wall','source_frames')}
        model=load_model(MODEL);data=mujoco.MjData(model);scene=LiveCloudScene(model,data)
        snapshot['received_monotonic']=time.monotonic()
        start=time.perf_counter();scene.apply(snapshot);elapsed=time.perf_counter()-start
        for position,half in scene.completion_boxes:
            position,half=np.asarray(position),np.asarray(half)
            assert distance_to_box(scene.sphere_center,position-half,position+half)>=scene.sphere_radius-1e-10
        check_coverage(scene.obstacles,scene.completion_boxes)
        viewer=SimpleNamespace(user_scn=mujoco.MjvScene(model,maxgeom=10000))
        snapshot['received_monotonic']=time.monotonic()
        scene.show_environment=False;scene.draw(viewer)
        assert viewer.user_scn.ngeom==1
        native_before=(model.geom_contype.copy(),data.mocap_pos.copy())
        scene.show_environment=True;scene.draw(viewer)
        assert viewer.user_scn.ngeom==1+len(scene.display_environment)
        assert len(scene.environment_display)+len(scene.ambiguous_environment)==len(scene.obstacles)
        assert np.array_equal(native_before[0],model.geom_contype) and np.array_equal(native_before[1],data.mocap_pos)
        report['recorded_frame_replay']=dict(input_target=len(unpack_points(snapshot['target'])),input_environment=len(unpack_points(snapshot['obstacles'])),
            retained_target=len(scene.target),retained_environment=len(scene.obstacles),display_target=1,
            completed_boxes=len(scene.completion_boxes),radius_m=scene.sphere_radius,center=scene.sphere_center.tolist(),
            processing_ms=elapsed*1000,all_retained_obstacle_points_covered=True,overlapping_boxes=0,
            display_toggle_preserves_collisions=True,original_metadata=original_metadata,
            note='Offline replay; receipt time refreshed in memory for display tests only, not a live ROS test')
    path=Path(__file__).with_name('reports')/'completion_freshness_validation.json'
    path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
