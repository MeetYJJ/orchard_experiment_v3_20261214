"""Boundary, sparse obstacle and unknown-input regression."""
import argparse
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import mujoco
import numpy as np

from data import SceneBuilder, history
from kernels import build
from grasp_cloud_collision import CollisionBox, CollisionConfig, observed_clouds, read_collision_boxes
from grasp_pose_generator import generate_grasp_poses, read_gripper_geometry

MODES='ABCD'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    args=parser.parse_args()
    cfg=CollisionConfig()
    view=SceneBuilder()
    mujoco.mj_kinematics(view.model,view.data)
    geometry=read_gripper_geometry(view.model,view.data)
    boxes=read_collision_boxes(view.model,view.data,geometry)
    by_name={box.name:box for box in boxes}
    target=np.array([0.,0.,.6])
    axes=np.vstack((np.eye(3),-np.eye(3)))
    radius=.012
    apple=target+radius*axes
    pose=generate_grasp_poses(target,apple,radius,geometry,target+[0,0,.4]).candidates[0]
    far=np.array([[.30,.30,.9]])
    out={}

    def check(name, obstacles, expected, *, geom=None, pose_=pose, boxes_=boxes, apple_=apple,
              center=target, radius_=radius, source_note=None):
        scene=SimpleNamespace(apple=apple_,obstacles=np.asarray(obstacles).reshape(-1,3),
                              center=center,radius=radius_,boxes=boxes_,config=cfg)
        results={mode:asdict(build(scene,mode)[0].evaluate(pose_)) for mode in MODES}
        assert results['A']['status']==expected,(name,results['A'])
        assert all(result==results['A'] for result in results.values()),(name,results)
        hit=results['A']['hit']
        if geom is not None:
            assert hit['geom']==geom,(name,hit)
        out[name]=dict(obstacles=scene.obstacles.tolist(),expected=expected,first_hit=hit,results=results,
                       source_note=source_note)

    centers={name:box.world(pose)[0] for name,box in by_name.items()}
    finger='finger_left_geom_collision'
    center=centers[finger]
    check('single_occupied_voxel',center,'INVALID_COLLISION',geom=finger)
    check('sparse_branch',center+np.arange(-2,3)[:,None]*np.array([0,.007,0]),'INVALID_COLLISION',geom=finger)
    check('oblique_branch',center+np.arange(-3,4)[:,None]*np.array([.004,.006,.005]),'INVALID_COLLISION',geom=finger)
    check('adjacent_apple_obstacle',target+[.036,0,0],'INVALID_COLLISION',geom=finger)
    camera=target-5*(center-target)
    assert np.dot(center-target,camera-target)<0
    check('behind_apple_observation',center,'INVALID_COLLISION',geom=finger,
          source_note='same ray farther than the apple center from camera '+str(camera.tolist()))
    palm='gripper_body_collision'
    transmission='gripper_transmission_collision'
    for part in (palm,transmission,'finger_right_geom_collision'):
        check(part,centers[part],'INVALID_COLLISION',geom=part)
    approach_only=centers[palm]-(by_name[palm].half_size_m[2]+.015)*pose.feed_direction_world
    check('approach_only',approach_only,'INVALID_APPROACH_COLLISION',geom=palm)
    check('known_points_clear',far,'VALID',source_note='known occupancy clear only; unknown cells are not certified')
    check('invalid_pose_unknown',far,'UNKNOWN',pose_=replace(pose,rotation_world_from_tcp=np.zeros((3,3))))
    deep=replace(pose,tcp_world_m=pose.tcp_world_m+pose.feed_direction_world*geometry.finger_lengths_m[0]/2)
    check('apple_penetration',far,'INVALID_OBJECT_PENETRATION',geom=transmission,pose_=deep,
          apple_=target+.031*axes,radius_=.031)

    # Preserve the modeled finger dimensions and isolate an exactly axis-aligned
    # boundary hit. The grid center is on the inflated box's positive face.
    aligned=CollisionBox(finger,np.zeros(3),np.eye(3),by_name[finger].half_size_m)
    point=np.array([-.0375,.0125,.6025])
    effective=cfg.voxel_m/2+cfg.inflation_m+cfg.safety_m
    tcp=point-np.array([aligned.half_size_m[0]+effective,0,0])
    straight=replace(pose,tcp_world_m=tcp,rotation_world_from_tcp=np.eye(3),feed_direction_world=np.array([0,0,-1.]))
    check('finger_voxel_exact_tangency',point,'INVALID_COLLISION',pose_=straight,boxes_=(aligned,),
          apple_=target+[3.,3.,3.]+radius*axes,center=target+[3.,3.,3.])
    just_outside=replace(straight,tcp_world_m=tcp-np.array([3e-8,0,0]))
    check('finger_voxel_30nm_outside',point,'VALID',pose_=just_outside,boxes_=(aligned,),
          apple_=target+[3.,3.,3.]+radius*axes,center=target+[3.,3.,3.])

    snapshot, _, _, _, _=history()
    view.prepare(snapshot)
    broken=dict(snapshot,source_stamps=[snapshot['source_stamps'][0],snapshot['source_stamps'][1]+1.])
    try:
        observed_clouds(broken,view.data)
    except ValueError as exc:
        out['unknown_frame_provenance']=dict(expected='UNKNOWN_INPUT',detector_invoked=False,reason=str(exc))
    else:
        raise AssertionError('Mixed-frame points accepted')

    # Exercise broad/narrow order and bounds near the grid and block boundaries.
    rng=np.random.default_rng(508)
    cloud=rng.uniform(-.08,.08,(819,3))
    source=SimpleNamespace(apple=apple,obstacles=cloud,center=target,radius=radius,boxes=boxes,config=cfg)
    indexes={mode:build(source,mode)[0].map for mode in MODES}
    collided=0
    broad_overlap_without_sat=0
    for i in range(500):
        xyz=cloud[i]+rng.uniform(-.09,.09,3)
        half=rng.uniform(.004,.026,3)
        rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
        if np.linalg.det(rotation)<0:
            rotation[:,0]*=-1
        feed=rotation[:,2]
        offsets=np.array([.00375,.00125,0.]) if i%2 else np.zeros(1)
        step=.0025 if i%2 else 0.
        ref=indexes['A'].first_hit(xyz,rotation,half,feed,offsets,step)
        for mode in 'BCD':
            found=indexes[mode].first_hit(xyz,rotation,half,feed,offsets,step)
            if ref is None:
                assert found is None
            else:
                assert found is not None and found[1]==ref[1]
                np.testing.assert_array_equal(found[0],ref[0])
            d_ref=indexes['A'].distance(xyz,rotation,half)
            assert abs(indexes[mode].distance(xyz,rotation,half)-d_ref)<1e-12
        if ref is not None:
            collided+=1
        else:
            starts=xyz-offsets[:,None]*feed
            extent=np.abs(rotation)@half+indexes['A'].half+np.abs(feed)*step/2
            voxels=indexes['A'].voxels
            if any(np.any(np.all(abs(voxels-pos)<=extent,axis=1)) for pos in starts):
                broad_overlap_without_sat+=1
    assert broad_overlap_without_sat
    out['randomized_sat_boundary_tests']=dict(queries=500,collision_cases=collided,
                                              conservative_aabb_overlap_without_narrow_hit=broad_overlap_without_sat,
                                              oracle='production A',variants='ABCD')
    with open(args.output,'w') as stream:
        json.dump(out,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write('\n')
    print('PASS',len(out),'stress scenarios and 500 randomized queries',flush=True)


if __name__=='__main__':
    main()
