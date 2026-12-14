#!/usr/bin/env python3
"""Verify Stage 1 on a saved, real RGB-D observation using MuJoCo without X11."""
import argparse
from dataclasses import asdict
import hashlib
from itertools import product
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from grasp_pose_generator import generate_grasp_poses, read_gripper_geometry
from live_cloud_scene import LiveCloudScene, load_model
from moveit.planning_model import TCP
from simulation_model import MODEL


def isolated_fk(model, data):
    """Copy both native contact boxes into a kinematic fixture with a movable TCP."""
    tcp = data.site(TCP)
    inverse = tcp.xmat.reshape(3, 3).T
    root = ET.Element('mujoco')
    world = ET.SubElement(root, 'worldbody')
    body = ET.SubElement(world, 'body', mocap='true', name='tcp')
    names = ('finger_left_geom_collision', 'finger_right_geom_collision')
    for name in names:
        geom = data.geom(name)
        rotation = inverse @ geom.xmat.reshape(3, 3)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        ET.SubElement(body, 'geom', type='box', name=name,
                      pos=' '.join(map(str, inverse @ (geom.xpos - tcp.xpos))),
                      quat=' '.join(map(str, quat)),
                      size=' '.join(map(str, model.geom_size[geom.id])))
    fixture = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return fixture, mujoco.MjData(fixture), names


def native_finger_geometry(fixture, data, names, pose):
    data.mocap_pos[0] = pose.tcp_world_m
    data.mocap_quat[0] = pose.quaternion_wxyz
    mujoco.mj_kinematics(fixture, data)
    faces, tips, lengths = [], [], []
    signs = np.asarray(tuple(product((-1., 1.), repeat=3)))
    for name, other_name in (names, names[::-1]):
        geom, other = data.geom(name), data.geom(other_name)
        orientation = geom.xmat.reshape(3, 3)
        delta_local = orientation.T @ (other.xpos - geom.xpos)
        local_face = np.zeros(3)
        i = int(np.argmax(np.abs(delta_local)))
        local_face[i] = np.copysign(fixture.geom_size[geom.id, i], delta_local[i])
        faces.append(geom.xpos + orientation @ local_face)
        corners = geom.xpos + (signs * fixture.geom_size[geom.id]) @ orientation.T
        depths = corners @ pose.feed_direction_world
        tips.append(corners[np.isclose(depths, depths.max(), atol=1e-10, rtol=0)].mean(axis=0))
        lengths.append(np.ptp(depths))
    return np.asarray(faces), np.asarray(tips), np.asarray(lengths)


def model_state(model, data):
    return tuple(value.copy() for value in (data.qpos, data.qvel, data.ctrl, data.mocap_pos,
                                             data.geom_xpos, model.geom_size, model.geom_contype))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    source = args.scene.read_bytes()
    snapshot = json.loads(source)
    assert snapshot['cloud_source'] == 'observed' and snapshot['frame'] == 'base_link'
    model = load_model(MODEL)
    data = mujoco.MjData(model)
    scene = LiveCloudScene(model, data)
    original_stamps = snapshot['source_stamps']
    snapshot['received_monotonic'] = time.monotonic()
    scene.apply(snapshot)
    np.testing.assert_allclose(data.body('base_link').xpos, np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(data.body('base_link').xmat.reshape(3, 3), np.eye(3), atol=1e-12)

    before = model_state(model, data)
    started = time.perf_counter()
    geometry = read_gripper_geometry(model, data)
    generation = generate_grasp_poses(scene.sphere_center, scene.target, scene.sphere_radius,
                                      geometry, snapshot.get('sensor_origin_base'))
    generation_ms = (time.perf_counter() - started) * 1000
    poses = generation.candidates
    directions = np.asarray([pose.approach_direction_world for pose in poses])
    rotation = np.asarray([pose.rotation_world_from_tcp for pose in poses])
    quaternions = np.asarray([pose.quaternion_wxyz for pose in poses])
    assert len(poses) == 136 and len(np.unique(directions.round(10), axis=0)) == 17
    assert len(np.unique(rotation.reshape(136, 9).round(10), axis=0)) == 136
    assert len({(pose.tilt_deg, pose.azimuth_deg, pose.roll_deg) for pose in poses}) == 136
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(quaternions, axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(rotation @ rotation.transpose(0, 2, 1),
                               np.broadcast_to(np.eye(3), rotation.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-12)
    np.testing.assert_allclose(rotation @ geometry.approach_tcp, -directions, atol=1e-12)
    native_model, native_data, names = isolated_fk(model, data)
    errors = []
    for pose in poses:
        faces, tips, lengths = native_finger_geometry(native_model, native_data, names, pose)
        np.testing.assert_allclose(faces, pose.face_centers_world_m, atol=1e-12)
        np.testing.assert_allclose(tips, pose.fingertip_centers_world_m, atol=1e-12)
        np.testing.assert_allclose(lengths, geometry.finger_lengths_m, atol=1e-12)
        np.testing.assert_allclose((tips - scene.sphere_center) @ pose.feed_direction_world, 0., atol=1e-12)
        np.testing.assert_allclose(pose.fingertip_depth_m, scene.sphere_radius, atol=1e-12)
        errors.append(np.linalg.norm(tips.mean(axis=0) - scene.sphere_center))
    assert max(errors) < .002
    tcp_axes = data.site(TCP).xmat.reshape(3, 3)
    opening = tcp_axes.T @ data.xaxis[model.joint('finger_left_joint').id]
    np.testing.assert_allclose(geometry.opening_tcp, opening, atol=1e-9)
    np.testing.assert_allclose(geometry.transverse_tcp, np.cross([0, 0, 1], opening), atol=1e-9)
    np.testing.assert_allclose(geometry.approach_tcp, [0, 0, 1], atol=1e-9)
    for box in geometry.boxes:
        np.testing.assert_array_equal(box.half_size_m, model.geom(box.name).size)

    # An asymmetric displacement shifts the midpoint away from the fixed TCP.
    asymmetric = mujoco.MjData(model)
    asymmetric.qpos[:] = data.qpos
    asymmetric.qpos[model.joint('finger_left_joint').qposadr[0]] = -.012
    mujoco.mj_kinematics(model, asymmetric)
    midpoint_shift = np.linalg.norm(sum(asymmetric.geom(name).xpos - data.geom(name).xpos
                                        for name in names) / 2)
    assert midpoint_shift > .005
    try:
        read_gripper_geometry(model, asymmetric)
    except ValueError as exc:
        assert 'symmetric jaw' in str(exc)
    else:
        raise AssertionError('Asymmetric jaws accepted with a fixed midpoint TCP')

    camera = np.asarray(snapshot['sensor_origin_base'])
    fallback = generate_grasp_poses(scene.sphere_center, [], scene.sphere_radius, geometry, camera)
    assert fallback.fallback_reason
    expected = camera - scene.sphere_center
    np.testing.assert_allclose(fallback.initial_direction_world, expected / np.linalg.norm(expected))
    try:
        generate_grasp_poses(scene.sphere_center, [], scene.sphere_radius, geometry)
    except ValueError as exc:
        assert 'camera position unavailable' in str(exc)
    else:
        raise AssertionError('Missing observations and camera reported an approach')

    for actual, expected in zip(model_state(model, data), before):
        np.testing.assert_array_equal(actual, expected)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    document = dict(frame='base_link / MuJoCo world', source_stamps=original_stamps,
                    sampled_direction_convention='apple center toward visible side',
                    **asdict(generation))
    (output / 'candidates.json').write_text(json.dumps(document, default=lambda a: a.tolist(), indent=2))
    metrics = dict(
        mujoco=mujoco.__version__, source_stamps=original_stamps,
        source_sha256=hashlib.sha256(source).hexdigest(),
        source_point_count=snapshot['target']['count'], visible_points_after_scene_processing=len(scene.target),
        visible_inliers=generation.visible_inliers, fallback_reason=generation.fallback_reason,
        approach_directions=17, candidates=136, pose_generation_ms=generation_ms,
        fingertip_alignment_error_mm=dict(min=float(np.min(errors)*1000), mean=float(np.mean(errors)*1000),
                                          max=float(np.max(errors)*1000)),
        fingertip_depth_mm=float(scene.sphere_radius * 1000), finger_lengths_mm=(geometry.finger_lengths_m * 1000).tolist(),
        finger_tip_centers_tcp_m=geometry.fingertip_centers_tcp.tolist(),
        asymmetric_opening_rejected=True,
        asymmetric_midpoint_shift_mm=float(midpoint_shift * 1000),
        face_centers_tcp_m=geometry.face_centers_tcp.tolist(),
        model_gripper_box_sizes_m={box.name: (2*box.half_size_m).tolist() for box in geometry.boxes},
        validation=dict(unique_rotations=True, quaternion_unit=True, rotation_right_handed=True,
                        camera_fallback=True, live_model_unchanged=True),
        graphical_viewer='not tested by this headless validation',
    )
    (output / 'generation_metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print('PASS frozen RGB-D scene, native gripper FK, candidate dimensions')


if __name__ == '__main__':
    main()
