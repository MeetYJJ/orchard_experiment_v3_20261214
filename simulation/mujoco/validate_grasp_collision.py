#!/usr/bin/env python3
"""Headless regression for full-volume grasp filtering and Viewer draw policy."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from grasp_candidate_view import COLORS, GraspCandidateView, collision_class
from grasp_cloud_collision import CollisionConfig, GraspCloudCollision, Verdict, observed_clouds, read_collision_boxes
from grasp_pose_generator import generate_grasp_poses, read_gripper_geometry
from live_cloud_scene import LiveCloudScene, load_model
from simulation_model import MODEL


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, default=root/'reports/grasp_candidates_stage1/frozen_scene.json')
    parser.add_argument('--output', type=Path, default=root/'reports/grasp_collision_stage2')
    args = parser.parse_args()
    config = CollisionConfig()
    model = load_model(MODEL)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    geometry = read_gripper_geometry(model, data)
    boxes = read_collision_boxes(model, data, geometry)
    target = np.array([0., 0., .6])
    axes = np.vstack((np.eye(3), -np.eye(3)))
    radius = .012
    apple = target + radius * axes
    pose = generate_grasp_poses(target, apple, radius, geometry, target + [0., 0., .4]).candidates[0]
    fixture = {box.name: box for box in boxes}
    far = np.array([[.30, .30, .9]])
    results = {}

    def check(name, points, expectation, *, box_set=boxes, apple_points=apple, apple_radius=radius, grasp=pose):
        detector = GraspCloudCollision(apple_points, points, target, apple_radius, box_set, config)
        verdict = detector.evaluate(grasp)
        assert verdict.status == expectation, (name, verdict)
        results[name] = asdict(verdict)
        return verdict

    for name in ('finger_left_geom_collision', 'finger_right_geom_collision', 'gripper_body_collision',
                 'gripper_transmission_collision'):
        point, _ = fixture[name].world(pose)
        hit = check(name, point[None, :], 'INVALID_COLLISION')
        assert hit.hit.geom == name, hit
    palm, _ = fixture['gripper_body_collision'].world(pose)
    extension = fixture['gripper_body_collision'].half_size_m[2]
    during = palm - (extension + .015) * pose.feed_direction_world
    verdict = check('approach_only', during[None, :], 'INVALID_APPROACH_COLLISION')
    assert verdict.final_environment == 'PASS' and verdict.approach_environment == 'FAIL'
    check('clear', far, 'VALID')
    apple_on_approach = np.vstack((apple, during))
    apple_hit = check('observed_apple_surface_crossed_during_approach', far,
                      'INVALID_OBJECT_PENETRATION', apple_points=apple_on_approach)
    assert apple_hit.final_apple == 'PASS' and apple_hit.approach_apple == 'FAIL'
    check('invalid_pose', far, 'UNKNOWN', grasp=replace(pose, rotation_world_from_tcp=np.zeros((3, 3))))

    for side in ('left', 'right'):
        data.qpos[model.joint('finger_' + side + '_joint').qposadr[0]] = -.0235
    mujoco.mj_kinematics(model, data)
    narrow = read_gripper_geometry(model, data)
    narrow_boxes = read_collision_boxes(model, data, narrow)
    narrow_pose = generate_grasp_poses(target, apple, radius, narrow, target + [0., 0., .4]).candidates[0]
    # Keep testing the existing contact rule independently of candidate depth:
    # the finger's distal edge is excluded, the interior of the inner face is allowed.
    check('distal_edge_contact', far, 'INVALID_OBJECT_PENETRATION', box_set=narrow_boxes, grasp=narrow_pose)
    inner_contact = replace(narrow_pose, tcp_world_m=narrow_pose.tcp_world_m + .001 * narrow_pose.feed_direction_world)
    check('legal_inner_face_contact', far, 'VALID', box_set=narrow_boxes, grasp=inner_contact)
    wider = .031
    deep_pose = replace(pose, tcp_world_m=pose.tcp_world_m + pose.feed_direction_world * geometry.finger_lengths_m[0] / 2)
    result = check('palm_or_root_apple_penetration', far, 'INVALID_OBJECT_PENETRATION',
                   apple_points=target + wider * axes, apple_radius=wider, grasp=deep_pose)
    assert result.final_apple == 'FAIL' and result.hit.geom == 'gripper_transmission_collision'

    # An observation by the target is retained in the complete environment input.
    adjacent = (target + [.036, 0., 0.])[None, :]
    assert check('near_apple_obstacle', adjacent, 'INVALID_COLLISION').hit.geom == 'finger_left_geom_collision'

    snapshot = json.loads(args.scene.read_text())
    snapshot['received_monotonic'] = time.monotonic()
    scene = LiveCloudScene(model, data)
    # Restore model's initial finger positions before checking the recorded frame.
    mujoco.mj_resetData(model, data)
    scene.apply(snapshot)
    broken = dict(snapshot, source_frames=['incorrect_frame', snapshot['source_frames'][1]])
    try:
        observed_clouds(broken, data)
    except ValueError as exc:
        results['bad_tf'] = str(exc)
    else:
        raise AssertionError('Accepted inconsistent frame provenance')
    before = data.qpos.copy()
    view = GraspCandidateView(config)
    snapshot['received_monotonic'] = time.monotonic()
    started = time.perf_counter()
    view.update(model, data, scene)
    elapsed = (time.perf_counter() - started) * 1000
    assert len(view.verdicts) == 136 and all(r.status != 'UNKNOWN' for r in view.verdicts), view.last_status
    record_counts = dict(Counter(result.status for result in view.verdicts))
    visual = mujoco.MjvScene(model, maxgeom=1600)
    hud = []
    class Viewer:
        def set_texts(self, text):
            hud.append(text[2])

    def render(overlay):
        visual.ngeom = 0
        overlay.draw(visual)
        overlay.draw_hud(Viewer(), scene_valid=True)
        return [g.label for g in visual.geoms[:visual.ngeom] if g.label.startswith('#')]

    def press(overlay, key):
        overlay.on_key(ord(key))
        snapshot['received_monotonic'] = time.monotonic()
        overlay.update(model, data, scene)
        return render(overlay)

    five = view.displayed_poses()
    five_ids = [pose.id for pose in five]
    labels = render(view)
    assert view.mode == 'FIVE' and len(labels) == len(set(five_ids)) == 5
    assert [label.split()[0] for label in labels] == [f'#{i}' for i in five_ids]
    assert '5/136' in hud[-1] and all(f'#{pose.id}' in hud[-1] for pose in five)
    assert 'Tip depth' in hud[-1]
    for geom in visual.geoms[:visual.ngeom]:
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
            np.testing.assert_allclose(geom.rgba[:3], COLORS['VALID'], atol=1e-6)
    assert len(press(view, 'D')) == 5
    np.testing.assert_allclose(visual.geoms[1+len(view.boxes)].pos, five[0].fingertip_midpoint_world_m, atol=1e-7)
    assert len({pose.roll_deg for pose in five}) > 1
    feeds = np.stack([pose.feed_direction_world for pose in five])
    closest = np.max((feeds @ feeds.T)[np.triu_indices(len(five), k=1)])
    min_feed_angle_deg = float(np.degrees(np.arccos(np.clip(closest, -1., 1.))))
    assert min_feed_angle_deg >= 44.999, min_feed_angle_deg
    assert len(press(view, 'N')) == 5 and view.selected_entry()[0].id == five_ids[1]
    assert len(press(view, 'B')) == 5 and view.selected_entry()[0].id == five_ids[0]
    assert len(press(view, 'H')) == 0 and len(press(view, 'H')) == 5
    assert len(press(view, 'R')) == 5 and [pose.id for pose in view.displayed_poses()] == five_ids

    labels = press(view, 'A')
    summary = view.summary()
    diagnostic_rows = view.diagnostic_rows()
    assert sum(summary['counts'].values()) == 136
    assert all(row['is_displayed'] for row in diagnostic_rows)
    assert sum(row['is_selected'] for row in diagnostic_rows) == 1
    assert all(row['approach_min_distance_mm'] is None
               for row in diagnostic_rows if row['collision']['approach_environment'] == 'NOT_TESTED')
    assert len(labels) == 136 and len({label.split()[0] for label in labels}) == 136
    geoms = visual.geoms[:visual.ngeom]
    assert sum(g.type == mujoco.mjtGeom.mjGEOM_BOX for g in geoms) == 136 * len(view.boxes)
    assert sum(g.type == mujoco.mjtGeom.mjGEOM_ARROW for g in geoms) == 136
    assert 'ALL' in hud[-1] and '136/136' in hud[-1]
    visible, verdict = view.selected_entry()
    first_box_alpha = visual.geoms[1].rgba[3]
    next_box_index = 1 + len(view.boxes) + 3 + (verdict.hit is not None) + (collision_class(verdict) == 'APPROACH_COLLISION')
    assert first_box_alpha > visual.geoms[next_box_index].rgba[3]
    for drawn, box in zip(visual.geoms[1:1+len(view.boxes)], view.boxes):
        pos, rot = box.world(visible)
        assert drawn.type == mujoco.mjtGeom.mjGEOM_BOX
        np.testing.assert_allclose(drawn.size, box.half_size_m, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(drawn.pos, pos, atol=1e-7)
        np.testing.assert_allclose(drawn.mat.reshape(3, 3), rot, atol=1e-7)
    arrow = next(g for g in geoms if g.type == mujoco.mjtGeom.mjGEOM_ARROW)
    np.testing.assert_allclose(arrow.mat.reshape(3, 3)[:, 2], visible.feed_direction_world, atol=1e-6)
    assert len(press(view, 'N')) == 136 and view.selected_entry()[0].id == 1
    assert len(press(view, 'B')) == 136 and view.selected_entry()[0].id == 0
    assert len(press(view, 'A')) == 1 and 'SINGLE' in hud[-1]
    assert len(press(view, 'N')) == 1 and view.selected_entry()[0].id == 1
    assert len(press(view, 'H')) == 0 and 'hidden' in hud[-1]
    assert len(press(view, 'H')) == 1 and view.selected_entry()[0].id == 1
    assert len(press(view, 'A')) == 136
    assert len(press(view, 'C')) == summary['counts']['ENDPOINT_COLLISION']
    assert len(press(view, 'V')) == summary['counts']['VALID']
    assert len(press(view, 'P')) == summary['counts']['APPROACH_COLLISION']
    assert len(press(view, 'U')) == summary['counts']['UNKNOWN']
    assert len(press(view, 'F')) == 5 and [pose.id for pose in view.displayed_poses()] == five_ids
    assert len(press(view, 'A')) == 136
    assert len(press(view, 'D')) == 136 and 'Endpoint env/apple' not in hud[-1]
    for geom in visual.geoms[:visual.ngeom]:
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
            np.testing.assert_allclose(geom.rgba[:3], COLORS['VALID'], atol=1e-6)
    assert len(press(view, 'D')) == 136 and 'Endpoint env/apple' in hud[-1]
    prior = view.verdicts
    assert len(press(view, 'R')) == 136 and view.verdicts is not prior and view.verdicts == prior
    np.testing.assert_array_equal(data.qpos, before)

    valid_view = GraspCandidateView(config, valid_only=True)
    valid_view.update(model, data, scene)
    valid_ids = {verdict.candidate_id for verdict in prior if verdict.status == 'VALID'}
    assert valid_view.mode == 'VALID'
    assert {pose.id for pose in valid_view.displayed_poses()} == valid_ids
    assert len(press(valid_view, 'R')) == len(valid_ids) and valid_view.mode == 'VALID'
    for geom in visual.geoms[:visual.ngeom]:
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX:
            np.testing.assert_allclose(geom.rgba[:3], COLORS['VALID'], atol=1e-6)
    valid_view.verdicts = tuple(replace(verdict, status='UNKNOWN') for verdict in valid_view.verdicts)
    assert not render(valid_view) and visual.ngeom == 0 and 'No valid grasp candidates' in hud[-1]

    # Exercise all five colors and filter modes with the real detector fixture
    # results, plus one record for an otherwise unclassified rejection.
    demo = GraspCandidateView(config, debug=True)
    demo.mode = 'ALL'
    demo.snapshot = snapshot
    demo.generation = replace(view.generation, candidates=view.generation.candidates[:5])
    demo.boxes, demo.opening_tcp = view.boxes, view.opening_tcp
    demo.verdicts = tuple(replace(Verdict(**{k: v for k, v in results[name].items() if k != 'hit'}),
                                  candidate_id=i)
                          for i, name in enumerate(('clear', 'finger_left_geom_collision',
                                                    'approach_only', 'invalid_pose'))) + (Verdict(4, 'REJECTED'),)
    for i, (category, rgb) in enumerate(COLORS.items()):
        demo.selected = i
        labels = render(demo)
        assert f'#{i} ' in labels[0] and category in labels[0] and ' E:' in labels[0] and ' A:' in labels[0]
        np.testing.assert_allclose(visual.geoms[1].rgba[:3], rgb, atol=1e-6)
        if category == 'APPROACH_COLLISION':
            assert any(g.label == 'approach path' and g.type == mujoco.mjtGeom.mjGEOM_LINE
                       for g in visual.geoms[:visual.ngeom])
    for key, category in (('V', 'VALID'), ('C', 'ENDPOINT_COLLISION'),
                          ('P', 'APPROACH_COLLISION'), ('U', 'UNKNOWN')):
        labels = press(demo, key)
        assert len(labels) == 1 and category in labels[0]

    generation, verdicts = view.generation, view.verdicts
    broken['received_monotonic'] = time.monotonic()
    scene.snapshot = broken
    view.update(model, data, scene)
    assert all(result.status == 'UNKNOWN' for result in view.verdicts)
    assert len(render(view)) == 136
    np.testing.assert_allclose(visual.geoms[1].rgba[:3], COLORS['UNKNOWN'], atol=1e-6)
    assert len(view.boxes) == len(boxes)

    apple_points, obstacle_points = observed_clouds(snapshot, data)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'candidates.json').write_text(json.dumps(
        [dict(pose=asdict(p), collision=asdict(r)) for p, r in zip(generation.candidates, verdicts)],
        default=lambda x: x.tolist(), indent=2))
    (args.output/'summary_visualization.json').write_text(json.dumps(summary, indent=2))
    (args.output/'candidates_visualization.json').write_text(json.dumps(
        diagnostic_rows, default=lambda x: x.tolist(), indent=2))
    report = dict(mujoco=mujoco.__version__, config=asdict(config), approach_sample_max_step_m=.0025,
                  fixture=results, frozen_source_stamps=snapshot['source_stamps'], raw_candidates=len(verdicts),
                  apple_points=len(apple_points), obstacle_points=len(obstacle_points),
                  final_valid_candidates=record_counts.get('VALID', 0), status_counts=record_counts,
                  first_hit_by_geom=dict(Counter(r.hit.geom for r in verdicts if r.hit is not None)),
                  geometry_matches_viewer=True, all_candidates_visible_in_all_mode=True,
                  five_candidate_ids=five_ids, five_minimum_feed_angle_deg=min_feed_angle_deg,
                  collision_overlay_generation_ms=elapsed, graphical_viewer='not exercised by this headless test')
    (args.output/'collision_metrics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print('PASS: FIVE pose selection, VALID-only startup, native collision fixtures, 136 labels and models in ALL,')
    print('      mode keys, highlighting, hide/restore, reload, bad TF, and unchanged arm pose')


if __name__ == '__main__':
    main()
