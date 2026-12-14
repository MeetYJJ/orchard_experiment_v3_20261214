#!/usr/bin/env python3
"""Prepare the screened TCP targets for the GUI's RealMan JSON pickup."""

import argparse
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

from prepare_grasp_request import new_preparation_scene, prepare
from joint_motion_rank import rank_by_joint_travel
from planning_model import MODEL, SIMULATION, TCP
from grasp_cloud_collision import CollisionConfig
from grasp_pose_generator import read_gripper_geometry


def prepare_targets(args):
    reference = mujoco.MjModel.from_xml_path(str(MODEL))
    model, data, scene = new_preparation_scene(reference_model=reference)
    prepared = prepare(args.scene, args.joints, args.replay, captured_after=args.captured_after,
                       prepared_scene=(model, data, scene))
    approach_axis = read_gripper_geometry(model, data).approach_tcp
    approach_m = CollisionConfig().approach_m
    targets = {}
    for goal in prepared['goals']:
        grasp = np.asarray(goal['position_m'], dtype=float)
        feed = np.empty(3)
        mujoco.mju_rotVecQuat(feed, approach_axis, np.asarray(goal['quaternion_wxyz'], dtype=float))
        targets[goal['candidate_id']] = (goal, grasp - approach_m * feed, grasp)
    started = time.perf_counter_ns()
    ranking = rank_by_joint_travel(reference, prepared['start_rad_m'][:6], targets.values(), args.controller_tcp)
    ranking_ms = (time.perf_counter_ns() - started) / 1e6
    selected = ranking[0]
    _, pregrasp, grasp = targets[selected['candidate_id']]
    feed = (grasp - pregrasp) / approach_m
    quaternion = selected['quaternion_wxyz']
    snapshot = prepared['validation_input']['scene_snapshot']
    return dict(status='READY', replay=args.replay, tcp_link=TCP, candidate_collision_checked=True,
                selected=selected, valid_candidate_count=len(prepared['goals']),
                ranking_mode='model_joint_travel' if selected['joint_travel_estimate'] else 'clearance_fallback',
                joint_motion_ranking_ms=ranking_ms,
                ranking=[dict(candidate_id=goal['candidate_id'], clearance_m=goal['clearance_m'],
                              joint_travel_deg=(goal['joint_travel_estimate']['joint_travel_deg']
                                                if goal['joint_travel_estimate'] is not None else None))
                         for goal in ranking],
                apple=prepared['apple'], feed_world=feed.tolist(), approach_m=approach_m,
                source_stamps=prepared['source_stamps'], source_frames=snapshot['source_frames'],
                captured_monotonic=prepared['captured_monotonic'],
                start_deg=np.degrees(prepared['start_rad_m'][:6]).tolist(),
                pregrasp_tcp_wxyz=pregrasp.tolist() + quaternion,
                grasp_tcp_wxyz=grasp.tolist() + quaternion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scene', type=Path, default=SIMULATION / 'runtime/scene.json')
    parser.add_argument('--joints', type=Path, default=SIMULATION / 'runtime/live_arm.json')
    parser.add_argument('--captured-after', type=float)
    parser.add_argument('--controller-tcp', type=json.loads, help='Calibrated flange-to-TCP pose in xyz/wxyz order')
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    started = time.perf_counter_ns()
    try:
        report = prepare_targets(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        report = dict(status='FAILED', replay=args.replay, reason=str(exc))
    report['planning_ms'] = (time.perf_counter_ns() - started) / 1e6
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return 0 if report['status'] == 'READY' else 1


if __name__ == '__main__':
    sys.exit(main())
