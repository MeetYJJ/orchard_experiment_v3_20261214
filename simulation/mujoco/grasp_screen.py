"""Shared ranking and read-only evidence for the model-based grasp screen."""
from collections import defaultdict
from dataclasses import asdict

import numpy as np

from cloud_transport import unpack_points


def rank_valid_grasps(candidates, verdicts, current_tcp):
    goals = []
    for pose, verdict in zip(candidates, verdicts):
        if verdict.status == 'VALID':
            clearance = min(verdict.minimum_final_obstacle_distance_m,
                            verdict.minimum_sampled_approach_obstacle_distance_m)
            goals.append(dict(candidate_id=pose.id, position_m=pose.tcp_world_m.tolist(),
                              quaternion_wxyz=pose.quaternion_wxyz.tolist(), clearance_m=clearance,
                              tcp_travel_m=float(np.linalg.norm(pose.tcp_world_m - current_tcp))))
    return sorted(goals, key=lambda goal: (-goal['clearance_m'], goal['tcp_travel_m'], goal['candidate_id']))


def audit_candidates(view, scene, ranked_goals):
    """Attribute the first occupied cell to original rows retained in that cell."""
    size = view.config.voxel_m
    environment = unpack_points(scene.snapshot['obstacles'])
    used = set(map(tuple, scene.candidate_obstacles))
    rows = defaultdict(list)
    for index, point in enumerate(environment):
        if tuple(point) in used:
            rows[tuple(np.floor(point / size).astype(int))].append(index)
    records = []
    for pose, verdict in zip(view.generation.candidates, view.verdicts):
        item = dict(id=pose.id, tilt_deg=pose.tilt_deg, azimuth_deg=pose.azimuth_deg, roll_deg=pose.roll_deg,
                    feed=pose.feed_direction_world.tolist(), tcp_m=pose.tcp_world_m.tolist(),
                    quaternion_wxyz=pose.quaternion_wxyz.tolist(),
                    fingertip_alignment_error_m=pose.fingertip_alignment_error_m, **asdict(verdict))
        if verdict.hit is not None:
            hit = item['hit']
            if verdict.final_environment == 'FAIL' or verdict.approach_environment == 'FAIL':
                key = tuple(np.floor(np.asarray(verdict.hit.position_world_m) / size).astype(int))
                hit['original_obstacle_indices'] = rows[key]
                hit['source'] = 'observed environment voxel' if rows[key] else 'UNKNOWN'
            else:
                hit['original_obstacle_indices'] = []
                hit['source'] = 'apple contact geometry'
        records.append(item)
    return dict(configuration=asdict(view.config), backend=view.collision_backend,
                collision_boxes=[dict(name=box.name, center_tcp_m=box.center_tcp.tolist(),
                                      rotation_tcp=box.rotation_tcp.tolist(), half_size_m=box.half_size_m.tolist(),
                                      inner_face=box.inner_face) for box in view.boxes],
                candidates=records, ranking=ranked_goals)
