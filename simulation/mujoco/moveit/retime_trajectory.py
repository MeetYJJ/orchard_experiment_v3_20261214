#!/usr/bin/env python3
"""Uniformly stretch a MoveIt trajectory and audit the unchanged path in MuJoCo."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from planning_model import ARM_JOINTS, SIMULATION
from validate_trajectory import configured_motion_limits, interpolate, trajectory_inputs, validate

MINIMUM_TIME_MARGIN = .10
JSON_REPORTS = ('retimed_trajectory.json', 'retiming_metrics.json',
                'continuous_limit_validation.json', 'collision_validation_retimed.json')
LOG_FILE = 'validation.log'


def retime(plan):
    t, q, v, a = trajectory_inputs(plan)
    original_segments, ranges = interpolate(t, q, v, a)
    velocity_peak, acceleration_peak = np.max(np.abs(ranges[1:]), axis=-1)
    max_velocity, max_acceleration = configured_motion_limits()
    velocity_ratio = velocity_peak / max_velocity
    acceleration_factor = np.sqrt(acceleration_peak / max_acceleration)
    minimum_scale = float(max(1., velocity_ratio.max(), acceleration_factor.max()))
    # Round up to 0.01 so the reported factor also retains the full margin.
    scale = math.ceil(minimum_scale * (100. + MINIMUM_TIME_MARGIN * 100.)) / 100.
    scaled = deepcopy(plan)
    for point in scaled['trajectory']['points']:
        point['time_s'] *= scale
        point['velocities_rad_s'] = [value / scale for value in point['velocities_rad_s']]
        point['accelerations_rad_s2'] = [value / (scale * scale) for value in point['accelerations_rad_s2']]
    scaled_t, scaled_q, scaled_v, scaled_a = trajectory_inputs(scaled)
    scaled_segments, _ = interpolate(scaled_t, scaled_q, scaled_v, scaled_a)
    old_coefficients = np.stack([segment[2] for segment in original_segments])
    new_coefficients = np.stack([segment[2] for segment in scaled_segments])
    if not np.array_equal(q, scaled_q) or not np.allclose(old_coefficients, new_coefficients, atol=1e-10, rtol=0.):
        raise ValueError('Retiming changed the continuous joint geometry')
    metrics = dict(
        time_scale=scale, minimum_time_scale=minimum_scale, required_time_margin_fraction=MINIMUM_TIME_MARGIN,
        applied_time_margin_fraction=scale / minimum_scale - 1.,
        original_duration_s=float(t[-1] - t[0]), retimed_duration_s=float(scaled_t[-1] - scaled_t[0]),
        joint_names=list(ARM_JOINTS), velocity_scale_required_by_joint=velocity_ratio.tolist(),
        acceleration_scale_required_by_joint=acceleration_factor.tolist(),
        original_continuous_velocity_peak_rad_s=velocity_peak.tolist(),
        original_continuous_acceleration_peak_rad_s2=acceleration_peak.tolist(),
        positions_identical=True, start_identical=bool(np.array_equal(q[0], scaled_q[0])),
        end_identical=bool(np.array_equal(q[-1], scaled_q[-1])),
        continuous_joint_path_identical=True,
        max_normalized_polynomial_coefficient_error_rad=float(np.max(np.abs(old_coefficients-new_coefficients))),
        trajectory_header_present='header' in plan['trajectory'],
        trajectory_header_preserved=plan['trajectory'].get('header') == scaled['trajectory'].get('header'),
    )
    return scaled, metrics


def report_collision_status(result):
    # Reuse the independent collision checker. Unknown is explicit in this report
    # whenever the original observation cannot be verified.
    for name in ('status', 'scene_status', 'environment_collision', 'apple_contact'):
        if result[name] in ('UNVERIFIED', 'PARTIAL'):
            result[name] = 'UNKNOWN'
    for group in result['environment_by_part'].values():
        if group['status'] == 'UNVERIFIED':
            group['status'] = 'UNKNOWN'


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as temporary:
        json.dump(data, temporary, indent=2, allow_nan=False)
        temporary.write('\n')
    os.replace(temporary.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=SIMULATION / 'runtime/moveit_plan.json')
    parser.add_argument('--scene', type=Path, help='Optional original point cloud matching the planned timestamps')
    parser.add_argument('--joints', type=Path, help='Optional original joint feedback matching the planned timestamp')
    parser.add_argument('--output', type=Path, default=SIMULATION / 'reports/moveit_trajectory_validation')
    args = parser.parse_args()

    source = args.plan.resolve()
    for name in (*JSON_REPORTS, LOG_FILE):
        destination = args.output / name
        if destination.resolve() == source or (destination.exists() and source.exists()
                                                and destination.samefile(source)):
            parser.error('The original plan must be separate from every retiming output')
    try:
        original = source.read_bytes()
        plan = json.loads(original)
        scaled, metrics = retime(plan)
        audit, collision = validate(scaled, args)
        continuous = audit['quintic_interpolation_limits']
        limit_status = 'FAIL' if any(value for key, value in continuous.items() if key.endswith('_violations')) else 'PASS'
        report_collision_status(collision)
        full_status = ('FAIL' if 'FAIL' in (limit_status, audit['status'], collision['status'])
                       else 'PASS' if audit['status'] == collision['status'] == 'PASS' else 'UNKNOWN')
        metrics.update(source_plan=str(source), source_plan_sha256=hashlib.sha256(original).hexdigest(),
                       source_scene_stamps=plan.get('source_stamps'), acceptance_status=full_status)
        scaled.update(retiming=metrics, acceptance_status=full_status, executable=full_status == 'PASS')
        limits = dict(status=limit_status, overall_trajectory_status=audit['status'],
                      joint_names=audit['joint_names'], timestamps_strictly_increasing=True, finite=True,
                      position_limits_rad=audit['configured_position_limits_rad'],
                      velocity_limits_rad_s=audit['scaled_velocity_limit_rad_s'],
                      acceleration_limits_rad_s2=audit['scaled_acceleration_limit_rad_s2'],
                      continuous_limits=continuous, waypoint_limits=audit['waypoint_limits'],
                      independent_measured_start=audit['independent_measured_start'],
                      endpoint=audit['endpoint'])
        collision.update(acceptance_status=full_status, executable=scaled['executable'],
                         endpoint=audit['endpoint'])
        if source.read_bytes() != original:
            raise RuntimeError('Source plan changed during retiming. Run again with a stable saved copy.')
        args.output.mkdir(parents=True, exist_ok=True)
        for name, result in zip(JSON_REPORTS, (scaled, metrics, limits, collision)):
            write_json(args.output / name, result)
        with (args.output / LOG_FILE).open('a', encoding='utf-8') as log:
            log.write('\n--- MoveIt trajectory retiming ---\n')
            for name, result in zip(JSON_REPORTS[1:], (metrics, limits, collision)):
                log.write(f'{name}\n{json.dumps(result, indent=2, allow_nan=False)}\n')
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
        parser.exit(1, f'[RETIME] {exc}\n')
    print(f'Time scale {metrics["time_scale"]:.2f}; continuous limits {limit_status}; '
          f'collision {collision["status"]}; acceptance {full_status}. Reports: {args.output}')
    return {'PASS': 0, 'FAIL': 1, 'UNKNOWN': 2}[full_status]


if __name__ == '__main__':
    raise SystemExit(main())
