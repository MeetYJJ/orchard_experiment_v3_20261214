#!/usr/bin/env python3
"""Record paired raw and filtered aligned depth with the camera and scene static."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pyrealsense2 as rs

from temporal_depth import TemporalDepth


def measure(depth, units):
    valid = ((depth * units > .15) & (depth * units < 1.2))
    valid_xyz = valid[:, ::2, ::2]
    return dict(
        valid_fraction=float(valid.mean()),
        depth_validity_flip_fraction=float(np.mean(valid[1:] != valid[:-1])),
        cloud_validity_flip_fraction=float(np.mean(valid_xyz[1:] != valid_xyz[:-1])),
        cloud_points_mean=float(valid_xyz.sum(axis=(1, 2)).mean()),
    )


def paired_rms(raw, filtered, valid):
    same_pixels = valid[1:] & valid[:-1]
    if not np.any(same_pixels):
        return dict(raw=None, filtered=None)
    return {
        label: float(np.sqrt(np.mean(np.diff(values, axis=0)[same_pixels] ** 2)))
        for label, values in (('raw', raw), ('filtered', filtered))
    }


def save_report(output, raw, filtered, raw_xyz, filtered_xyz, elapsed_ms, units, source):
    output.mkdir(parents=True, exist_ok=True)
    common = ((raw * units > .15) & (raw * units < 1.2)
              & (filtered * units > .15) & (filtered * units < 1.2))
    cy, cx = np.array(raw.shape[1:]) // 2
    center = raw[:, cy, cx].astype(float)*units*1000
    filtered_center = filtered[:, cy, cx].astype(float)*units*1000
    center_valid = common[:, cy, cx]
    times = dict(mean_ms=float(np.mean(elapsed_ms)), p95_ms=float(np.percentile(elapsed_ms, 95)))
    report = dict(
        source=source, frames=len(raw), depth_units_m=units, filter=times,
        settings=dict(alpha=.4, delta=20, persistence=3),
        raw=measure(raw, units), filtered=measure(filtered, units),
        depth_step_rms_mm=paired_rms(raw.astype(np.float32)*units*1000,
                                     filtered.astype(np.float32)*units*1000, common),
        cloud_xyz_component_step_rms_mm=paired_rms(raw_xyz*1000, filtered_xyz*1000, common[:, ::2, ::2]),
        center_uv=[int(cx), int(cy)], center_paired_valid_frames=int(center_valid.sum()),
        center_depth_std_mm={
            name: float(values[center_valid].std()) if center_valid.sum() >= 2 else None
            for name, values in (('raw', center), ('filtered', filtered_center))
        },
    )
    np.savez_compressed(str(output/'depth_cloud_pairs.npz'), raw_z16=raw, filtered_z16=filtered,
                        raw_xyz_m=raw_xyz, filtered_xyz_m=filtered_xyz, depth_units_m=units,
                        filter_ms=elapsed_ms)
    (output/'metrics.json').write_text(json.dumps(report, indent=2))
    panels = []
    for label, frame in (('Raw', raw[-1]), ('Temporal', filtered[-1])):
        levels = np.clip((frame.astype(np.float32)*units-.15)/1.05, 0, 1)
        view = cv2.applyColorMap((levels*255).astype(np.uint8), cv2.COLORMAP_TURBO)
        view[frame == 0] = 0
        cv2.putText(view, label + ' | ' + source, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(view)
    if not cv2.imwrite(str(output/'depth_comparison.png'), np.hstack(panels)):
        raise OSError('Could not save depth_comparison.png')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', default='908212070350')
    parser.add_argument('--frames', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error('--frames must be at least 2')

    temporal = TemporalDepth()
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)
    try:
        align = rs.align(rs.stream.color)
        projectors = [rs.pointcloud(), rs.pointcloud()]
        frames = ([], [])
        xyz_grids = ([], [])
        elapsed = []
        units = profile.get_device().first_depth_sensor().get_depth_scale()
        for index in range(args.frames + 15):
            raw = align.process(pipeline.wait_for_frames(3000)).get_depth_frame()
            if not raw:
                raise RuntimeError('No aligned depth in frameset')
            started = time.perf_counter()
            filtered = temporal.process(raw)
            ms = (time.perf_counter() - started) * 1000
            if index < 15:
                continue
            elapsed.append(ms)
            for frame, depth_series, cloud_series, projector in zip(
                    (raw, filtered), frames, xyz_grids, projectors):
                depth = np.asanyarray(frame.get_data())
                depth_series.append(depth.copy())
                points = projector.calculate(frame)
                grid = np.asanyarray(points.get_vertices()).view(np.float32).reshape(depth.shape + (3,))
                cloud = grid[::2, ::2].copy()
                valid = ((depth[::2, ::2]*units > .15) & (depth[::2, ::2]*units < 1.2))
                cloud[~valid] = np.nan
                cloud_series.append(cloud)
    finally:
        pipeline.stop()
    save_report(args.output, *map(np.asarray, frames), *map(np.asarray, xyz_grids),
                elapsed, units, 'D435i ' + args.serial)


if __name__ == '__main__':
    main()
