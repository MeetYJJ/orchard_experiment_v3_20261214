"""Atomic, lossless same-host transport for one synchronized RGB-D observation."""

import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from scene_versions import RUNTIME


OBSERVED_PAIR_PATH = RUNTIME / 'observed_cloud_pair.npz'


def write_pair(path, stamp_ns, frame_id, target, obstacles, ros_now, *, target_id=None):
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.observed_cloud_', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, stamp_ns=stamp_ns, frame_id=frame_id, ros=ros_now,
                     wall=time.time(), monotonic=time.monotonic(),
                     target_id=-1 if target_id is None else int(target_id),
                     target=np.asarray(target, dtype='<f4'), obstacles=np.asarray(obstacles, dtype='<f4'))
            stream.flush()
            os.replace(str(temporary), str(path))
        finally:
            if temporary.exists():
                temporary.unlink()


def read_pair(path):
    with np.load(str(path), allow_pickle=False) as archive:
        stamp_ns = int(archive['stamp_ns'].item())
        frame_id = str(archive['frame_id'].item())
        clocks = {key: float(archive[key].item()) for key in ('ros', 'wall', 'monotonic')}
        if 'target_id' in archive:
            clocks['target_id'] = int(archive['target_id'].item())
        points = {key: archive[key] for key in ('target', 'obstacles')}
    if stamp_ns <= 0 or not frame_id or not all(math.isfinite(clock) for clock in clocks.values()):
        raise ValueError('Invalid RGB-D cache header or clock')
    for cloud in points.values():
        if cloud.ndim != 2 or cloud.shape[1] != 3 or cloud.dtype != np.dtype('<f4') or not np.isfinite(cloud).all():
            raise ValueError('Invalid XYZ data in RGB-D cache')
    return stamp_ns, frame_id, clocks, points
