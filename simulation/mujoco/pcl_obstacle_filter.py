"""In-process NumPy binding for the validated aarch64 PCL obstacle kernel."""
import ctypes
from functools import lru_cache
from pathlib import Path
import time

import numpy as np

LIBRARY = Path(__file__).resolve().parent / 'native/libcloud_benchmark.so'


@lru_cache(maxsize=1)
def load_kernel():
    try:
        library = ctypes.CDLL(str(LIBRARY))
        kernel = library.filter_cloud
    except (OSError, AttributeError) as exc:
        return None, str(exc)
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    kernel.argtypes = [doubles, ctypes.c_int, doubles, ctypes.c_double, ctypes.c_double,
                       ctypes.c_double, integers, integers, integers, doubles, ctypes.c_int,
                       ctypes.c_double]
    kernel.restype = ctypes.c_int
    return kernel, None


def local_obstacles(kernel, points, center, radius, range_m, leaf, timing, diagnostics):
    values = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    if len(values) > np.iinfo(np.int32).max // 3:
        raise ValueError('Too many points for PCL obstacle kernel')
    origin = np.ascontiguousarray(center, dtype=np.float64).reshape(3)
    local = np.empty(len(values), dtype=np.int32)
    kept = np.empty(len(values), dtype=np.int32)
    counts = np.empty(4, dtype=np.int32)
    durations = np.empty(4, dtype=np.float64)
    started = time.perf_counter_ns()
    result = kernel(values, len(values), origin, radius, range_m, leaf,
                    local, kept, counts, durations, 0, 1.)
    ended = time.perf_counter_ns()
    if result or not 0 <= counts[3] <= counts[2] <= counts[1] <= counts[0] <= len(values):
        raise ValueError(f'PCL obstacle kernel failed: {result}')
    statistics = dict(obstacle_range_from_surface_m=range_m, roi_points=int(counts[0]),
                      voxel_points=int(counts[1]), radius_supported_points=int(counts[2]),
                      filtered_obstacle_points=int(counts[3]), radius_m=.015,
                      minimum_radius_neighbours=3, minimum_component_points=8)
    if diagnostics is not None:
        diagnostics.update(pcl_kernel_ms=(ended - started) / 1e6)
    if timing is not None:
        boundaries = started + np.rint(np.r_[0., np.cumsum(durations)] * 1e6).astype(np.int64)
        timing.update(zip(('crop_start_ns', 'voxel_start_ns', 'radius_start_ns',
                           'components_start_ns'), map(int, boundaries)))
        timing.update(end_ns=ended, input_points=len(values), **statistics)
    # Gather only the two existing outputs. Source indices refer to the exact
    # unrounded input, preserving the support and collision provenance.
    return values[local[:counts[0]]], values[kept[:counts[3]]], statistics
