"""Isolated occupancy-query variants. The production candidate policy is reused."""
from collections import Counter
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

SIM = Path(__file__).resolve().parents[3] / 'simulation/mujoco'
sys.path.insert(0, str(SIM))
from grasp_cloud_collision import EPS, GraspCloudCollision, Occupancy
from native_hash import NativeHash


class Metrics:
    def __init__(self):
        self.times = Counter()
        self.phase_times = {'terminal': Counter(), 'approach': Counter()}
        self.counts = Counter()
        self.field_comparisons = []
        self.pose_stage = {}

    def record(self, phase, start):
        self.add(phase, perf_counter_ns() - start)

    def add(self, phase, duration):
        self.times[phase] += duration
        pose_phase = 'approach' if 'approach_start_ns' in self.pose_stage else 'terminal'
        self.phase_times[pose_phase][phase] += duration


class DistanceField:
    """Sparse, lazily evaluated Euclidean field of occupied cell centers.

    A measured point in the nearest voxel supplies an upper bound for exact
    point-to-box distance. The field never supplies a collision verdict.
    """
    def __init__(self, voxels, points, leaf):
        self.voxels = voxels
        self.leaf = leaf
        keys = np.rint(voxels / leaf - .5).astype(np.int64)
        self.low, self.high = keys.min(0), keys.max(0)
        spans = self.high - self.low + 1
        strides = np.array([spans[1]*spans[2], spans[2], 1], dtype=np.int64)
        point_keys = np.floor(points / leaf).astype(np.int64)
        codes = (keys - self.low) @ strides
        cell = np.searchsorted(codes, (point_keys - self.low) @ strides)
        witness = np.full(len(keys), len(points), dtype=np.int64)
        np.minimum.at(witness, cell, np.arange(len(points), dtype=np.int64))
        self.witnesses = points[witness]
        self.cell_radius = np.sqrt(3.)*leaf/2
        self.samples = {}

    def sample(self, point):
        idx = np.floor(point/self.leaf).astype(np.int64)
        if (idx < self.low).any() or (idx > self.high).any():
            return None
        key = tuple(idx.tolist())
        sample = self.samples.get(key)
        if sample is None:
            anchor = (idx+.5)*self.leaf
            delta = self.voxels-anchor
            dist_sq = np.einsum('ij,ij->i', delta, delta)
            cell = np.argmin(dist_sq)
            sample = self.witnesses[cell], float(np.sqrt(dist_sq[cell])), anchor
            self.samples[key] = sample
        return sample


class QueryMap(Occupancy):
    """Exact SAT and raw-point clearance with replaceable local lookup."""

    def configure(self, mode, config, metrics):
        self.metrics = metrics
        self.broad = mode == 'D'
        self.indexes = {}
        self.field = None
        started = perf_counter_ns()
        if mode in ('B','D'):
            block = config.voxel_m*8
            for xyz in (self.voxels, self.points):
                self.indexes[id(xyz)] = NativeHash(xyz, block)
        self.hash_build_ns = perf_counter_ns() - started if self.indexes else 0
        started = perf_counter_ns()
        if mode in ('C','D'):
            self.field = DistanceField(self.voxels, self.points, config.voxel_m)
        self.field_build_ns = perf_counter_ns() - started if self.field is not None else 0

    def nearby(self, xyz, sorted_x, low, high):
        m = self.metrics
        index = self.indexes.get(id(xyz))
        if m is None and index is None:
            return Occupancy.nearby(xyz, sorted_x, low, high)
        t = perf_counter_ns() if m else 0
        kind = 'voxel' if xyz is self.voxels else 'point'
        if index is not None:
            rows = index.query(low,high,m is not None)
            if rows is not None:
                result = xyz[rows] if len(rows) else xyz[:0]
                if m:
                    probes, visited, indexed, _ = map(int,index.stats)
                    m.add('index_lookup',indexed)
                    m.add('local_extract',perf_counter_ns()-t-indexed)
                    m.counts['hash_block_probes'] += probes
                    m.counts[f'{kind}_rows_visited'] += visited
                    m.counts[f'{kind}_rows_returned'] += len(result)
                return result
        left = np.searchsorted(sorted_x,low[0],side='left')
        right = np.searchsorted(sorted_x,high[0],side='right')
        if m:
            m.record('index_lookup',t)
            t = perf_counter_ns()
            if index is not None:
                m.counts['hash_exact_fallbacks'] += 1
        values = xyz[left:right]
        y,z = values[:,1],values[:,2]
        result = values[(y>=low[1])&(y<=high[1])&(z>=low[2])&(z<=high[2])]
        if m:
            m.record('local_extract',t)
            m.counts[f'{kind}_rows_visited'] += len(values)
            m.counts[f'{kind}_rows_returned'] += len(result)
        return result

    def distance(self, center, rotation, half):
        m = self.metrics
        t = perf_counter_ns() if m else 0
        extent = np.abs(rotation) @ half
        if m:
            m.record('aabb', t)
            t = perf_counter_ns()
            m.counts['terminal_or_hit_distance_calls'] += 1
        sample = self.field.sample(center) if self.field is not None else None
        if m and self.field is not None:
            m.record('field_lookup', t)
            m.counts['field_queries' if sample is not None else 'field_exact_fallbacks'] += 1
        padding = .025
        if sample is not None:
            witness, field_value, anchor = sample
            local = (witness.reshape(1,3)-center) @ rotation
            upper = float(np.sqrt(np.sum(np.maximum(np.abs(local)-half,0.)**2)))
            if upper == 0.:
                if m:
                    m.counts['field_exact_zero'] += 1
                    m.field_comparisons.append((0., 0.))
                return 0.
            padding = upper + EPS
        while True:
            points = self.nearby(self.points, self.point_x, center-extent-padding, center+extent+padding)
            if len(points):
                t = perf_counter_ns() if m else 0
                outside = np.maximum(np.abs((points-center) @ rotation)-half,0.)
                distance = float(np.sqrt(np.min(np.sum(outside**2,axis=1))))
                if m:
                    m.record('clearance_metric', t)
                    m.counts['point_box_exact_checks'] += len(points)
                if distance <= padding:
                    if m and sample is not None:
                        lower = max(0.,field_value-np.linalg.norm(anchor-center)-self.field.cell_radius-np.linalg.norm(half)-EPS)
                        m.field_comparisons.append((lower,distance))
                    return distance
            padding *= 2

    def intersections(self, center, rotation, half, feed, offsets, step):
        m = self.metrics
        t = perf_counter_ns() if m else 0
        voxel_half = self.half + np.abs(feed)*(step/2)
        extent = np.abs(rotation) @ half + voxel_half + EPS
        starts = center-offsets[:,None]*feed
        low, high = starts.min(0)-extent, starts.max(0)+extent
        if m:
            m.record('aabb', t)
        voxels = self.nearby(self.voxels,self.voxel_x,low,high)
        if not len(voxels):
            return
        t = perf_counter_ns() if m else 0
        world = np.eye(3)
        cross = np.cross(world[:,None,:], rotation.T[None,:,:]).reshape(-1,3)
        lengths = np.linalg.norm(cross,axis=1)
        axes = np.vstack((world,rotation.T,cross[lengths>EPS]/lengths[lengths>EPS,None]))
        bound = np.abs(axes@rotation)@half + np.abs(axes)@voxel_half + EPS
        projection = (voxels-center) @ axes.T
        along = feed @ axes.T
        for offset in offsets:
            if self.broad:
                # First three axes are the exact SAT world axes. An overlap
                # here only selects rows for the remaining separating axes.
                broad = np.flatnonzero(np.all(np.abs(projection[:,:3]+offset*along[:3])<=bound[:3],axis=1))
                hits = broad[np.all(np.abs(projection[broad,3:]+offset*along[3:])<=bound[3:],axis=1)]
                if m:
                    m.counts['aabb_pairs'] += len(voxels)
                    m.counts['sat_pairs'] += len(broad)
            else:
                hits = np.flatnonzero(np.all(np.abs(projection+offset*along)<=bound,axis=1))
                if m:
                    m.counts['sat_pairs'] += len(voxels)
            if len(hits):
                if m:
                    m.record('exact_sat',t)
                yield voxels[hits],float(offset)
                t = perf_counter_ns() if m else 0
        if m:
            m.record('exact_sat', t)

    def sampled_distance(self, center, rotation, half, feed, offsets, bound):
        m = self.metrics
        if m is None:
            return super().sampled_distance(center,rotation,half,feed,offsets,bound)
        t = perf_counter_ns()
        positions = center-offsets[:,None]*feed
        extent = np.abs(rotation)@half+bound+EPS
        low,high = positions.min(0)-extent,positions.max(0)+extent
        m.record('aabb',t)
        points = self.nearby(self.points,self.point_x,low,high)
        if not len(points):
            return bound
        t = perf_counter_ns()
        local = (points-center) @ rotation
        along = feed @ rotation
        for offset in offsets:
            outside = np.maximum(np.abs(local+offset*along)-half,0.)
            bound = min(bound,float(np.sqrt(np.min(np.sum(outside**2,axis=1)))))
        m.record('clearance_metric',t)
        m.counts['point_box_exact_checks'] += len(points)*len(offsets)
        return bound


class TimedBox:
    def __init__(self, box, metrics):
        self.box, self.metrics = box, metrics

    def __getattr__(self, name):
        return getattr(self.box, name)

    def world(self, pose):
        start = perf_counter_ns()
        result = self.box.world(pose)
        self.metrics.record('box_transform',start)
        return result


def build(inputs, mode, metrics=None):
    start = perf_counter_ns()
    detector = GraspCloudCollision(inputs.apple, inputs.obstacles, inputs.center, inputs.radius,
                                  inputs.boxes, inputs.config)
    occupancy_ns = perf_counter_ns()-start
    if mode != 'A' or metrics is not None:
        detector.map.__class__ = QueryMap
        detector.map.configure(mode,inputs.config,metrics)
    if metrics is not None:
        detector.boxes = tuple(TimedBox(box,metrics) for box in detector.boxes)
        apple = detector._apple_hit
        def measured_apple(*args, **kwargs):
            start = perf_counter_ns()
            result = apple(*args, **kwargs)
            metrics.record('apple_exact',start)
            return result
        detector._apple_hit = measured_apple
    return detector, dict(occupancy_ns=occupancy_ns,hash_build_ns=getattr(detector.map,'hash_build_ns',0),
                          field_build_ns=getattr(detector.map,'field_build_ns',0))
