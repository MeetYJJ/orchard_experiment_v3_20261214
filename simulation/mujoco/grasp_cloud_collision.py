"""Conservative, end-effector-only collision filtering for geometric grasp poses."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib import util
import logging
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from cloud_transport import unpack_points
from moveit.planning_model import TCP
from scene_timing import snapshot_hash, snapshot_tags

EPS = 1e-9


def collision_query_backend():
    name = os.environ.get('ORCHARD_COLLISION_QUERY_BACKEND', 'B').upper()
    if name not in ('A', 'B'):
        raise ValueError('ORCHARD_COLLISION_QUERY_BACKEND must be A or B')
    return name


@lru_cache(maxsize=1)
def _native_hash_type():
    path = (Path(__file__).resolve().parents[2] / 'experiments/pointcloud_benchmark'
            / 'collision_query_optimization/native_hash.py')
    spec = util.spec_from_file_location('_orchard_collision_native_hash', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load the spatial hash binding from {path}')
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NativeHash


@lru_cache(maxsize=1)
def _warn_hash_fallback(error):
    logging.getLogger(__name__).warning('[GRASP COLLISION] B unavailable, using A: %s', error)


@dataclass(frozen=True)
class CollisionConfig:
    voxel_m: float = .005
    inflation_m: float = .001
    safety_m: float = .001
    approach_m: float = .030

    def __post_init__(self):
        values = (self.voxel_m, self.inflation_m, self.safety_m, self.approach_m)
        if (not np.isfinite(values).all() or self.voxel_m <= 0 or self.approach_m <= 0
                or min(self.inflation_m, self.safety_m) < 0):
            raise ValueError('invalid collision resolution, margins or approach distance')


@dataclass(frozen=True)
class CollisionBox:
    name: str
    center_tcp: np.ndarray
    rotation_tcp: np.ndarray
    half_size_m: np.ndarray
    inner_face: tuple[int, float] | None = None

    def world(self, pose):
        rotation = pose.rotation_world_from_tcp
        return pose.tcp_world_m + rotation @ self.center_tcp, rotation @ self.rotation_tcp


@dataclass(frozen=True)
class Hit:
    geom: str
    position_world_m: tuple[float, ...]
    retreat_m: float
    reason: str
    obstacle_distance_m: float | None = None


@dataclass(frozen=True)
class Verdict:
    candidate_id: int
    status: str
    final_environment: str = 'NOT_TESTED'
    approach_environment: str = 'NOT_TESTED'
    final_apple: str = 'NOT_TESTED'
    approach_apple: str = 'NOT_TESTED'
    minimum_final_obstacle_distance_m: float | None = None
    minimum_sampled_approach_obstacle_distance_m: float | None = None
    hit: Hit | None = None
    reason: str | None = None


def read_collision_boxes(model, data, geometry):
    """Read every enabled collision geom in the modeled gripper subtree."""
    tcp = data.site(TCP)
    inverse = tcp.xmat.reshape(3, 3).T
    # The distal reference is attached to Link6. Physical jaws and palm
    # remain under the gripper mount, independently of the TCP frame.
    mount = model.body('gripper_mount').id
    contact_faces = dict(zip(('finger_left_geom_collision', 'finger_right_geom_collision'),
                             geometry.face_centers_tcp))
    boxes = []
    for geom_id in range(model.ngeom):
        if not (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]):
            continue
        body = int(model.geom_bodyid[geom_id])
        while body and body != mount:
            body = int(model.body_parentid[body])
        if body != mount:
            continue
        geom = data.geom(geom_id)
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError(f'unsupported gripper collision shape: {geom.name}')
        center = inverse @ (geom.xpos - tcp.xpos)
        rotation = inverse @ geom.xmat.reshape(3, 3)
        face = None
        if geom.name in contact_faces:
            direction = rotation.T @ (contact_faces[geom.name] - center)
            axis = int(np.argmax(np.abs(direction)))
            face = axis, float(np.sign(direction[axis]))
        boxes.append(CollisionBox(geom.name, center, rotation, model.geom_size[geom_id].copy(), face))
    required = set(contact_faces) | {'gripper_body_collision', 'gripper_transmission_collision'}
    if not required.issubset(box.name for box in boxes):
        raise ValueError('incomplete gripper collision geometry')
    return tuple(boxes)


def observed_clouds(snapshot, data):
    """Validate bridge provenance before consuming the unmodified split observation."""
    base = data.body('base_link')
    if (snapshot['frame'] != 'base_link' or snapshot['cloud_source'] != 'observed'
            or not np.allclose(base.xpos, 0., atol=EPS)
            or not np.allclose(base.xmat.reshape(3, 3), np.eye(3), atol=EPS)):
        raise ValueError('an observed base_link cloud and identity base_link-to-world are required')
    stamps, frames = snapshot['source_stamps'], snapshot['source_frames']
    if (len(stamps) != 2 or len(frames) != 2 or not np.isfinite(stamps).all()
            or stamps[0] <= 0 or stamps[0] != stamps[1]):
        raise ValueError('apple and environment cloud timestamps do not match')
    transforms = []
    for kind, frame, stamp in zip(('target', 'obstacles'), frames, stamps):
        tf = snapshot['source_transforms'][kind]
        t, q = np.asarray(tf['translation'], float), np.asarray(tf['rotation_xyzw'], float)
        if (not frame or tf['source_frame'] != frame or tf['target_frame'] != 'base_link'
                or tf['stamp'] != stamp or t.shape != (3,) or q.shape != (4,)
                or not np.isfinite(t).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > .001
                or (frame == 'base_link' and (not np.allclose(t, 0.)
                                            or not np.allclose(q[:3], 0.)))):
            raise ValueError(f'invalid {kind} transform provenance')
        transforms.append((t, q))
    (ta, qa), (tb, qb) = transforms
    if (frames[0] != frames[1] or not np.allclose(ta, tb, atol=EPS, rtol=0)
            or not (np.allclose(qa, qb, atol=EPS, rtol=0) or np.allclose(qa, -qb, atol=EPS, rtol=0))):
        raise ValueError('the two clouds do not share one camera-to-base transform')
    return unpack_points(snapshot['target']), unpack_points(snapshot['obstacles'])


class Occupancy:
    backend = 'A'

    def __init__(self, points, config):
        self.points = points[np.argsort(points[:, 0])]
        keys = np.unique(np.floor(points / config.voxel_m).astype(np.int64), axis=0)
        self.voxels = (keys + .5) * config.voxel_m
        self.half = config.voxel_m / 2 + config.inflation_m + config.safety_m
        self.point_x = np.ascontiguousarray(self.points[:, 0])
        self.voxel_x = np.ascontiguousarray(self.voxels[:, 0])

    @staticmethod
    def nearby(sorted_xyz, sorted_x, low, high):
        left = np.searchsorted(sorted_x, low[0], side='left')
        right = np.searchsorted(sorted_x, high[0], side='right')
        points = sorted_xyz[left:right]
        y, z = points[:, 1], points[:, 2]
        return points[(y >= low[1]) & (y <= high[1]) & (z >= low[2]) & (z <= high[2])]

    def distance(self, center, rotation, half):
        """Exact minimum of point-to-physical-box distances at the final pose."""
        extent = np.abs(rotation) @ half
        padding = .025
        while True:
            points = self.nearby(self.points, self.point_x, center - extent - padding, center + extent + padding)
            if len(points):
                outside = np.maximum(np.abs((points - center) @ rotation) - half, 0.)
                distance = float(np.sqrt(np.min(np.sum(outside**2, axis=1))))
                if distance <= padding:
                    return distance
            padding *= 2

    def first_hit(self, center, rotation, half, feed, offsets, step):
        """SAT between OBBs and occupied voxels, covering space between samples."""
        for voxels, retreat in self.intersections(center, rotation, half, feed, offsets, step):
            return voxels[0], retreat
        return None

    def intersections(self, center, rotation, half, feed, offsets, step):
        """Yield all intersecting cells, in the production first-hit order."""
        # Axis-wise padding encloses the voxel swept by half an interval.
        # Thus a continuous translation hit also intersects a padded sample.
        voxel_half = self.half + np.abs(feed) * (step / 2)
        extent = np.abs(rotation) @ half + voxel_half + EPS
        starts = center - offsets[:, None] * feed
        voxels = self.nearby(self.voxels, self.voxel_x, starts.min(0) - extent, starts.max(0) + extent)
        if not len(voxels):
            return
        world = np.eye(3)
        cross = np.cross(world[:, None, :], rotation.T[None, :, :]).reshape(-1, 3)
        lengths = np.linalg.norm(cross, axis=1)
        axes = np.vstack((world, rotation.T, cross[lengths > EPS] / lengths[lengths > EPS, None]))
        bound = np.abs(axes @ rotation) @ half + np.abs(axes) @ voxel_half + EPS
        projection = (voxels - center) @ axes.T
        along = feed @ axes.T
        for offset in offsets:
            hits = np.all(np.abs(projection + offset * along) <= bound, axis=1)
            if hits.any():
                yield voxels[hits], float(offset)

    def sampled_distance(self, center, rotation, half, feed, offsets, bound):
        """Reduce the final-distance bound over the approach sampling positions."""
        positions = center - offsets[:, None] * feed
        extent = np.abs(rotation) @ half + bound + EPS
        points = self.nearby(self.points, self.point_x, positions.min(0) - extent,
                             positions.max(0) + extent)
        if not len(points):
            return bound
        local = (points - center) @ rotation
        along = feed @ rotation
        for offset in offsets:
            outside = np.maximum(np.abs(local + offset * along) - half, 0.)
            bound = min(bound, float(np.sqrt(np.min(np.sum(outside**2, axis=1)))))
        return bound


class SpatialHashOccupancy(Occupancy):
    """Use the validated block hash for row lookup and inherit exact collision tests."""

    def __init__(self, points, config, snapshot):
        super().__init__(points, config)
        self.indexes = {}
        self.index_key = None
        try:
            native_hash = _native_hash_type()
            block_size = config.voxel_m * 8
            self.indexes = {id(xyz): native_hash(xyz, block_size) for xyz in (self.voxels, self.points)}
        except (OSError, ImportError, AttributeError, MemoryError) as exc:
            _warn_hash_fallback(str(exc))
            return
        # Hash the large encoded buffers directly. The rest of the snapshot
        # uses canonical JSON, including frame, TF, segmentation and timing.
        compact = dict(snapshot)
        for name in ('target', 'obstacles'):
            cloud = snapshot.get(name)
            if isinstance(cloud, dict):
                compact[name] = {**cloud, 'data': hashlib.sha256(cloud['data'].encode('ascii')).hexdigest()}
        fingerprint = hashlib.sha256(snapshot_hash(compact).encode('ascii'))
        for xyz in (self.points, self.voxels):
            fingerprint.update(xyz.view(np.uint8))
            xyz.setflags(write=False)
        fingerprint.update(np.asarray((self.half, block_size), dtype='<f8').tobytes())
        self.index_key = (snapshot_tags(snapshot)['scene_id'], fingerprint.hexdigest())
        self.backend = 'B'

    def nearby(self, xyz, sorted_x, low, high):
        index = self.indexes.get(id(xyz))
        rows = None if index is None else index.query(low, high, False)
        return super().nearby(xyz, sorted_x, low, high) if rows is None else xyz[rows]


def _sphere_distance_during_approach(center, velocity, half, travel):
    """Minimum distance from a moving sphere center to a box on a line segment."""
    active = np.abs(velocity) > EPS
    times = ((np.vstack((-half, half))[:, active] - center[active]) / velocity[active]).ravel()
    cuts = np.sort(np.r_[0., times[(times > 0.) & (times < travel)], travel])
    best = np.inf
    best_time = 0.
    for low, high in zip(cuts[:-1], cuts[1:]):
        midpoint = center + (low + high) / 2 * velocity
        outside = np.abs(midpoint) > half
        delta = center[outside] - np.sign(midpoint[outside]) * half[outside]
        speed = velocity[outside]
        norm = speed @ speed
        t = float(np.clip(-(delta @ speed) / norm, low, high)) if norm > EPS**2 else high
        distance = np.linalg.norm(np.maximum(np.abs(center + t * velocity) - half, 0.))
        if distance < best - EPS or (abs(distance - best) <= EPS and t > best_time):
            best, best_time = distance, t
    return best, best_time


def inner_face_mask(box, contacts):
    if box.inner_face is None:
        return np.zeros(len(contacts),dtype=bool)
    axis,sign=box.inner_face
    others=np.arange(3)!=axis
    inner=np.abs(contacts[:,axis]-sign*box.half_size_m[axis])<=EPS
    return inner & np.all(np.abs(contacts[:,others])<box.half_size_m[others]-EPS,axis=1)


def swept_apple_intersections(points, velocity, half, travel):
    # Open-box slabs detect penetration. Tangential sliding does not enter.
    interior=half-EPS
    low=np.zeros(len(points))
    high=np.full(len(points),travel)
    for axis,speed in enumerate(velocity):
        if abs(speed)<=EPS:
            high[np.abs(points[:,axis])>=interior[axis]]=-1.
        else:
            a=(-interior[axis]-points[:,axis])/speed
            b=(interior[axis]-points[:,axis])/speed
            low=np.maximum(low,np.minimum(a,b))
            high=np.minimum(high,np.maximum(a,b))
    hits=np.flatnonzero((low<high)&(high>EPS))
    return hits,high[hits]


class GraspCloudCollision:
    def __init__(self, apple_cloud, obstacle_cloud, apple_center, apple_radius, boxes, config=CollisionConfig(),
                 *, snapshot=None, backend=None):
        self.apple = np.asarray(apple_cloud, float).reshape(-1, 3)
        obstacles = np.asarray(obstacle_cloud, float).reshape(-1, 3)
        self.center = np.asarray(apple_center, float)
        self.radius = float(apple_radius)
        if (not len(self.apple) or not len(obstacles) or not np.isfinite(self.apple).all()
                or not np.isfinite(obstacles).all() or self.center.shape != (3,)
                or not np.isfinite(self.center).all() or not np.isfinite(self.radius)
                or self.radius <= 0 or not boxes):
            raise ValueError('missing or invalid observed geometry')
        # Only the candidate path supplies a validated scene. Standalone
        # callers (including the baseline benchmark) keep their original map.
        if snapshot is not None and (backend or collision_query_backend()) == 'B':
            self.map = SpatialHashOccupancy(obstacles, config, snapshot)
        else:
            self.map = Occupancy(obstacles, config)
        self.boxes, self.config = boxes, config
        steps = int(np.ceil(config.approach_m / (config.voxel_m / 2)))
        self.step = config.approach_m / steps
        self.offsets = (np.arange(steps)[::-1] + .5) * self.step

    def _apple_hit(self, box, center, rotation, feed, approach):
        half = box.half_size_m
        local_center = (self.center - center) @ rotation
        points = (self.apple - center) @ rotation
        if not approach:
            closest = np.clip(local_center, -half, half)
            distance = np.linalg.norm(local_center - closest)
            if distance < self.radius - EPS:
                return Hit(box.name, tuple(center + rotation @ closest), 0., 'apple sphere penetration')
            contacting_points = points[np.all(np.abs(points) <= half + EPS, axis=1)]
            if distance <= self.radius + EPS:
                contacting_points = np.vstack((contacting_points, closest))
            if len(contacting_points):
                contacting_points = contacting_points[~inner_face_mask(box,contacting_points)]
                if len(contacting_points):
                    return Hit(box.name, tuple(center + rotation @ contacting_points[0]), 0., 'unexpected apple contact')
            return None

        velocity = feed @ rotation
        distance, retreat = _sphere_distance_during_approach(
            local_center, velocity, half, self.config.approach_m)
        if distance < self.radius - EPS:
            closest = np.clip(local_center + retreat * velocity, -half, half)
            return Hit(box.name, tuple(center - retreat * feed + rotation @ closest),
                       retreat, 'apple sphere intersects approach')
        hits,retreats=swept_apple_intersections(points,velocity,half,self.config.approach_m)
        if len(hits):
            i = hits[0]
            return Hit(box.name, tuple(self.apple[i]), float(retreats[0]), 'observed apple intersects approach')
        return None

    def evaluate(self, pose, phase_timing=None):
        feed = pose.feed_direction_world
        rotation = pose.rotation_world_from_tcp
        if (not np.isfinite(pose.tcp_world_m).all() or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
                or not np.isclose(np.linalg.det(rotation), 1., atol=1e-8)
                or not np.isclose(np.linalg.norm(feed), 1., atol=1e-8)):
            return Verdict(pose.id, 'UNKNOWN', reason='invalid candidate transform')
        positioned = [(box, *box.world(pose)) for box in self.boxes]
        for box, center, rotation in positioned:
            result = self.map.first_hit(center, rotation, box.half_size_m, feed, np.zeros(1), 0.)
            if result is not None:
                xyz, retreat = result
                gap = self.map.distance(center, rotation, box.half_size_m)
                clearance = self._final_distance(positioned, gap)
                return Verdict(pose.id, 'INVALID_COLLISION', final_environment='FAIL',
                               minimum_final_obstacle_distance_m=clearance,
                               hit=Hit(box.name, tuple(xyz), retreat, 'occupied voxel intersects box', gap))
        clearance = self._final_distance(positioned)
        fields = dict(minimum_final_obstacle_distance_m=clearance, final_environment='PASS')
        for box, center, rotation in positioned:
            hit = self._apple_hit(box, center, rotation, feed, approach=False)
            if hit:
                return Verdict(pose.id, 'INVALID_OBJECT_PENETRATION', final_apple='FAIL', hit=hit, **fields)
        fields['final_apple'] = 'PASS'
        if phase_timing is not None:
            phase_timing['approach_start_ns'] = time.perf_counter_ns()
        for box, center, rotation in positioned:
            result = self.map.first_hit(center, rotation, box.half_size_m, feed, self.offsets, self.step)
            if result is not None:
                xyz, retreat = result
                gap = self.map.distance(center - retreat * feed, rotation, box.half_size_m)
                return Verdict(pose.id, 'INVALID_APPROACH_COLLISION', approach_environment='FAIL',
                               hit=Hit(box.name, tuple(xyz), retreat, 'occupied voxel intersects swept box', gap),
                               **fields)
        fields['approach_environment'] = 'PASS'
        for box, center, rotation in positioned:
            clearance = self.map.sampled_distance(center, rotation, box.half_size_m, feed,
                                                  np.r_[self.offsets, self.config.approach_m], clearance)
        fields['minimum_sampled_approach_obstacle_distance_m'] = clearance
        for box, center, rotation in positioned:
            hit = self._apple_hit(box, center, rotation, feed, approach=True)
            if hit:
                return Verdict(pose.id, 'INVALID_OBJECT_PENETRATION', approach_apple='FAIL', hit=hit, **fields)
        return Verdict(pose.id, 'VALID', approach_apple='PASS', **fields)

    def _final_distance(self, positioned, bound=np.inf):
        for box, center, rotation in positioned:
            if bound == 0:
                break
            bound = min(bound, self.map.distance(center, rotation, box.half_size_m))
        return bound
