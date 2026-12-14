"""Frame pairing, unchanged scene preparation, and original obstacle row lineage."""
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from time import monotonic, perf_counter_ns, sleep
from types import SimpleNamespace

import mujoco
import numpy as np

from kernels import SIM
from cloud_transport import unpack_points
from grasp_cloud_collision import CollisionConfig, observed_clouds, read_collision_boxes
from grasp_pose_generator import generate_grasp_poses, read_gripper_geometry
from live_cloud_scene import LiveCloudScene, load_model
from scene_freshness import scene_age
from simulation_model import MODEL

BENCH = Path(__file__).resolve().parents[1]
REPORTS = SIM / 'reports'
HISTORIC = REPORTS / 'ttl_bottleneck_audit/run_zeemL8/candidate_fixture'
SOURCE = REPORTS / 'grasp_candidates_stage1/frozen_scene.json'
ARCHIVE = REPORTS / 'cloud_occupancy_diagnosis/bridge_snapshots.tar.gz'


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def pose_from_json(row):
    return SimpleNamespace(**{key:np.asarray(value,float) if isinstance(value,list) else value
                              for key,value in row.items()})


def history():
    started = perf_counter_ns()
    snapshot = json.loads(SOURCE.read_text())
    summary = json.loads((HISTORIC/'summary_visualization.json').read_text())
    assert snapshot['source_stamps'] == summary['source_stamps']
    rows = json.loads((HISTORIC/'candidates.json').read_text())
    assert len(rows) == 136 and [row['pose']['id'] for row in rows] == list(range(136))
    config = CollisionConfig(**summary['collision_config'])
    return snapshot, [pose_from_json(row['pose']) for row in rows], [row['collision'] for row in rows], config, perf_counter_ns()-started


class SceneBuilder:
    def __init__(self):
        self.model = load_model(MODEL)
        self.data = mujoco.MjData(self.model)
        self.scene = LiveCloudScene(self.model,self.data)
        self.arm = [self.model.joint(f'joint{i}').qposadr[0] for i in range(1,7)]

    def prepare(self, snapshot, joints=None, poses=None, config=CollisionConfig()):
        start = perf_counter_ns()
        mujoco.mj_resetData(self.model,self.data)
        if joints is not None:
            self.data.qpos[self.arm] = joints['positions_rad']
        else:
            # The historical collision fixture reset the model and used its defaults.
            self.scene = LiveCloudScene(self.model,self.data)
        with redirect_stdout(io.StringIO()):
            self.scene.apply(snapshot,require_fresh=False)
        apple, original = observed_clouds(snapshot,self.data)
        if len(self.scene.reassigned_apple_points):
            apple = np.concatenate((apple,self.scene.reassigned_apple_points))
        geometry = read_gripper_geometry(self.model,self.data)
        boxes = read_collision_boxes(self.model,self.data,geometry)
        prepared = perf_counter_ns()
        if poses is None:
            poses = generate_grasp_poses(self.scene.sphere_center,self.scene.target,self.scene.sphere_radius,
                                         geometry,camera_origin=snapshot.get('sensor_origin_base')).candidates
        pose_ns = perf_counter_ns()-prepared
        assert len(poses)==136
        payload = dict(frame=snapshot['frame'], boxes=np.asarray(self.scene.completion_boxes).tolist(),
                       ground=self.scene.ground_plane,apple=dict(center_m=self.scene.sphere_center.tolist(),
                                                               radius_m=self.scene.sphere_radius))
        return SimpleNamespace(apple=apple, obstacles=self.scene.candidate_obstacles, original=original,
                               center=self.scene.sphere_center, radius=self.scene.sphere_radius, boxes=boxes,
                               config=config, poses=poses, tcp=self.data.site('gripper_tip_center').xpos.copy(),
                               source_stamps=snapshot['source_stamps'], scene_sha256=digest(snapshot),
                               joint_stamp_ns=None if joints is None else joints['stamp_ns'], payload=payload,
                               preprocess_ns=prepared-start, generated_pose_ns=pose_ns)


def source_rows(inputs):
    points = inputs.original
    combined = np.concatenate((points,inputs.obstacles))
    _, inverse = np.unique(combined,axis=0,return_inverse=True)
    keep = np.isin(inverse[:len(points)],np.unique(inverse[len(points):]))
    np.testing.assert_array_equal(points[keep],inputs.obstacles)
    row_ids=np.flatnonzero(keep)
    keys, inverse = np.unique(np.floor(inputs.obstacles/inputs.config.voxel_m).astype(np.int64),axis=0,
                              return_inverse=True)
    order = np.argsort(inverse,kind='stable')
    indptr = np.r_[0,np.cumsum(np.bincount(inverse))]
    return keys, indptr, row_ids[order]


def live_observations(count):
    last = -np.inf
    for _ in range(count):
        deadline=monotonic()+10
        while monotonic()<deadline:
            start=perf_counter_ns()
            scene=json.loads((SIM/'runtime/scene.json').read_text())
            joints=json.loads((SIM/'runtime/live_arm.json').read_text())
            elapsed=perf_counter_ns()-start
            now=monotonic()
            age=scene_age(scene,now_monotonic=now)
            joint_age=now-joints['received_monotonic']
            stamp=scene['source_stamps'][0]
            if stamp>last and 0<=age<=2 and 0<=joint_age<=1 and abs(age-joint_age)<=1:
                last=stamp
                yield scene,joints,elapsed,age
                break
            sleep(.08)
        else:
            raise RuntimeError('No new synchronized frame in the active bridge cache')
