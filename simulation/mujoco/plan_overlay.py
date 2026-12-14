"""Render a saved plan-only TCP path using independent MuJoCo FK."""

import json
from pathlib import Path
import time

import mujoco
import numpy as np
from moveit.planning_model import LEGACY_TCP, TCP


class PlanOverlay:
    def __init__(self, model, path=None):
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.path = path or Path(__file__).resolve().parent / 'runtime/mujoco_gui_plan.json'
        self.next_poll = 0.
        self.last_file = None
        self.points = ()
        self.label = ''

    def poll(self, data):
        now = time.monotonic()
        if now < self.next_poll:
            return
        self.next_poll = now + .2
        try:
            stat = self.path.stat()
            identity = stat.st_ino, stat.st_mtime_ns
            if identity == self.last_file:
                return
            self.last_file = identity
            self.points = ()
            report = json.loads(self.path.read_text())
            if not isinstance(report, dict):
                raise ValueError('unexpected plan report')
            if report.get('plan_only') is not True or report.get('status') != 'PLANNED':
                return
            tcp_link = report.get('tcp_link', LEGACY_TCP)
            if tcp_link not in (TCP, LEGACY_TCP):
                raise ValueError('unexpected plan TCP reference')
            trajectory = report['trajectory']
            names = trajectory['joint_names']
            if len(names) != 6 or set(names) != {f'joint{i}' for i in range(1, 7)}:
                raise ValueError('unexpected arm joint names')
            joints = [self.model.joint(name).id for name in names]
            poses = np.asarray([point['positions_rad'] for point in trajectory['points']], dtype=float)
            if poses.ndim != 2 or poses.shape[1] != 6 or len(poses) < 2 or not np.isfinite(poses).all():
                raise ValueError('unexpected arm joint path')
            limits = self.model.jnt_range[joints]
            if (np.any(poses < limits[:, 0] - 1e-8) or np.any(poses > limits[:, 1] + 1e-8)):
                raise ValueError('arm joint path outside model limits')
            self.scratch.qpos[:] = data.qpos
            addresses = self.model.jnt_qposadr[joints]
            indices = np.arange(len(poses))
            samples = np.linspace(0, indices[-1], min(160, 4 * len(poses)))
            positions = [np.interp(samples, indices, column) for column in poses.T]
            path = []
            for pose in zip(*positions):
                self.scratch.qpos[addresses] = pose
                mujoco.mj_kinematics(self.model, self.scratch)
                path.append(self.scratch.site(tcp_link).xpos.copy())
            self.label = f"MuJoCo plan #{report['selected']['candidate_id']}"
            self.points = path
            print(f'[SIM PLAN] {self.label} TCP preview, {len(poses)} joint waypoints', flush=True)
        except FileNotFoundError:
            self.last_file, self.points = None, ()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'[SIM PLAN] Path preview rejected: {exc}', flush=True)

    def draw(self, scene):
        if not self.points or scene.ngeom >= scene.maxgeom:
            return
        rgba = np.array([.78, .44, 1., .85], dtype=np.float32)
        matrix = np.eye(3).ravel()
        endpoint = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(endpoint, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .004),
                           self.points[-1], matrix, rgba)
        endpoint.label = self.label
        endpoint.category = mujoco.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1
        for start, end in zip(self.points, self.points[1:]):
            if scene.ngeom >= scene.maxgeom:
                return
            if np.linalg.norm(end - start) < 1e-9:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), start, matrix, rgba)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2., start, end)
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1
