"""Time-parameterized, simulation-only playback of the GUI MoveIt trajectory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
import tempfile
import time
from types import SimpleNamespace

import mujoco
import numpy as np

from collision_checker import CollisionChecker
from grasp_cloud_collision import GraspCloudCollision, observed_clouds, read_collision_boxes
from grasp_pose_generator import read_gripper_geometry
from grasp_playback_cycle import GraspPlaybackCycle
from grasp_playback_request import ACCEPT_TIMEOUT_S, GUI_PLAN, REQUEST, STATUS, read_message, write_message
from live_arm_pose import LiveArmPose
from live_cloud_scene import LiveCloudScene, load_model
from simulation_model import MODEL

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM / 'moveit'))
from planning_model import ARM_JOINTS, FINGER_JOINTS, ORIENTATION_TOLERANCE_RAD, POSITION_TOLERANCE_M, TCP
from retime_trajectory import retime, write_json
from validate_trajectory import START_TOLERANCE_RAD, archived_scene, endpoint, interpolate, trajectory_inputs, validate

REPORTS = SIM / 'reports/trajectory_playback'
GOAL_HOLD_S = 1.


def plan_hash(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass
class PreparedTrajectory:
    report: dict
    digest: str
    directory: Path
    collision: dict
    timing: dict
    times: np.ndarray
    positions: np.ndarray
    segments: list

    @property
    def candidate_id(self):
        return self.report['selected']['candidate_id']

    @property
    def duration(self):
        return float(self.times[-1] - self.times[0])

    def sample(self, playback_time):
        instant = np.clip(playback_time + self.times[0], self.times[0], self.times[-1])
        index = min(len(self.segments) - 1, np.searchsorted(self.times, instant, side='right') - 1)
        start, duration, coefficients, _ = self.segments[index]
        u = np.clip((instant - start) / duration, 0., 1.)
        q, v, a = [np.polynomial.polynomial.polyval(u, np.polynomial.polynomial.polyder(coefficients, order))
                   / duration**order for order in range(3)]
        if playback_time >= self.duration:
            v.fill(0.)
            a.fill(0.)
        return q, v, a


def prepare_gui_trajectory(path=GUI_PLAN, *, reports=REPORTS, request=None):
    raw = path.read_bytes()
    original = json.loads(raw)
    if not isinstance(original, dict):
        raise ValueError('GUI plan must be a JSON object')
    digest = plan_hash(raw)
    if request is not None and (original.get('status') != 'PLANNED' or original.get('plan_only') is not True
                                or original.get('gui_click_perf_ns') != request['id']
                                or digest != request['digest']
                                or original.get('selected', {}).get('candidate_id') != request['candidate_id']):
        raise ValueError('仿真请求与本轮 MoveIt Plan Only 轨迹不匹配')
    plan_id = original.get('plan_id') or original.get('planning_id') or f'sha256:{digest}'
    archived = original.get('validation_input', {})
    if any(not archived.get(key) for key in ('scene_snapshot', 'mjcf_sha256', 'collision_scene_sha256')):
        raise ValueError('Original scene snapshot and model/collision hashes are required')
    if archived['mjcf_sha256'] != plan_hash(MODEL.read_bytes()):
        raise ValueError('Current MJCF differs from the original planning model')
    started = time.monotonic()
    scaled, timing = retime(original)
    audit, collision = validate(scaled, SimpleNamespace(scene=None, joints=None))
    if raw != path.read_bytes():
        raise ValueError('GUI plan changed during validation; reload the new plan')
    timing.update(plan_id=plan_id, candidate_id=scaled['selected']['candidate_id'],
                  source_plan_sha256=digest, source_plan=str(path), preparation_s=time.monotonic()-started,
                  continuous_limit_validation=audit['quintic_interpolation_limits'],
                  plan_endpoint=audit['endpoint'], trajectory_status=audit['status'])
    collision.update(collision_scene_sha256=archived['collision_scene_sha256'], plan_id=plan_id,
                     candidate_id=timing['candidate_id'], dynamic_status='NOT_RUN')
    approved = audit['status'] == collision['status'] == 'PASS' and collision['scene_status'] == 'VERIFIED'
    scaled.update(playback_plan_id=plan_id, source_plan_sha256=digest, playback_approved=approved, retiming=timing)
    reports.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='run_', dir=reports))
    write_json(directory / 'playback_trajectory.json', scaled)
    write_json(directory / 'trajectory_timing.json', timing)
    write_json(directory / 'collision_validation.json', collision)
    if not approved:
        raise ValueError(f'Preflight failed (trajectory {audit["status"]}, collision {collision["status"]}). {directory}')
    times, positions, velocities, accelerations = trajectory_inputs(scaled)
    if times[0] != 0.:
        raise ValueError('Playback requires a trajectory starting at relative time zero')
    segments, _ = interpolate(times, positions, velocities, accelerations)
    return PreparedTrajectory(scaled, digest, directory, collision, timing, times, positions, segments)


def check_candidate(plan, candidate_id, pose=None):
    if candidate_id != plan.candidate_id:
        raise ValueError(f'Selected #{candidate_id} differs from plan candidate #{plan.candidate_id}')
    if pose is not None:
        target = plan.report['selected']
        difference = np.linalg.norm(pose.tcp_world_m - target['position_m'])
        cosine = np.clip(abs(np.dot(pose.quaternion_wxyz, target['quaternion_wxyz'])), 0., 1.)
        if difference > POSITION_TOLERANCE_M or 2 * np.arccos(cosine) > ORIENTATION_TOLERANCE_RAD:
            raise ValueError(f'Selected #{candidate_id} is from a different pose. Replan for the current selection')


class TrajectoryPlayback:
    """Drive the arm with MuJoCo position actuators and inspect each physical step."""

    def __init__(self, model, data, scene, plan, *, model_path=MODEL, full_grasp=False):
        self.model, self.data, self.scene, self.plan = model, data, scene, plan
        if plan_hash(Path(model_path).read_bytes()) != plan.report['validation_input']['mjcf_sha256']:
            raise ValueError('Loaded Viewer XML differs from the validated planning model')
        joint_ids = [model.joint(name).id for name in ARM_JOINTS]
        self.actuators = np.array([model.actuator(f'position_{name}').id for name in ARM_JOINTS])
        joint_transmission = model.actuator_trntype[self.actuators] == mujoco.mjtTrn.mjTRN_JOINT
        if not np.all(joint_transmission) or not np.array_equal(model.actuator_trnid[self.actuators, 0], joint_ids):
            raise ValueError('Invalid six-axis actuator to joint mapping')
        self.qpos = model.jnt_qposadr[joint_ids]
        self.dof = model.jnt_dofadr[joint_ids]
        self.jaw = [int(model.joint(name).qposadr[0]) for name in FINGER_JOINTS]
        self.jaw_dof = [int(model.joint(name).dofadr[0]) for name in FINGER_JOINTS]
        self.jaw_constraints = [model.equality(f'playback_hold_{name}').id for name in FINGER_JOINTS]
        self.bounds = model.actuator_ctrlrange[self.actuators]
        if not np.all(model.actuator_gear[self.actuators, 0] == 1.):
            raise ValueError('Playback requires direct-drive position actuators')
        self.servo_damping = -model.actuator_biasprm[self.actuators, 2]
        self.reference = mujoco.MjData(model)
        self.inverse_force = np.empty(model.nv)
        self.checker = CollisionChecker(model)
        self.state = 'READY'
        self.first_collision = None
        self.contact_status = 'PENDING'
        self.samples = []
        self.trace = None
        self.due = 0.
        self.expected = plan.positions[0].copy()
        self.elapsed = 0.
        self.actual = data.qpos[self.qpos].copy()
        self.full_grasp = full_grasp
        self.grasp = None

    def start(self):
        apple_fixed = self.scene.apple_mocap >= 0 or self.scene.apple_anchor >= 0
        if self.state != 'READY' or not self.plan.report['playback_approved'] or not apple_fixed:
            raise ValueError('A validated trajectory and frozen apple model are required')
        if self.full_grasp and self.scene.apple_anchor < 0:
            raise ValueError('当前 Viewer 未加载完整抓取仿真模型')
        start = self.data.qpos[self.qpos]
        self.start_error = float(np.max(abs(start - self.expected)))
        if not np.isfinite(start).all() or self.start_error > START_TOLERANCE_RAD:
            raise ValueError(f'Arm differs from plan start by {self.start_error:.6f} rad; limit {START_TOLERANCE_RAD:.3f} rad')
        jaw_start = np.asarray(self.plan.report['start_rad_m'][-len(FINGER_JOINTS):])
        if not np.allclose(self.data.qpos[self.jaw], jaw_start, atol=1e-6, rtol=0.):
            raise ValueError('MuJoCo jaw opening differs from the validated start state')
        # The audited scene and the dynamics scene independently reproduce the same geometry hash.
        rebuilt, reason = archived_scene(self.plan.report, SimpleNamespace(scene=None), self.model, self.data)
        if rebuilt is None:
            raise ValueError(reason)
        self.scene = rebuilt
        apple_cloud, obstacles = observed_clouds(rebuilt.snapshot, self.data)
        geometry = read_gripper_geometry(self.model, self.data)
        self.apple = GraspCloudCollision(apple_cloud, obstacles, rebuilt.sphere_center, rebuilt.sphere_radius,
                                        read_collision_boxes(self.model, self.data, geometry))
        if self.full_grasp:
            self.grasp = GraspPlaybackCycle(self, jaw_start)
        self.trace = (self.plan.directory / 'playback_log.txt').open('x', encoding='utf-8')
        self.model.eq_data[self.jaw_constraints, 0] = jaw_start - self.model.qpos0[self.jaw]
        self.data.eq_active[self.jaw_constraints] = True
        self.initial_sim_time = self.data.time
        self.last_sim_time = self.data.time
        self.actual = start.copy()
        self.last_position = self.actual.copy()
        self.prior_force = self.data.qfrc_applied[self.dof].copy()
        self.state = 'RUNNING'
        self.trace.write(json.dumps(dict(event='start', plan_id=self.plan.timing['plan_id'], jaw_opening_m=jaw_start.tolist(),
                                        candidate_id=self.plan.candidate_id, timestep_s=self.model.opt.timestep,
                                        start_max_error_rad=self.start_error)) + '\n')
        if not self.check_collision():
            self.finish('COLLISION')

    def check_collision(self):
        contacts = self.checker.read(self.data)
        hit = next((asdict(contact) for contact in contacts if contact.forbidden), None)
        if hit is None and self.grasp is not None and self.grasp.phase not in ('PRE_GRASP', 'APPROACH'):
            hit = self.grasp.check_contacts(self, contacts)
        elif hit is None:
            for box in self.apple.boxes:
                geom = self.data.geom(box.name)
                violation = self.apple._apple_hit(box, geom.xpos, geom.xmat.reshape(3, 3), None, approach=False)
                if violation:
                    local_center = (self.apple.center - geom.xpos) @ geom.xmat.reshape(3, 3)
                    offset = np.maximum(abs(local_center) - box.half_size_m, 0.)
                    hit = dict(category='target_collision', geom1=box.name, geom2='apple_geom_collision',
                               sphere_box_signed_gap_m=float(np.linalg.norm(offset) - self.apple.radius),
                               **asdict(violation))
                    break
        self.contact_status = 'FORBIDDEN' if hit else 'ALLOWED_APPLE' if any(
            c.category == 'legal_grasp' for c in contacts) else 'CLEAR'
        if hit:
            self.first_collision = dict(time_s=self.elapsed, contact=hit)
        return hit is None

    def step(self):
        if self.state != 'RUNNING':
            return
        if self.first_collision is not None:
            self.finish('COLLISION')
            return
        if self.data.time != self.last_sim_time or not np.array_equal(self.data.qpos[self.qpos], self.last_position):
            self.finish('SIMULATION_STATE_CHANGED')
            return
        dt = self.model.opt.timestep
        command, velocity, acceleration = self.sample()
        if np.any(command < self.bounds[:, 0] - 1e-8) or np.any(command > self.bounds[:, 1] + 1e-8):
            self.finish('CONTROL_RANGE')
            return
        self.data.ctrl[self.actuators] = command
        if self.grasp is not None:
            self.grasp.drive_jaws(self, dt)
        # Feed forward the modeled load. Reference state belongs to a scratch
        # model state only; main-arm motion is integrated by mj_step.
        reference = self.reference
        reference.qpos[:] = self.data.qpos
        reference.qpos[self.qpos] = command
        reference.qvel[self.dof] = velocity
        reference.qacc[self.dof] = acceleration
        mujoco.mj_kinematics(self.model, reference)
        mujoco.mj_comPos(self.model, reference)
        mujoco.mj_comVel(self.model, reference)
        mujoco.mj_passive(self.model, reference)
        mujoco.mj_rne(self.model, reference, 1, self.inverse_force)
        # Subtract existing passive forces, including MJCF gravity compensation,
        # so they are not applied twice. Account for the servo's velocity damping.
        feedforward = self.inverse_force[self.dof] - reference.qfrc_passive[self.dof] + self.servo_damping * velocity
        self.data.qfrc_applied[self.dof] = feedforward
        mujoco.mj_step(self.model, self.data)
        if self.data.time <= self.last_sim_time or not np.isfinite(self.data.qpos[self.qpos]).all():
            self.finish('SIMULATION_ERROR')
            return
        # mj_step solves contacts for the pre-integration state. Inspect the integrated pose as well.
        mujoco.mj_fwdPosition(self.model, self.data)
        self.last_sim_time = self.data.time
        self.elapsed = self.data.time - self.initial_sim_time
        self.expected = self.sample()[0]
        self.actual = self.data.qpos[self.qpos].copy()
        self.last_position = self.actual.copy()
        clear = self.check_collision()
        tcp = self.data.site(TCP).xpos.copy()
        error = self.actual - self.expected
        self.samples.append((self.elapsed, error, tcp))
        self.trace.write(json.dumps(dict(time_s=self.elapsed, expected_rad=self.expected.tolist(),
                                         actual_rad=self.actual.tolist(), error_rad=error.tolist(),
                                         ctrl=self.data.ctrl[self.actuators].tolist(), feedforward_nm=feedforward.tolist(),
                                         tcp_m=tcp.tolist(), jaw_m=self.data.qpos[self.jaw].tolist(),
                                         jaw_force_n=self.data.actuator_force[self.grasp.actuators].tolist() if self.grasp else None,
                                         collision=self.contact_status,
                                         phase=self.grasp.phase if self.grasp else 'APPROACH'), allow_nan=False) + '\n')
        if not clear:
            self.finish('COLLISION')
        elif self.grasp is not None:
            reason = self.grasp.advance(self, endpoint, GOAL_HOLD_S)
            if reason:
                self.finish(reason)
        elif self.elapsed >= self.plan.duration + GOAL_HOLD_S:
            self.finish('COMPLETED')

    def sample(self):
        return self.grasp.sample(self.plan, self.elapsed) if self.grasp else self.plan.sample(self.elapsed)

    def advance(self, wall_delta):
        if self.state == 'RUNNING':
            self.due += min(.1, max(0., wall_delta))
            while self.state == 'RUNNING' and self.elapsed + self.model.opt.timestep <= self.due + 1e-9:
                self.step()

    def toggle_pause(self):
        if self.state in ('RUNNING', 'PAUSED'):
            self.state = 'PAUSED' if self.state == 'RUNNING' else 'RUNNING'
            self.due = self.elapsed
            self.trace.write(json.dumps(dict(event=self.state, time_s=self.elapsed)) + '\n')

    def finish(self, reason):
        if self.state not in ('RUNNING', 'PAUSED'):
            return
        finished_steps = reason == 'COMPLETED'
        goal = self.grasp.endpoint if self.grasp else (
            endpoint(self.model, self.data, self.plan.report, self.scene) if finished_steps else None)
        if goal is not None and not (goal['meets_position_goal'] and goal['meets_orientation_goal']):
            reason = 'TARGET_MISS'
        self.state = reason
        self.data.qfrc_applied[self.dof] = self.prior_force
        self.data.eq_active[self.jaw_constraints] = False
        errors = np.asarray([sample[1] for sample in self.samples])
        stats = dict(status=reason, steps=len(errors), simulation_elapsed_s=self.elapsed,
                     start_error_rad=self.start_error,
                     max_abs_error_rad=np.max(abs(errors), axis=0).tolist() if len(errors) else None,
                     rms_error_rad=np.sqrt(np.mean(errors**2, axis=0)).tolist() if len(errors) else None,
                     final_error_rad=(self.actual-self.expected).tolist(), joint_names=list(ARM_JOINTS),
                     last_tcp_world_m=self.data.site(TCP).xpos.tolist(),
                     remaining_tcp_goal_distance_m=float(np.linalg.norm(
                         self.data.site(TCP).xpos - self.plan.report['selected']['position_m'])))
        if goal is not None:
            stats['endpoint'] = goal
        if self.grasp is not None:
            stats.update(last_phase=self.grasp.phase, apple_carried_m=self.grasp.carried_m)
        self.trace.write(json.dumps(dict(event=reason, time_s=self.elapsed, first_collision=self.first_collision)) + '\n')
        self.trace.close()
        write_json(self.plan.directory / 'tracking_error.json', stats)
        dynamic_status = 'PASS' if reason == 'COMPLETED' else 'FAIL' if self.first_collision else 'INCOMPLETE'
        write_json(self.plan.directory / 'collision_validation.json',
                   dict(self.plan.collision, dynamic_status=dynamic_status, dynamic_steps=len(errors),
                        first_dynamic_collision=self.first_collision))
        print(f'[PLAYBACK] {reason} after {self.elapsed:.3f} s. {self.plan.directory}', flush=True)

    def draw(self, scene):
        if len(self.samples) < 2:
            return
        indices = np.linspace(0, len(self.samples)-1, min(256, len(self.samples)), dtype=int)
        points = [self.samples[index][2] for index in indices]
        rgba = np.array([.05, .88, .88, .95], dtype=np.float32)
        for start, end in zip(points, points[1:]):
            if scene.ngeom >= scene.maxgeom:
                break
            if np.linalg.norm(end-start) > 1e-8:
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), start, np.eye(3).ravel(), rgba)
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2., start, end)
                geom.category = mujoco.mjtCatBit.mjCAT_DECOR
                scene.ngeom += 1


class PlaybackView:
    """Viewer keyboard, playback ownership and measured-state handoff."""

    def __init__(self, model, data, scene, arm, candidates, *, model_path=MODEL):
        self.model, self.data, self.scene, self.arm = model, data, scene, arm
        self.model_path = model_path
        self.candidates = candidates
        self.keys = SimpleQueue()
        self.preflight = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mujoco-preflight')
        self.pending = self.plan = self.player = None
        self.returning = False
        self.frozen = False
        self.release_at = None
        self.message = 'GUI starts grasp automatically   SPACE/R for arm-only replay'
        self.request = None
        self.request_poll_at = 0.
        self.pending_is_request = False
        self.reported_phase = None

    def on_key(self, key):
        self.keys.put(key)

    def status(self, message):
        self.message = message
        print(f'[PLAYBACK] {message}', flush=True)

    def reload(self, request=None):
        if self.pending is None:
            self.plan = self.player = None
            self.pending_is_request = request is not None
            self.pending = self.preflight.submit(prepare_gui_trajectory, request=request)
            self.status('Validating the current GUI plan and frozen scene')

    def request_status(self, state, *, phase=None, detail=None, finish=False):
        if self.request is None:
            return
        write_message(STATUS, dict(id=self.request['id'], state=state, phase=phase, detail=detail,
                                   report_dir=str(self.player.plan.directory) if self.player else None))
        if finish:
            self.request = None

    def poll_request(self, now):
        if now < self.request_poll_at:
            return
        self.request_poll_at = now + .1
        request = read_message(REQUEST)
        if self.request is not None:
            if request.get('id') != self.request['id'] or request.get('cancelled'):
                if self.frozen:
                    self.player.finish('ABORTED')
                self.request_status('ABORTED', finish=True)
            return
        if not isinstance(request.get('id'), int) or request.get('cancelled'):
            return
        if read_message(STATUS).get('id') == request['id']:
            return
        if not isinstance(request.get('submitted_ns'), int):
            return
        age = (time.perf_counter_ns() - request['submitted_ns']) / 1e9
        if not 0 <= age <= ACCEPT_TIMEOUT_S:
            return
        self.request = request
        if self.frozen or self.pending is not None:
            self.request_status('FAILED', detail='Viewer 正在进行另一项回放或校验', finish=True)
            return
        self.request_status('VALIDATING')
        self.reload(request)

    def start(self, *, full_grasp=False):
        if self.frozen:
            return
        if self.returning or not self.arm.receiving:
            raise ValueError('Waiting for fresh measured arm state and LIVE synchronization')
        if full_grasp:
            if self.plan.digest != plan_hash(GUI_PLAN.read_bytes()):
                raise ValueError('GUI 规划在仿真校验后已经更新')
        else:
            entry = (self.candidates.selected_entry() if self.candidates is not None
                     and not self.candidates.hidden and self.scene.valid() else None)
            if entry is None:
                raise ValueError('Select the plan candidate in a valid Viewer scene')
            candidate, verdict = entry
            if self.plan is None or self.plan.digest != plan_hash(GUI_PLAN.read_bytes()):
                self.reload()
                return
            check_candidate(self.plan, candidate.id, candidate)
            if verdict.status != 'VALID':
                raise ValueError(f'Selected #{candidate.id} is not a valid candidate in the Viewer')
        player = TrajectoryPlayback(self.model, self.data, self.scene, self.plan, model_path=self.model_path,
                                    full_grasp=full_grasp)
        try:
            player.start()
        except Exception:
            # Restore the live geometry on the next poll if installing the archive was interrupted.
            self.scene.seen = 0
            raise
        self.player = player
        self.frozen = True
        self.release_at = None
        self.status(f'Playing candidate #{player.plan.candidate_id}; P pause/resume, ESC abort')
        if full_grasp:
            self.reported_phase = player.grasp.phase
            self.request_status('RUNNING', phase=self.reported_phase)

    def tick(self, now, wall_delta):
        self.arm.poll(apply=False)
        self.poll_request(now)
        if self.pending is not None and self.pending.done():
            pending, self.pending = self.pending, None
            automated = self.pending_is_request
            self.pending_is_request = False
            try:
                plan = pending.result()
                if automated and self.request is not None:
                    self.plan = plan
                    self.start(full_grasp=True)
                elif not automated:
                    self.plan = plan
                    self.status(f'Plan #{self.plan.candidate_id} approved; SPACE start with that candidate selected')
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                self.status(str(exc))
                if automated:
                    self.request_status('FAILED', detail=str(exc), finish=True)
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                break
            try:
                if key == ord(' '):
                    if self.request is None:
                        self.start()
                elif key == 256 and self.frozen:
                    self.player.finish('ABORTED')
                elif key == 256 and self.request is not None:
                    self.request_status('ABORTED', finish=True)
                elif key == ord('P') and self.frozen:
                    self.player.toggle_pause()
                elif key == ord('R') and not self.frozen and self.request is None:
                    self.reload()
                    if self.candidates is not None:
                        self.candidates.on_key(key)
                elif not self.frozen and self.candidates is not None:
                    self.candidates.on_key(key)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                self.status(str(exc))
        if self.frozen:
            self.player.advance(wall_delta)
            if self.request is not None and self.player.grasp.phase != self.reported_phase:
                self.reported_phase = self.player.grasp.phase
                self.request_status('RUNNING', phase=self.reported_phase)
            if self.player.state not in ('RUNNING', 'PAUSED'):
                if self.release_at is None:
                    self.status(self.player.state)
                    if self.request is not None:
                        detail = None
                        if self.player.first_collision is not None:
                            hit = self.player.first_collision['contact']
                            detail = f"{self.player.grasp.phase} · {hit.get('geom1') or hit.get('geom')} / {hit.get('geom2')}"
                        self.request_status(self.player.state, phase=self.player.grasp.phase, detail=detail, finish=True)
                    self.release_at = now + .5
                elif now >= self.release_at:
                    self.frozen = False
                    self.returning = True
                    self.plan = None
                    self.scene.seen = 0
                    if self.player.grasp is not None:
                        self.data.qpos[self.player.jaw] = self.model.qpos0[self.player.jaw]
                        self.data.qvel[self.player.jaw_dof] = 0.
                        self.data.ctrl[self.player.grasp.actuators] = self.model.qpos0[self.player.jaw]
                    self.status(f'{self.player.state}; synchronizing LIVE display')
        if not self.frozen:
            slew = .35 * min(.1, max(0., wall_delta)) if self.returning else None
            self.arm.poll(slew_rad=slew)
            if self.returning and self.arm.receiving and np.max(abs(
                    self.data.qpos[self.arm.qpos_addresses]-self.arm.positions)) <= 1e-9:
                self.returning = False

    def hud(self):
        mode = 'PLAYBACK' if self.frozen else 'LIVE (sync)' if self.returning else 'LIVE'
        lines = [f'{mode}  {self.message}']
        if self.player is not None:
            player = self.player
            tcp = self.data.site(TCP).xpos if self.frozen else (
                player.samples[-1][2] if player.samples else self.data.site(TCP).xpos)
            def format_values(values):
                return '  '.join(f'{value:.3f}' for value in values)
            progress = (f'{player.elapsed:.2f} s' if player.grasp is not None else
                        f'{min(player.elapsed, player.plan.duration):.2f} / {player.plan.duration:.2f} s')
            lines.extend((f'#{player.plan.candidate_id}  {progress}   {player.state}   {player.contact_status}',
                          f'q (rad)  {format_values(player.actual)}',
                          f'target   {format_values(player.expected)}',
                          f'error    {format_values(player.actual-player.expected)}',
                          f'TCP (m)  {format_values(tcp)}'))
            if player.grasp is not None:
                lines.append(f'{player.grasp.phase}   apple travel {player.grasp.carried_m * 1000:.1f} mm')
        return '\n'.join(lines)

    def close(self):
        if self.player is not None:
            self.player.finish('VIEWER_CLOSED')
        if self.request is not None:
            self.request_status('VIEWER_CLOSED', finish=True)
        self.preflight.shutdown(wait=False, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-candidate', type=int, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--reports', type=Path, default=REPORTS)
    args = parser.parse_args()
    try:
        plan = prepare_gui_trajectory(reports=args.reports)
        check_candidate(plan, args.expected_candidate)
        print(f'[PLAYBACK] Approved #{plan.candidate_id}, {plan.duration:.3f} s. {plan.directory}', flush=True)
        if args.prepare_only:
            return 0
        model = load_model(MODEL, fixed_apple=True)
        data = mujoco.MjData(model)
        live = LiveArmPose(model, data)
        if not live.poll():
            raise ValueError('Fresh measured arm state is required for the headless dynamics test')
        playback = TrajectoryPlayback(model, data, LiveCloudScene(model, data), plan)
        playback.start()
        try:
            while playback.state == 'RUNNING':
                playback.step()
        finally:
            playback.finish('ABORTED')
        return 0 if playback.state == 'COMPLETED' else 1
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f'[PLAYBACK] {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
