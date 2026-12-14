#!/usr/bin/env python3
"""Maintain one complete scene/candidate cache from the latest available RGB-D pair."""
import argparse
from collections import deque
import csv
import fcntl
import hashlib
import json
import logging
import os
import signal
from pathlib import Path
import sys
import time
import uuid

import mujoco
import numpy as np

SIM = Path(__file__).resolve().parent
sys.path[:0] = [str(SIM.parents[1]), str(SIM / 'moveit')]
from cloud_transport import unpack_points
from geometry_completion import sphere_from_cloud
from moveit.joint_motion_rank import rank_by_joint_travel
from moveit.prepare_grasp_request import new_preparation_scene, prepare
from moveit.planning_model import ARM_JOINTS, MODEL
from grasp_pose_generator import GraspPose
from simulation.mujoco.pick_snapshots import (
    PICK_ACTIVE, PICK_DIR, PICK_IN_FLIGHT, PICK_OBSERVATION, PICK_PINNED, SNAPSHOT_NAME,
    pick_handoff, publish_snapshot, retained_snapshot_ids, snapshot_path,
)
from simulation.mujoco.scene_versions import ARM, CACHE, RUNTIME, SCENE, STATUS, TARGET, read_message, write_message


WINDOW = 30
VOXEL_M = .005
CENTER_CHANGE_M = .003
RADIUS_CHANGE_M = .0015
RANK_CHANGE_RAD = np.radians(.25)
LOGGER = logging.getLogger('resident_perception')
CSV_COLUMNS = ('observation', 'target_id', 'source_stamp', 'joint_stamp_ns', 'scene_version', 'window',
               'state', 'recomputed', 'input_ms', 'candidate_ms', 'publish_ms', 'valid_candidates', 'reason')


def occupied_digest(points):
    cells = np.unique(np.floor(points / VOXEL_M).astype(np.int32), axis=0)
    return hashlib.sha256(cells.tobytes()).hexdigest()


class Resident:
    def __init__(self, *, replay=False, stats=None):
        self.replay = replay
        self.stats = stats
        self.epoch = uuid.uuid4().hex
        self.revision = 0
        self.window = deque(maxlen=WINDOW)
        self.target = self.request_id = self.last_observation = self.last_source = None
        self.cache = self.geometry = None
        self.observations = 0
        self.stage = 'startup'
        self.pick_snapshots = {}
        self.pick_watch = {}
        self.pick_evidence = None
        self._reset_pick_watch()
        if not self.replay:
            # The resident already holds the sole producer lock. Old epochs
            # are unusable once the new watch record has been published.
            with pick_handoff():
                for path in (PICK_ACTIVE, PICK_PINNED, PICK_IN_FLIGHT):
                    path.unlink(missing_ok=True)
                for path in PICK_DIR.glob('*.json'):
                    if SNAPSHOT_NAME.fullmatch(path.stem):
                        path.unlink(missing_ok=True)
        self.publish('STARTING', '正在加载碰撞模型')
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.scene = new_preparation_scene(reference_model=self.model)
        self.publish('WAITING', '请选择苹果')

    def publish(self, state, reason=''):
        cache = self.cache or {}
        best = (cache.get('goals') or [{}])[0]
        write_message(STATUS, dict(state=state, reason=reason, producer_pid=os.getpid(),
                                  version=cache.get('scene_version'),
                                  target_id=self.target, request_id=self.request_id, replay=self.replay,
                                  last_observation=self.last_observation,
                                  source_stamp=self.last_source, window=len(self.window),
                                  observations=self.observations, best=best.get('candidate_id'),
                                  preview_pose=best.get('preview_pose'), preview_verdict=best.get('preview_verdict'),
                                  apple=cache.get('apple'), valid_candidates=len(cache.get('goals', [])),
                                  candidate_grid=cache.get('candidate_grid_size')))

    def _write_pick_watch(self):
        if not self.replay:
            write_message(PICK_OBSERVATION, self.pick_watch)

    def _reset_pick_watch(self):
        self.pick_watch = dict(producer=self.epoch, target_id=self.target, request_id=self.request_id,
                               invalid_reason='等待当前目标的已验证观测', revoked={})
        self.pick_evidence = None
        self._write_pick_watch()

    def _prune_pick_snapshots(self):
        retained = retained_snapshot_ids()
        for key in tuple(self.pick_snapshots):
            if key not in retained:
                snapshot_path(key).unlink(missing_ok=True)
                self.pick_snapshots.pop(key)
                self.pick_watch['revoked'].pop(key, None)

    def _invalidate_pick(self, reason):
        if self.replay:
            return
        self.pick_evidence = None
        self.pick_watch['invalid_reason'] = reason
        self.pick_watch['revoked'].update(
            {key: reason for key in self.pick_snapshots})
        self._write_pick_watch()

    def _accept_pick_observation(self, snapshot, robust, observed_at):
        if self.replay:
            return
        self.pick_evidence = dict(source_stamps=list(snapshot['source_stamps']),
                                  captured_monotonic=snapshot['received_monotonic'],
                                  observed_apple=robust.tolist(), target_track=snapshot.get('target_track'))
        self.pick_watch.update(last_observation=observed_at,
                               source_stamp=snapshot['source_stamps'][0], invalid_reason='')
        for key, item in self.pick_snapshots.items():
            previous = np.asarray(item['observed_apple'])
            if (np.linalg.norm(previous[:3]-robust[:3]) > CENTER_CHANGE_M
                    or abs(previous[3]-robust[3]) > RADIUS_CHANGE_M):
                self.pick_watch['revoked'][key] = '新观测确认苹果位置或大小已变化'
        self._write_pick_watch()

    def _validate_unlocked_picks(self, detector):
        # Serialize admission rechecks with click and claim so locked poses
        # cannot enter this detector while a new observation is processed.
        with pick_handoff():
            locked = {read_message(path).get('snapshot_id') for path in (PICK_PINNED, PICK_IN_FLIGHT)}
            revoked = self.pick_watch['revoked']
            for key, item in self.pick_snapshots.items():
                if key in locked or key in revoked:
                    continue
                if item['target_id'] != self.target or item['request_id'] != self.request_id:
                    continue
                fields = {name: np.asarray(value) if isinstance(value, list) else value
                          for name, value in item['goals'][0]['preview_pose'].items()}
                if detector is None or detector.evaluate(GraspPose(**fields)).status != 'VALID':
                    revoked[key] = '待锁定候选未通过新场景的碰撞复核'
            self._write_pick_watch()

    def _publish_pick_snapshot(self):
        if self.replay or self.pick_evidence is None:
            return
        plan = self.cache
        payload = {key: plan[key] for key in ('frame', 'tcp_link', 'scene_version', 'target_id',
                                              'joint_stamp_ns', 'start_joint_names', 'start_rad_m',
                                              'apple', 'goals', 'candidate_grid_size', 'collision_backend')}
        payload.update(self.pick_evidence, snapshot_id=uuid.uuid4().hex, producer=self.epoch,
                       request_id=self.request_id, candidate_id=plan['goals'][0]['candidate_id'],
                       valid_candidates=len(plan['goals']), valid=True, replay=False,
                       pose_source_stamps=list(plan['source_stamps']))
        with pick_handoff():
            publish_snapshot(payload)
            self.pick_snapshots[payload['snapshot_id']] = payload
            self._prune_pick_snapshots()
            self._write_pick_watch()

    def reset(self, target, request_id):
        self.target, self.request_id = target, request_id
        self.window.clear()
        self.geometry = self.cache = self.last_source = self.last_observation = None
        self._reset_pick_watch()
        self.publish('WAITING', '等待选中苹果的同帧观测')

    def record(self, **row):
        if self.stats:
            try:
                self.stats.writerow(row)
            except OSError:
                LOGGER.warning('Optional stats sink failed; disabling CSV output', exc_info=True)
                self.stats = None

    def validate(self, snapshot, joints):
        stamps, frames = snapshot['source_stamps'], snapshot['source_frames']
        if (snapshot['frame'] != 'base_link' or snapshot['cloud_source'] != 'observed'
                or len(stamps) != 2 or len(frames) != 2 or frames[0] != frames[1]
                or stamps[0] <= 0 or stamps[0] != stamps[1]):
            raise ValueError('目标和环境点云没有同帧对齐')
        for kind in ('target', 'obstacles'):
            transform = snapshot['source_transforms'][kind]
            if (transform['stamp'] != stamps[0] or len(transform['translation']) != 3
                    or len(transform['rotation_xyzw']) != 4
                    or not np.isfinite(transform['translation'] + transform['rotation_xyzw']).all()):
                raise ValueError('缺少对应时刻的有效 TF')
        q = np.asarray(joints['positions_rad'], dtype=float)
        if (tuple(joints['joint_names']) != ARM_JOINTS or q.shape != (6,) or not np.isfinite(q).all()
                or not joints.get('stamp_ns')):
            raise ValueError('六轴反馈无效')
        if not self.replay:
            joint_time = float(joints['received_monotonic'])
            if abs(joint_time - snapshot['received_monotonic']) > 1.:
                raise ValueError('点云与六轴反馈未同步')
        return q

    def rank(self, joints, q):
        goals = sorted(self.cache['goals'], key=lambda item: (-item['clearance_m'], item['candidate_id']))
        targets = [(goal, np.asarray(goal['pregrasp_position_m']), np.asarray(goal['position_m'])) for goal in goals]
        self.cache['goals'] = rank_by_joint_travel(self.model, q, targets)
        self.cache['start_rad_m'][:6] = q.tolist()
        self.cache['joint_stamp_ns'] = joints['stamp_ns']
        self.cache['validation_input']['measured_joint_state'] = joints

    def update(self, snapshot, joints, input_ms=0.):
        self.stage = 'observation_validation'
        if not self.replay and snapshot.get('target_id') != self.target:
            self.cache = self.geometry = None
            self.window.clear()
            self._invalidate_pick('新观测证实苹果已改变或丢失')
            raise ValueError('场景与已确认苹果 ID 不同')
        matched = snapshot.get('joint_feedback', joints)
        self.validate(snapshot, matched)
        q = np.asarray(joints['positions_rad'], dtype=float)
        if (q.shape != (6,) or not np.isfinite(q).all() or tuple(joints['joint_names']) != ARM_JOINTS
                or not joints.get('stamp_ns') or (not self.replay and not 0 <= time.monotonic()-joints['received_monotonic'] <= 1.)):
            raise ValueError('等待新的六轴反馈')
        stamp = snapshot['source_stamps'][0]
        if self.last_source is not None and stamp <= self.last_source:
            return
        self.stage = 'processing_status'
        self.publish('PROCESSING', '检查新场景和抓取候选')
        started = time.perf_counter()
        observed_at = float(snapshot.get('cache_updated_monotonic', time.monotonic()))
        self.last_observation, self.last_source = observed_at, stamp
        self.observations += 1
        self.stage = 'apple_fit_and_geometry'
        points = unpack_points(snapshot['target'])
        obstacles = unpack_points(snapshot['obstacles'])
        if len(points) < 8:
            self._invalidate_pick('新观测的苹果有效点不足')
        center, radius = sphere_from_cloud(points, True, snapshot.get('sensor_origin_base'))
        if self.window and np.linalg.norm(center - np.median(np.asarray(self.window)[:, :3], axis=0)) > CENTER_CHANGE_M:
            self.window.clear()
        self.window.append(np.r_[center, radius])
        robust = np.median(np.asarray(self.window), axis=0)
        # Dynamic obstacles always use the latest complete frame. Never union
        # old occupied cells with the new ones or combine target clouds.
        geometry = (occupied_digest(obstacles), occupied_digest(points), snapshot.get('ground_plane'))
        self._accept_pick_observation(snapshot, robust, observed_at)
        changed = (self.cache is None or geometry != self.geometry
                   or np.linalg.norm(robust[:3] - self.cache['apple']['center_m']) > CENTER_CHANGE_M
                   or abs(robust[3] - self.cache['apple']['radius_m']) > RADIUS_CHANGE_M)
        rerank = not changed and np.max(abs(q - self.cache['start_rad_m'][:6])) >= RANK_CHANGE_RAD
        if changed:
            self.stage = 'scene_preparation_and_candidate_evaluation'
            self.revision += 1
            tagged = dict(snapshot, target_id=self.target,
                          stabilized_apple=dict(center_m=robust[:3].tolist(), radius_m=float(robust[3])))
            self.cache = prepare(None, None, replay=self.replay, prepared_scene=self.scene,
                                 versioned_input=(tagged, joints, q), resident_motion_model=self.model,
                                 validate_previous=self._validate_unlocked_picks if self.pick_snapshots and not self.replay else None)
            self.cache.update(target_id=self.target, scene_version=f'{self.epoch}:{self.revision}')
            self.geometry = geometry
        elif rerank:
            self.stage = 'joint_reranking'
            self.rank(joints, q)
        candidate_ms = (time.perf_counter() - started) * 1000
        write_start = time.perf_counter()
        if changed or rerank:
            self.stage = 'cache_write'
            write_message(CACHE, self.cache)
        self._publish_pick_snapshot()
        self.stage = 'ready_status'
        self.publish('READY')
        self.record(observation=self.observations, target_id=self.target, source_stamp=stamp,
                    joint_stamp_ns=matched['stamp_ns'], scene_version=self.cache['scene_version'], window=len(self.window),
                    state='READY', recomputed=changed, input_ms=input_ms, candidate_ms=candidate_ms,
                    publish_ms=(time.perf_counter()-write_start)*1000, valid_candidates=len(self.cache['goals']))

    def poll(self, confirmed_after=None):
        seen = None
        while True:
            request = read_message(TARGET)
            confirmed = request.get('confirmed_monotonic', 0)
            if confirmed_after is not None and (not isinstance(confirmed, (int, float)) or confirmed < confirmed_after):
                request = {}
            target = request.get('target_id')
            request_id = request.get('request_id')
            if (target, request_id) != (self.target, self.request_id):
                self.reset(target, request_id)
                seen = None
            if type(target) is not int or target < 0:
                time.sleep(.10)
                continue
            try:
                self.stage = 'snapshot_read'
                identity = SCENE.stat().st_mtime_ns
                joints = read_message(ARM)
                if identity != seen:
                    read_start = time.perf_counter()
                    snapshot = read_message(SCENE)
                    seen = identity
                    if snapshot.get('received_monotonic', 0) < request.get('confirmed_monotonic', 0):
                        raise ValueError('等待确认目标后的点云')
                    if request.get('target_track') is not None and snapshot.get('target_track') != request['target_track']:
                        self._invalidate_pick('苹果编号已换绑或缺少同帧身份')
                        raise ValueError('等待当前苹果身份对应的点云')
                    self.update(snapshot, joints, (time.perf_counter()-read_start)*1000)
                elif self.cache is not None:
                    q = np.asarray(joints.get('positions_rad', []), dtype=float)
                    if (q.shape == (6,) and np.isfinite(q).all() and joints.get('joint_names') == list(ARM_JOINTS)
                            and 0 <= time.monotonic() - joints.get('received_monotonic', 0) <= 1.
                            and np.max(abs(q - self.cache['start_rad_m'][:6])) >= RANK_CHANGE_RAD):
                        self.publish('PROCESSING', '六轴起点变化，重新排序')
                        self.stage = 'joint_reranking'
                        self.rank(joints, q)
                        self.stage = 'cache_write'
                        write_message(CACHE, self.cache)
                        self._publish_pick_snapshot()
                        self.stage = 'ready_status'
                        self.publish('READY')
            except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
                LOGGER.warning('stage=%s target=%s request=%s source_stamp=%s',
                               self.stage, target, request_id, self.last_source, exc_info=True)
                self.cache = self.geometry = None
                if self.stage in ('apple_fit_and_geometry', 'scene_preparation_and_candidate_evaluation'):
                    self._invalidate_pick('最新观测的目标或碰撞场景未通过复核')
                self.publish('WAITING', str(exc))
                self.record(observation=self.observations, target_id=target, source_stamp=self.last_source,
                            state='WAITING', reason=str(exc))
            time.sleep(.05)


class ResidentSignalExit(SystemExit):
    def __init__(self, signum):
        super().__init__(0)
        self.signal_name = signal.Signals(signum).name


def stop_on_signal(signum, _frame):
    raise ResidentSignalExit(signum)


def configure_logging():
    # StreamHandler handles write/flush errors. Suppress its fallback attempt to
    # print a diagnostic to stderr when the diagnostic sink itself is broken.
    logging.raiseExceptions = False
    try:
        log_directory = RUNTIME / 'logs'
        log_directory.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_directory / 'resident_perception.log', encoding='utf-8')
    except OSError as exc:
        handler = logging.StreamHandler()
        logging.basicConfig(level=logging.INFO, handlers=[handler])
        LOGGER.warning('Unable to open perception diagnostic log: %s', exc)
        return
    logging.basicConfig(level=logging.INFO, handlers=[handler],
                        format='%(asctime)s %(process)d %(levelname)s %(name)s %(message)s')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stats', type=Path)
    parser.add_argument('--replay', nargs=2, metavar=('SCENE', 'JOINTS'), type=Path)
    parser.add_argument('--target-id', type=int)
    parser.add_argument('--confirmed-after', type=float, help='Ignore target requests predating the owning GUI')
    args = parser.parse_args()
    configure_logging()
    signal.signal(signal.SIGTERM, stop_on_signal)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / 'grasp_perception.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOGGER.exception('stage=lock_acquire Candidate producer already holds %s', lock.name)
            return 1
        parent_pid = os.getppid()
        LOGGER.info('Candidate producer started, parent_pid=%s runtime=%s replay=%s',
                    parent_pid, RUNTIME, bool(args.replay))
        stream = None
        worker = None
        exit_reason = 'completed'
        try:
            if args.stats:
                try:
                    stream = args.stats.open('w', newline='', buffering=1)
                except OSError:
                    LOGGER.warning('Unable to open optional stats sink %s', args.stats, exc_info=True)
            stats = csv.DictWriter(stream, CSV_COLUMNS) if stream else None
            if stats:
                try:
                    stats.writeheader()
                except OSError:
                    LOGGER.warning('Unable to write optional stats header', exc_info=True)
                    stats = None
            worker = Resident(replay=bool(args.replay), stats=stats)
            if args.replay:
                if args.target_id is None:
                    parser.error('归档回放需要指定 --target-id')
                worker.reset(args.target_id, 'replay')
                worker.update(*(json.loads(path.read_text()) for path in args.replay))
            else:
                worker.poll(args.confirmed_after)
        except ResidentSignalExit as exc:
            exit_reason = exc.signal_name
            raise
        except KeyboardInterrupt:
            exit_reason = 'KeyboardInterrupt'
            raise
        except Exception:
            exit_reason = 'unhandled_failure'
            LOGGER.exception('Candidate producer stopped after an unhandled failure')
            raise
        finally:
            if stream:
                try:
                    stream.close()
                except OSError:
                    LOGGER.warning('Unable to close optional stats sink', exc_info=True)
            if not args.replay:
                try:
                    if worker is not None:
                        worker._invalidate_pick('候选后台已退出')
                    write_message(STATUS, {'state': 'STOPPED', 'reason': '后台进程已退出',
                                           'producer_pid': os.getpid(), 'exit_reason': exit_reason})
                except OSError:
                    LOGGER.exception('stage=stop_status Unable to publish candidate producer shutdown')
            LOGGER.info('Candidate producer stopped, reason=%s parent_pid_at_start=%s parent_pid_at_exit=%s',
                        exit_reason, parent_pid, os.getppid())


if __name__ == '__main__':
    sys.exit(main())
