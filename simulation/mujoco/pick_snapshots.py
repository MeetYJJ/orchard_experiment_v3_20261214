"""Immutable candidate handoff for the real JSON execution route."""
from contextlib import contextmanager
import fcntl
import math
import re
from functools import lru_cache
from time import monotonic

if __package__:
    from .grasp_playback_request import RUNTIME, read_message, write_message
    from .scene_versions import apple_tracks, get_status, pending_candidate_reason
else:
    from grasp_playback_request import RUNTIME, read_message, write_message
    from scene_versions import apple_tracks, get_status, pending_candidate_reason


PICK_DIR = RUNTIME / 'validated_pick'
PICK_ACTIVE = PICK_DIR / 'active.json'
PICK_OBSERVATION = PICK_DIR / 'observation.json'
PICK_PINNED = PICK_DIR / 'pinned.json'
PICK_IN_FLIGHT = PICK_DIR / 'in_flight.json'
TARGET = RUNTIME / 'grasp_target.json'
SCENE = RUNTIME / 'scene.json'
SNAPSHOT_NAME = re.compile(r'[0-9a-f]{32}')


class PickSnapshotError(ValueError):
    def __init__(self, state, message):
        super().__init__(message)
        self.state = state


def snapshot_path(snapshot_id):
    if not isinstance(snapshot_id, str) or not SNAPSHOT_NAME.fullmatch(snapshot_id):
        raise PickSnapshotError('INVALID', '候选快照标识无效')
    return PICK_DIR / f'{snapshot_id}.json'


def publish_snapshot(snapshot):
    path = snapshot_path(snapshot['snapshot_id'])
    if path.exists():
        raise FileExistsError(f'Candidate snapshot already exists: {path.name}')
    write_message(path, snapshot)
    write_message(PICK_ACTIVE, _reference(snapshot))


def _reference(snapshot):
    return {key: snapshot[key] for key in
            ('snapshot_id', 'scene_version', 'target_id', 'request_id', 'candidate_id')}


@contextmanager
def pick_handoff():
    """Serialize clicks, publication and retention of immutable payloads."""
    PICK_DIR.mkdir(parents=True, exist_ok=True)
    with (PICK_DIR / 'handoff.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def retained_snapshot_ids():
    return {read_message(path).get('snapshot_id') for path in (PICK_ACTIVE, PICK_PINNED, PICK_IN_FLIGHT)}


def pin_pick_candidate(target_id, request_id, *, before=None):
    with pick_handoff():
        snapshot, best = _read_pick_candidate(target_id, request_id)
        if before is not None and monotonic() >= before:
            raise PickSnapshotError('WAITING', '自动抓取等待候选超时')
        write_message(PICK_PINNED, _reference(snapshot))
        return snapshot, best


def claim_pick_candidate(target_id, request_id, *, snapshot_id, scene_version, candidate_id):
    with pick_handoff():
        snapshot, best = _read_pick_candidate(target_id, request_id, snapshot_id=snapshot_id,
                                              scene_version=scene_version, candidate_id=candidate_id)
        write_message(PICK_IN_FLIGHT, _reference(snapshot))
        if read_message(PICK_PINNED).get('snapshot_id') == snapshot_id:
            PICK_PINNED.unlink(missing_ok=True)
        return snapshot, best


def release_pick_candidate(snapshot_id):
    with pick_handoff():
        if read_message(PICK_IN_FLIGHT).get('snapshot_id') == snapshot_id:
            PICK_IN_FLIGHT.unlink(missing_ok=True)


@lru_cache(maxsize=2)
def _raw_header(_identity):
    raw = read_message(SCENE)
    points = raw.get('target')
    return (raw.get('frame'), raw.get('target_id'), raw.get('source_stamps'),
            points.get('count') if isinstance(points, dict) else None)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def assert_snapshot_safe(snapshot):
    """Check vision and candidate validity before starting the JSON task."""
    watch = read_message(PICK_OBSERVATION)
    if (watch.get('producer') != snapshot.get('producer')
            or watch.get('request_id') != snapshot['request_id']
            or watch.get('target_id') != snapshot['target_id']):
        raise PickSnapshotError('INVALID', '候选与当前感知进程或确认目标不一致')
    if watch.get('invalid_reason'):
        raise PickSnapshotError('INVALID', watch['invalid_reason'])
    # Revocation is permanent for this ID even if a later frame recovers.
    revoked = watch.get('revoked')
    if not isinstance(revoked, dict):
        raise PickSnapshotError('INVALID', '观测流校验记录损坏')
    if snapshot['snapshot_id'] in revoked:
        raise PickSnapshotError('INVALID', revoked[snapshot['snapshot_id']])
    try:
        st = SCENE.stat()
        frame, latest_target, stamps, count = _raw_header((st.st_ino, st.st_size, st.st_mtime_ns))
    except OSError as exc:
        raise PickSnapshotError('INVALID', '缺少场景观测文件') from exc
    if (frame == 'base_link' and isinstance(stamps, list) and len(stamps) == 2
            and _number(stamps[0]) and stamps[0] == stamps[1] and stamps[0] >= snapshot['source_stamps'][0]
            and (type(latest_target) is int and latest_target != snapshot['target_id']
                 or type(count) is int and count < 8)):
        raise PickSnapshotError('INVALID', '新观测证实苹果已改变或丢失')
    target = read_message(TARGET)
    if target.get('request_id') != snapshot['request_id'] or target.get('target_id') != snapshot['target_id']:
        raise PickSnapshotError('INVALID', '候选与当前确认请求或苹果 ID 不匹配')
    track = target.get('target_track')
    if track is not None and (snapshot.get('target_track') != track
                              or apple_tracks().get(str(snapshot['target_id'])) != track):
        raise PickSnapshotError('INVALID', '苹果编号绑定已改变，等待新候选')


@lru_cache(maxsize=8)
def _read_snapshot(path, _identity):
    snapshot = read_message(path)
    goals = snapshot.get('goals')
    stamps = snapshot.get('source_stamps')
    if (snapshot.get('snapshot_id') != path.stem or snapshot.get('replay') is not False
            or snapshot.get('valid') is not True or snapshot.get('frame') != 'base_link'
            or snapshot.get('tcp_link') != 'gripper_fingertip_midpoint'
            or not isinstance(snapshot.get('scene_version'), str) or not snapshot['scene_version']
            or not isinstance(stamps, list) or len(stamps) != 2 or stamps[0] != stamps[1]
            or not _number(stamps[0]) or stamps[0] <= 0
            or snapshot.get('candidate_grid_size') != 136
            or not isinstance(goals, list) or not goals or len(goals) != snapshot.get('valid_candidates')):
        raise PickSnapshotError('INVALID', '已验证候选快照不完整或已损坏')
    start = snapshot.get('start_rad_m')
    if not isinstance(start, list) or len(start) < 6 or not all(map(_number, start)):
        raise PickSnapshotError('INVALID', '候选快照六轴起点无效')
    ids = set()
    for goal in goals:
        if not isinstance(goal, dict):
            raise PickSnapshotError('INVALID', '候选列表包含无效条目')
        candidate = goal.get('candidate_id')
        if type(candidate) is not int or not 0 <= candidate < snapshot['candidate_grid_size'] or candidate in ids:
            raise PickSnapshotError('INVALID', '候选列表的编号无效')
        ids.add(candidate)
        verdict = goal.get('preview_verdict')
        if (not isinstance(verdict, dict) or verdict.get('candidate_id') != candidate
                or verdict.get('status') != 'VALID'):
            raise PickSnapshotError('INVALID', '候选缺少有效的碰撞检查结果')
        for key, size in (('position_m', 3), ('pregrasp_position_m', 3), ('quaternion_wxyz', 4)):
            value = goal.get(key)
            if not isinstance(value, list) or len(value) != size or not all(map(_number, value)):
                raise PickSnapshotError('INVALID', '候选位姿不完整')
        if not math.isclose(sum(q*q for q in goal['quaternion_wxyz']), 1., abs_tol=1e-3):
            raise PickSnapshotError('INVALID', '候选四元数无效')
    if goals[0].get('candidate_id') != snapshot.get('candidate_id'):
        raise PickSnapshotError('INVALID', '快照最佳候选与候选列表不一致')
    return snapshot


def read_pick_candidate(target_id, request_id, *, snapshot_id=None, scene_version=None, candidate_id=None):
    """Resolve one manifest once, or open the exact immutable request reference."""
    with pick_handoff():
        return _read_pick_candidate(target_id, request_id, snapshot_id=snapshot_id,
                                    scene_version=scene_version, candidate_id=candidate_id)


def _read_pick_candidate(target_id, request_id, *, snapshot_id=None, scene_version=None, candidate_id=None):
    if not request_id:
        raise PickSnapshotError('INVALID', '请先确认苹果目标')
    active = None
    if snapshot_id is None:
        active = read_message(PICK_ACTIVE)
        if active.get('request_id') != request_id or active.get('target_id') != target_id:
            target = read_message(TARGET)
            if target.get('request_id') == request_id and target.get('target_id') == target_id:
                raise PickSnapshotError('WAITING', pending_candidate_reason(target_id, request_id))
            raise PickSnapshotError('INVALID', '候选与当前确认请求或苹果 ID 不匹配')
        snapshot_id = active.get('snapshot_id')
    path = snapshot_path(snapshot_id)
    try:
        st = path.stat()
        snapshot = _read_snapshot(path, (st.st_ino, st.st_size, st.st_mtime_ns))
    except FileNotFoundError as exc:
        # A missing legacy manifest payload is not a valid selection.
        if active is not None:
            target = read_message(TARGET)
            status = get_status()
            if (target.get('request_id') == request_id and target.get('target_id') == target_id
                    and status.get('request_id') == request_id and status.get('target_id') == target_id
                    and status.get('state') in ('WAITING', 'PROCESSING', 'READY')):
                raise PickSnapshotError('WAITING', pending_candidate_reason(target_id, request_id)) from exc
        raise PickSnapshotError('INVALID', '缺少所选候选快照') from exc
    if (snapshot.get('target_id') != target_id or snapshot.get('request_id') != request_id
            or scene_version is not None and snapshot.get('scene_version') != scene_version
            or candidate_id is not None and snapshot.get('candidate_id') != candidate_id):
        raise PickSnapshotError('INVALID', '目标、场景版本或最佳候选 ID 不匹配')
    if active and any(active.get(key) != snapshot.get(key) for key in ('scene_version', 'candidate_id')):
        raise PickSnapshotError('INVALID', '候选快照清单损坏')
    assert_snapshot_safe(snapshot)
    return snapshot, snapshot['goals'][0]

