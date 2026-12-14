"""Versioned cache handoff shared by the GUI, perception and MoveIt clients."""
import math
from functools import lru_cache
import time

if __package__:
    from .grasp_playback_request import RUNTIME, read_message, write_message
else:
    from grasp_playback_request import RUNTIME, read_message, write_message


CACHE = RUNTIME / 'grasp_cache.json'
STATUS = RUNTIME / 'grasp_perception.json'
TARGET = RUNTIME / 'grasp_target.json'
APPLE_TRACKS = RUNTIME / 'apple_tracks.json'
ARM = RUNTIME / 'live_arm.json'
SCENE = RUNTIME / 'scene.json'
BRIDGE_STATUS = RUNTIME / 'scene_bridge_status.json'
MAX_START_CHANGE_RAD = math.radians(.5)


def apple_tracks(stamp_ns=None):
    frames = read_message(APPLE_TRACKS).get('frames', [])
    for frame in reversed(frames):
        if stamp_ns is None or frame['stamp_ns'] == stamp_ns:
            return frame['tracks']
    return {}


def pending_candidate_reason(target_id, request_id):
    status = read_message(STATUS)
    current = status.get('request_id') == request_id and status.get('target_id') == target_id
    if current and status.get('state') == 'PROCESSING' and status.get('reason'):
        return status['reason']
    bridge = read_message(BRIDGE_STATUS)
    updated = bridge.get('updated_monotonic')
    if isinstance(updated, (int, float)) and 0 <= time.monotonic() - updated <= 5.:
        if bridge.get('code') == 'TF_FAILURE':
            return '场景桥接缺少该帧的 camera_link → base_link 变换，等待新场景'
        if bridge.get('code') in ('CAMERA_CLOUD_MISSING', 'PAIR_WAIT'):
            return '场景桥接正在等待同帧苹果和环境点云'
    if current and status.get('state') == 'WAITING' and status.get('reason'):
        return status['reason']
    return '等待本次确认的已验证候选'


def get_status():
    status = read_message(STATUS)
    if status.get('state') in ('READY', 'PROCESSING') and not status.get('replay'):
        target = read_message(TARGET)
        if (target.get('request_id') != status.get('request_id')
                or target.get('target_id') != status.get('target_id')):
            return dict(status, state='WAITING', reason='等待已确认苹果的新场景')
    return status


@lru_cache(maxsize=1)
def _preview_cache(file_identity):
    cache = read_message(CACHE)
    best = (cache.get('goals') or [{}])[0]
    snapshot = cache['validation_input']['scene_snapshot']
    return cache.get('scene_version'), cache.get('target_id'), best, snapshot


def get_preview_status():
    """Check the small preview against the same committed cache as MoveIt."""
    status = get_status()
    if status.get('state') not in ('READY', 'PROCESSING') or not status.get('version'):
        return status, 'Candidate not ready'
    try:
        stat = CACHE.stat()
        version, target, best, snapshot = _preview_cache((stat.st_ino, stat.st_size, stat.st_mtime_ns))
    except (OSError, AttributeError, IndexError, KeyError, TypeError):
        return status, 'Preview version mismatch'
    if (not version or version != status.get('version') or target != status.get('target_id')
            or not isinstance(best, dict) or best.get('candidate_id') != status.get('best')
            or not isinstance(snapshot, dict) or snapshot.get('frame') != 'base_link'
            or snapshot.get('target_id') != target
            or not status.get('preview_pose') or best.get('preview_pose') != status['preview_pose']
            or not status.get('preview_verdict') or best.get('preview_verdict') != status['preview_verdict']):
        return status, 'Preview version mismatch'
    return dict(status, preview_scene=snapshot), 'READY'


def assert_current(plan, *, require_start=True):
    status = get_status()
    if (status.get('state') != 'READY' or status.get('version') != plan.get('scene_version')
            or status.get('target_id') != plan.get('target_id')
            or bool(status.get('replay')) != bool(plan.get('replay'))):
        raise ValueError('抓取场景已变化或失效，请等待最新候选')
    if require_start and not plan.get('replay'):
        feedback = read_message(ARM)
        actual = feedback.get('positions_rad', [])
        start = plan.get('start_rad_m', [])[:6]
        if (len(actual) != 6 or len(start) != 6
                or not 0 <= time.monotonic() - feedback.get('received_monotonic', 0) <= 1.
                or any(not math.isfinite(a) or abs(a-b) > MAX_START_CHANGE_RAD for a, b in zip(actual, start))):
            raise ValueError('实时关节反馈不匹配，请等待候选按当前起点重排')
    return status


def read_ready(target_id, *, allow_replay=False, require_current=True):
    states = ('READY',) if require_current else ('READY', 'PROCESSING')
    for _ in range(3):
        status = get_status()
        if status.get('state') not in states or status.get('target_id') != target_id or not status.get('version'):
            raise ValueError(status.get('reason') or '已确认苹果的后台候选尚未就绪')
        plan = read_message(CACHE)
        if plan.get('scene_version') == status['version'] and plan.get('target_id') == target_id:
            break
    else:
        raise ValueError('后台正在提交新场景，请重试')
    if plan.get('replay') and not allow_replay:
        raise ValueError('归档缓存仅用于离线验收')
    if require_current:
        assert_current(plan)
    if not plan.get('goals'):
        raise ValueError('当前场景无通过碰撞检查的候选')
    return plan
