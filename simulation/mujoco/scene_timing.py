"""Opt-in same-host timing sidecars for the existing orchard pipeline."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


def enabled():
    return bool(os.environ.get('ORCHARD_TIMING_DIR'))


def new_plan():
    if enabled():
        os.environ['ORCHARD_PLANNING_ID'] = uuid.uuid4().hex
    return os.environ.get('ORCHARD_PLANNING_ID') if enabled() else None


def snapshot_tags(snapshot):
    stamps = snapshot.get('source_stamps', [])
    frames = snapshot.get('source_frames', [])
    stamp_ns = round(stamps[0]*1e9) if stamps else None
    frame_id = frames[0] if frames else snapshot.get('frame')
    return dict(scene_id=f'{frame_id}:{stamp_ns}' if stamp_ns else None,
                source_stamp_ns_approx=stamp_ns,source_stamps_ros_s=stamps,frame_id=frame_id,
                world_frame=snapshot.get('frame'),source_frames=frames)


def snapshot_hash(snapshot):
    return hashlib.sha256(json.dumps(snapshot,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def emit(stage, start_ns=None, **fields):
    directory = os.environ.get('ORCHARD_TIMING_DIR')
    if not directory:
        return
    end = fields.pop('end_ns', None)
    if end is None:
        end = time.perf_counter_ns()
    start = end if start_ns is None else start_ns
    event = dict(stage=stage,planning_id=os.environ.get('ORCHARD_PLANNING_ID'),pid=os.getpid(),
                 start_ns=start,end_ns=end,duration_ms=(end-start)/1e6,**fields)
    try:
        path = Path(directory)
        path.mkdir(parents=True,exist_ok=True)
        with (path/f'timing_{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    except (OSError,ValueError,TypeError):
        # Diagnostics must not block planning or perception.
        pass


@contextmanager
def span(stage, **fields):
    if not enabled():
        yield fields
        return
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    try:
        yield fields
    except BaseException as exc:
        fields.update(outcome='ERROR',error=str(exc))
        raise
    finally:
        emit(stage,start,cpu_ms=(time.process_time_ns()-cpu)/1e6,**fields)


def check_age(stage, age_s, ttl_s, **fields):
    emit('scene_age_check',check=stage,age_s=age_s,ttl_s=ttl_s,
         expired=not 0 <= age_s <= ttl_s,**fields)
