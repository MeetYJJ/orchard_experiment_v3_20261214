"""Measure unchanged plan preparation without opening a ROS context or moving hardware."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

from plan_grasp import plan, scene_timing, SIMULATION


class BoundaryReached(Exception):
    pass


class BoundaryNode:
    def create_publisher(self, *_args):
        return None

    def create_timer(self, *_args):
        return None

    def destroy_timer(self, *_args):
        return None


class BoundaryClient:
    def send_goal_async(self, goal):
        if not goal.planning_options.plan_only:
            raise AssertionError('Diagnostic unexpectedly attempted motion')
        scene_timing.emit('boundary_reached_without_transport',
                          collision_objects=len(goal.planning_options.planning_scene_diff.world.collision_objects))
        raise BoundaryReached


def regressions(scene_path, mujoco_python, experiment, n, replay):
    for i in range(n):
        scene_timing.new_plan()
        args=SimpleNamespace(mujoco_python=mujoco_python,replay=replay,
                             captured_after=None if replay else time.monotonic()-10.,candidates=3,seconds=4.)
        report={'attempts':[]}
        before=scene_path.stat().st_mtime_ns
        start=time.monotonic_ns()
        scene_timing.emit('planning_started',experiment=experiment,iteration=i,replay=bool(replay),
                          target_id=None,requested_live_file_mtime_ns=before,
                          live_threshold_disabled_for_frozen_replay=bool(replay))
        try:
            plan(BoundaryNode(),None,BoundaryClient(),args,report)
        except BoundaryReached:
            status='BOUNDARY_READY_NO_ROS_TRANSPORT'
            reason=None
        except (OSError,ValueError,RuntimeError) as exc:
            status='FAILED'
            reason=str(exc)
        end=time.monotonic_ns()
        scene_timing.emit('planning_finished',start,end_ns=end,experiment=experiment,outcome=status,
                          reason=reason,attempts=len(report['attempts']),candidate_count=report.get('candidate_count'),
                          live_file_changed=scene_path.stat().st_mtime_ns!=before)
        print(experiment,i,status,reason or '',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--frozen',type=Path,default=SIMULATION/'reports/collision_provenance/frozen_capture.json')
    parser.add_argument('--repeats',type=int,nargs=2,default=(6,16),metavar=('FROZEN','LIVE'))
    parser.add_argument('--mujoco-python',default=str(Path.home()/'miniconda3/bin/python'))
    args=parser.parse_args()
    if min(args.repeats)<0 or sum(args.repeats)==0:
        parser.error('Provide a nonnegative repeat count and at least one run')
    args.output.mkdir(parents=True,exist_ok=False)
    os.environ['ORCHARD_TIMING_DIR']=str(args.output.resolve())
    data=json.loads(args.frozen.read_text())
    scene=args.output/'experiment_A_frozen_scene.json'
    joints=args.output/'experiment_A_frozen_joints.json'
    scene.write_text(json.dumps(data['scene'],separators=(',',':')))
    joints.write_text(json.dumps(data['joints'],separators=(',',':')))
    original=hashlib.sha256(scene.read_bytes()).hexdigest()
    source=SIMULATION/'runtime/scene.json'
    regressions(source,args.mujoco_python,'A_frozen',args.repeats[0],(scene,joints))
    regressions(source,args.mujoco_python,'B_live',args.repeats[1],None)
    assert hashlib.sha256(scene.read_bytes()).hexdigest()==original
    print('PASS frozen input file unchanged',flush=True)


if __name__=='__main__':
    main()
