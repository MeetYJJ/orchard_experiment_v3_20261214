"""Measure construction of the real MoveIt message without starting ROS or DDS."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'simulation/mujoco/moveit'))
from plan_grasp import scene_objects

for line in sys.stdin:
    payload=json.loads(line)
    began=perf_counter_ns()
    objects=scene_objects(payload)
    elapsed=perf_counter_ns()-began
    print(json.dumps(dict(moveit_objects_ns=elapsed,object_count=len(objects))),flush=True)
