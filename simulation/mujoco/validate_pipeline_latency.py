#!/usr/bin/env python3
"""Recorded-frame latency/equivalence tests; no production snapshot is modified."""
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import mujoco
from cloud_transport import pack_points,unpack_points
from cloud_quality import filter_cloud
from live_cloud_scene import LiveCloudScene,load_model
from simulation_model import MODEL

root=Path(__file__).resolve().parents[2]
backup=sorted((root/'backups').glob('scene_latency_*'))[-1]
spec=importlib.util.spec_from_file_location('previous_filter',backup/'cloud_quality.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
snapshot=json.loads((root/'simulation/mujoco/runtime/scene.json').read_text())
target=unpack_points(snapshot['target']);obstacles=unpack_points(snapshot['obstacles'])
report={'fixture':'Historical camera frame replay; not a live ROS/camera test'}
outputs=[]
for label,function in [('before',old.filter_cloud),('after',filter_cloud)]:
    start=time.perf_counter();outputs.append(function(obstacles,.008,3))
    report[label+'_filter_ms']=(time.perf_counter()-start)*1000
assert np.array_equal(*outputs)
rng=np.random.default_rng(1)
for count in [1,10,100,2000]:
    for support in [1,2,3,27]:
        points=rng.uniform(-.04,.04,(count,3))
        assert np.array_equal(old.filter_cloud(points,.003,support),filter_cloud(points,.003,support))
report['ordered_filter_equivalence']=True
for mode in ('lists','binary'):
    start=time.perf_counter()
    points=dict(snapshot,target=target.tolist(),obstacles=obstacles.tolist()) if mode=='lists' else dict(
        snapshot,target=pack_points(target),obstacles=pack_points(obstacles))
    encoded=json.dumps(points,separators=(',',':'));decoded=json.loads(encoded)
    assert np.array_equal(target,unpack_points(decoded['target']))
    assert np.array_equal(obstacles,unpack_points(decoded['obstacles']))
    report[mode]=dict(encode_decode_ms=(time.perf_counter()-start)*1000,bytes=len(encoded))
    if mode=='binary':packed=decoded
model=load_model(MODEL);data=mujoco.MjData(model);scene=LiveCloudScene(model,data)
# In-memory receipt time is a test fixture; disk timestamps remain historical.
packed['received_monotonic']=time.monotonic()-1.3;packed['received_wall']=time.time()-1.3
scene.apply(packed);assert scene.valid()
report['stages_ms']=scene.last_timings
report['fresh_after_build_age_s']=time.monotonic()-packed['received_monotonic']
path=root/'simulation/mujoco/reports/scene_latency_validation.json'
path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
