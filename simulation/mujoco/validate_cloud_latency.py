#!/usr/bin/env python3
"""Regression for point transport and stale obstacle display."""
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace as Obj
import numpy as np
import mujoco
from cloud_transport import xyz_points,transform_points
from live_cloud_scene import load_model,LiveCloudScene
from simulation_model import MODEL

backup=sorted((MODEL.parents[1]/'backups').glob('cloud_latency_*'))[-1]
spec=importlib.util.spec_from_file_location('old_transport',backup/'cloud_transport.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
rng=np.random.default_rng(63);points=rng.normal(size=(66000,3)).astype('<f4')
fields=[Obj(name=name,offset=i*4,datatype=7,count=1) for i,name in enumerate(('x','y','z'))]
message=Obj(fields=fields,point_step=12,row_step=12*len(points),height=1,width=len(points),is_bigendian=False,data=points.tobytes())
transform=Obj(rotation=Obj(x=0,y=0,z=0,w=1),translation=Obj(x=.1,y=.2,z=.3))
measured={};outputs=[]
for name,decode,convert in [('before',old.xyz_points,old.transform_points),('after',xyz_points,transform_points)]:
    start=time.perf_counter();outputs.append(convert(decode(message),transform));measured[name]=(time.perf_counter()-start)*1000
assert np.allclose(outputs[0],outputs[1]);print('66000-point decode + TF milliseconds',measured)
center=np.asarray([.5,.2,.5])
cloud=[(center+np.array([x,y,z])).tolist() for x in [-.015,.015] for y in [-.015,.015] for z in [-.015,.015]]
obstacles=[(center+np.array([.08,y,z])).tolist() for y in (-.008,0.,.008) for z in (-.008,0.,.008)]
snapshot=dict(frame='base_link',received_wall=time.time(),target=cloud,obstacles=obstacles)
model=load_model(MODEL);data=mujoco.MjData(model);scene=LiveCloudScene(model,data)
snapshot['received_wall']=time.time();scene.apply(snapshot)
scene.snapshot['received_wall']=time.time()-3
assert scene.display_valid() and not scene.valid()
viewer=Obj(user_scn=mujoco.MjvScene(model,maxgeom=100))
scene.show_apple_fit=True
scene.draw(viewer)
assert scene.apple_display_status()=='held'
assert viewer.user_scn.ngeom==len(scene.display_environment)+len(cloud)+2
previous_points=scene.display_target.copy()
previous_center=scene.display_center.copy()
missing=dict(snapshot,received_wall=time.time(),target=[])
try:scene.apply(missing)
except ValueError:pass
else:raise AssertionError('Missing apple accepted for live collision')
scene.draw(viewer)
assert scene.apple_display_status()=='held' and not scene.valid()
assert np.array_equal(scene.display_target,previous_points)
assert np.array_equal(scene.display_center,previous_center)
still=dict(snapshot,received_wall=time.time(),target=(np.asarray(cloud)+.0005).tolist())
scene.apply(still)
assert scene.valid() and scene.apple_display_status()=='current'
assert np.array_equal(scene.display_target,previous_points)
assert not np.array_equal(scene.sphere_center,previous_center)
still['received_wall']=time.time()-6
scene.draw(viewer)
assert scene.apple_display_status()=='missing' and viewer.user_scn.ngeom==0
expired=dict(snapshot,received_wall=time.time()-15)
try:scene.apply(expired)
except ValueError:pass
else:raise AssertionError('Stale acquisition accepted for live collision')
print('PASS visible apple held across missing frames, sub-mm still-scene jitter and collision TTL')
Path(__file__).with_name('reports').joinpath('cloud_latency_validation.json').write_text(
    json.dumps(dict(transport_ms=measured, stale_display_without_valid_scene=True,
                    apple_display_held_across_missing_frame=True, still_scene_points_stable=True), indent=2))
