#!/usr/bin/env python3
"""Capacity adaptation must retain observations and conservatively cover points."""
import time
from types import SimpleNamespace
import numpy as np
import mujoco
from live_cloud_scene import load_model,LiveCloudScene,CAPACITY
from simulation_model import MODEL
from collision_checker import CollisionChecker

model=load_model(MODEL);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
scene=LiveCloudScene(model,data)
x,y=np.meshgrid(np.arange(100)*.01,np.arange(100)*.01)
points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.4)))
points=np.vstack([points,data.geom_xpos[model.geom('Link2_collision_3').id]])
target=[[.5+x,.3+y,.3+z] for x in [-.02,.02] for y in [-.02,.02] for z in [-.02,.02]]
snapshot=dict(frame='base_link',received_wall=time.time(),target=target,obstacles=points.tolist())
scene.apply(snapshot)
assert scene.valid() and len(scene.obstacles)==len(points)
assert scene.collision_leaf>.01
covered=np.zeros(len(points),bool)
for center,half in scene.completion_boxes:
    covered|=(np.abs(points-center)<=half+1e-12).all(1)
assert covered.all(), 'Completed boxes dropped retained observations'
assert any(c.category=='environment' and c.forbidden and ('scene_voxel' in c.geom1 or 'scene_voxel' in c.geom2)
           for c in CollisionChecker(model).read(data))
print('PASS adaptive native collision and full observation coverage; leaf',scene.collision_leaf)
# More than capacity even at the maximum supported 50 mm resolution.
a,b,c=np.meshgrid(np.arange(20)*.06,np.arange(20)*.06,np.arange(20)*.06)
large=np.column_stack((a.ravel(),b.ravel(),c.ravel()))
snapshot.update(obstacles=large.tolist(),received_wall=time.time())
try:scene.apply(snapshot)
except ValueError as exc:print('Expected collision-scene rejection:',exc)
else:raise AssertionError('Oversized collision scene accepted')
assert scene.display_valid() and not scene.valid()
viewer=SimpleNamespace(user_scn=mujoco.MjvScene(model,maxgeom=10000))
scene.draw(viewer)
assert viewer.user_scn.ngeom==1+len(scene.display_environment)
print('PASS collision-overflow frame remains visible; observed points',viewer.user_scn.ngeom)
