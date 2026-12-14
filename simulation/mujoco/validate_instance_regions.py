#!/usr/bin/env python3
"""Synthetic instance-boundary tests; no detector/camera is started."""
import json
from pathlib import Path
import numpy as np
import cv2
from instance_regions import InstanceRegions

mask=np.zeros((64,64),np.uint8);cv2.circle(mask,(24,30),10,1,-1)
depth=np.ones((64,64),np.float32);depth[mask>0]=.4
valid=np.ones_like(mask,bool);regions=InstanceRegions()
target,environment,diagnostics=regions.masks(mask,[14,20,34,40],7,depth,valid)
assert not (target&environment).any()
assert not environment[mask>0].any(),'Apple erosion ring became an environment object'
assert environment[10,10]
foreground=depth.copy();foreground[29:32,23:26]=.2
_,obstacles,_=InstanceRegions().masks(mask,[14,20,34,40],7,foreground,valid)
assert obstacles[29:32,23:26].all(),'Foreground obstacle inside mask was discarded'
shifted=np.roll(mask,5,axis=1);moving=np.ones_like(depth);moving[shifted>0]=.4
tracked,env,motion=regions.masks(mask,[19,20,39,40],7,moving,valid)
assert tracked.sum()>200 and not env[shifted>0].any()
assert motion['mode']=='tracked_instance_mask'
# A same-depth object immediately outside the instance must remain environment.
moving[30,40]=.4
_,env,_=regions.masks(mask,[19,20,39,40],7,moving,valid)
assert env[30,40]
fallback,env,_=InstanceRegions().masks(None,[14,20,34,40],7,depth,valid)
assert env[20,14] and fallback[30,24],'Box fallback deleted background corner depth'
report=dict(apple_boundary_not_environment=True,depth_foreground_obstacle_retained=True,
            adjacent_same_depth_obstacle_retained=True,tracked_mask_aligned=True,
            source_observations_overlap=False,boundary_pixels=diagnostics['protected_boundary_pixels'],
            note='Synthetic mask/depth test; real SAM inference and camera remain unverified')
Path(__file__).with_name('reports').joinpath('instance_separation_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
