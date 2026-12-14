#!/usr/bin/env python3
"""Real SDK deprojection comparison with synthetic intrinsics; opens no camera."""
import json
import time
from pathlib import Path
from types import SimpleNamespace as Obj
import numpy as np
import pyrealsense2 as rs
from rgbd_projection import AlignedDepthProjector


intr=rs.intrinsics();intr.width=640;intr.height=480;intr.fx=615;intr.fy=615
intr.ppx=320;intr.ppy=240;intr.model=rs.distortion.inverse_brown_conrady
intr.coeffs=[.01,-.005,.0001,-.0001,.001]
v,u=np.mgrid[0:480:2,0:640:2];rows=v.ravel()[:65000];columns=u.ravel()[:65000]
depth=(.4+columns*.0001).astype(np.float32)
start=time.perf_counter()
reference=np.asarray([rs.rs2_deproject_pixel_to_point(intr,[int(x),int(y)],float(z))
                      for x,y,z in zip(columns,rows,depth)],np.float32)
old_ms=(time.perf_counter()-start)*1000
projector=AlignedDepthProjector(rs)
# Deliberately different native frame intrinsics exercise the safe cached-ray fallback.
actual=rs.intrinsics();actual.width=640;actual.height=480;actual.fx=600
frame=Obj(profile=Obj(as_video_stream_profile=lambda:Obj(intrinsics=actual)))
timings=[]
for _ in range(2):
    start=time.perf_counter();projector.begin(frame,intr,(480,640))
    result=projector.selected(rows,columns,depth,intr);timings.append((time.perf_counter()-start)*1000)
    assert np.allclose(result,reference,atol=1e-7)
# Test structured vertex layout and selection with a stub native frame only.
grid=np.zeros((480,640,3),np.float32);grid[rows,columns]=reference
projector.pointcloud=Obj(calculate=lambda f:Obj(get_vertices=lambda:grid.reshape(-1,3)))
frame.profile.as_video_stream_profile=lambda:Obj(intrinsics=intr)
projector.begin(frame,intr,(480,640));assert projector.mode=='sdk_batch'
assert np.array_equal(projector.selected(rows,columns,depth,intr),reference)
report=dict(points=len(rows),original_per_frame_ms=old_ms,cache_first_frame_ms=timings[0],
            cache_repeated_frame_ms=timings[1],maximum_sdk_difference_m=float(np.max(np.abs(result-reference))),
            sdk_cached_rays_passed=True,native_batch_vertex_layout_passed=True,
            native_batch_real_frame='UNVERIFIED: software device cannot initialize udev in this environment; no hardware opened')
path=Path(__file__).with_name('reports')/'projection_latency_validation.json'
path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
