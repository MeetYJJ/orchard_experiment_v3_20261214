#!/usr/bin/env python3
"""Synthetic observation tests; no surface completion in the production filter."""
import json
import time
from pathlib import Path
import numpy as np
from cloud_quality import filter_cloud

rng=np.random.default_rng(63)
normal=rng.normal(size=(20000,3));normal/=np.linalg.norm(normal,axis=1)[:,None]
normal=normal[normal[:,2]<0]
surface=np.array([.2,0,.5])+.03*normal
noise=np.array([[1.8,1.8,1.8],[1.2,1.2,1.2],[float('nan'),0,0]])
started=time.perf_counter();filtered=filter_cloud(np.concatenate([surface,noise]),.003,2)
assert np.isfinite(filtered).all()
assert len(filtered)>512
assert np.max(np.linalg.norm(filtered-[.2,0,.5],axis=1))<.031
source={tuple(x) for x in surface}
assert all(tuple(x) in source for x in filtered)
report=dict(fixture='synthetic visible hemisphere, not a camera capture',raw_points=len(surface),filtered_points=len(filtered),
            leaf_m=.003,processing_ms=(time.perf_counter()-started)*1000,isolated_noise_removed=True,observed_points_preserved=True)
print(json.dumps(report,indent=2));Path('simulation/mujoco/reports/cloud_quality_validation.json').write_text(json.dumps(report,indent=2))
