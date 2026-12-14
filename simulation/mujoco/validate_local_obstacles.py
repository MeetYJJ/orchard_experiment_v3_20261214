#!/usr/bin/env python3
"""Synthetic local environment range, isolated noise and supported patch tests."""
import json,time
from pathlib import Path
import numpy as np
from cloud_quality import local_obstacle_cloud


def main():
    center=np.array([0.,0.,.4]);radius=.03
    patch=center+np.array([[.06,i*.008,j*.008] for i in range(6) for j in range(6)])
    small=center+np.array([[-.06,-.05+i*.008,.03+j*.008] for i in range(2) for j in range(2)])
    isolated=center+np.array([[0,-.08,.02],[0,.09,-.04]])
    far=patch+[.20,0,0]
    values=np.vstack((patch,small,isolated,far,[[np.nan,0,0],[0,np.inf,0]]))
    original=values.copy();began=time.perf_counter()
    roi,filtered,stats=local_obstacle_cloud(values,center,radius)
    assert len(filtered)==len(patch),(len(filtered),stats)
    assert all(any(np.allclose(p,q,atol=1e-12) for q in patch) for p in filtered)
    assert np.all(np.linalg.norm(roi-center,axis=1)<=radius+.10+1e-12)
    assert np.array_equal(values,original,equal_nan=True)
    _,empty,_=local_obstacle_cloud([],center,radius)
    assert empty.shape==(0,3)
    report=dict(statistics=stats,dense_patch_preserved=True,isolated_noise_removed=True,
                four_point_component_removed=True,far_observations_cropped=True,invalid_values_removed=True,
                raw_input_unchanged=True,elapsed_ms=(time.perf_counter()-began)*1000)
    Path(__file__).with_name('reports').joinpath('local_obstacles_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
