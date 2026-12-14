#!/usr/bin/env python3
"""Target-sphere exclusion boundaries and completed-box gap, offline only."""
import json
from pathlib import Path
import numpy as np
from apple_reconstruction import clear_apple_region
from geometry_completion import complete_boxes,distance_to_box


def main():
    center=np.array([.1,-.4,.2]);radius=.03;clearance=.001
    offsets=np.array([-.001,0,.0005,.001,.001001,.005])
    points=center+np.column_stack((radius+offsets,np.zeros(6),np.zeros(6)))
    original=points.copy()
    kept,count=clear_apple_region(points,center,radius,clearance)
    assert count==4 and np.array_equal(kept,points[-2:])
    assert np.array_equal(points,original)
    empty,count=clear_apple_region([],center,radius,clearance)
    assert empty.shape==(0,3) and count==0
    # Box padding would enter the shell unless the proxy builder clips it.
    boxes,effective,_=complete_boxes(kept,center,radius+clearance,.01,6000,
                                    max_adjustment=0,refine_local=True)
    assert abs(effective-(radius+clearance))<1e-12
    covered=np.zeros(len(kept),bool)
    for pos,half in boxes:
        assert distance_to_box(center,pos-half,pos+half)>=radius+clearance-1e-10
        covered|=(np.abs(kept-pos)<=half+1e-10).all(1)
    assert covered.all()
    report=dict(clearance_m=clearance,removed_interior_and_shell=4,retained_outside=2,
                exact_1mm_boundary_removed=True,raw_input_unchanged=True,
                proxy_padding_cannot_reenter_shell=True,remaining_observations_covered=True,
                apple_radius_unchanged=True)
    Path(__file__).with_name('reports').joinpath('apple_clearance_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
