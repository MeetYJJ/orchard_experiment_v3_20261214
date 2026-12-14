#!/usr/bin/env python3
"""Inferred sphere, conservative ownership and local collision fidelity tests."""
import json
from pathlib import Path
import numpy as np
from apple_reconstruction import sphere_points,reconcile_obstacles,supported_raw_points
from cloud_quality import filter_cloud
from geometry_completion import complete_boxes


def contained(points,boxes):
    covered=np.zeros(len(points),bool)
    for center,half in boxes:covered|=(np.abs(points-center)<=half+1e-12).all(1)
    return covered


def main():
    center=np.array([0.,0,.5]);radius=.03
    completed=sphere_points(center,radius,80)
    assert len(np.unique(completed,axis=0))==80
    assert np.allclose(np.linalg.norm(completed-center,axis=1),radius,atol=1e-12)
    assert np.all(completed.max(0)-center>.028) and np.all(center-completed.min(0)>.028)
    rng=np.random.default_rng(63);normal=rng.normal(size=(30000,3));normal/=np.linalg.norm(normal,axis=1)[:,None]
    target=center+radius*normal[normal[:,2]>.5]
    # Ring just outside the measured core, rather than repeated center points.
    edge=center+radius*normal[(normal[:,2]>.46)&(normal[:,2]<=.5)]
    foreground=np.array([[0.,0,.531]])
    hidden=center+np.array([[0,0,-radius]])
    x,y=np.meshgrid(np.linspace(-.08,.08,21),np.linspace(-.08,.08,21))
    table=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.47)))
    environment=np.vstack((edge,foreground,hidden,table));original=environment.copy()
    observed=filter_cloud(target,.003,2)
    corrected,reassigned,stats=reconcile_obstacles(observed,environment,center,radius,[0,0,1])
    assert len(reassigned)>0,'Witnessed apple edge was never reassigned'
    assert np.array_equal(environment,original),'Input observations were moved'
    assert any(np.allclose(p,foreground[0],atol=1e-12) for p in corrected),'Foreground was erased'
    assert any(np.allclose(p,hidden[0],atol=1e-12) for p in corrected),'Unobserved back hemisphere was cleared'
    assert np.array_equal(corrected[-len(table):],table),'Supporting table was erased'
    unchanged,removed,unknown=reconcile_obstacles(observed,environment,center,radius,None)
    assert not len(removed) and np.array_equal(unchanged,environment),'Missing ray geometry was guessed'
    # Two measured patches in the same old 4 cm bin do not imply that the
    # entire space connecting them is a solid obstacle.
    patch_a=np.array([[.081+i*.001,.001+j*.001,.501] for i in range(5) for j in range(4)])
    patch_b=patch_a+np.array([0,.030,0]);points=np.vstack((patch_a,patch_b))
    coarse,_,_=complete_boxes(points,center,radius,.01,6000)
    refined,_,_=complete_boxes(points,center,radius,.01,6000,refine_local=True,local_padding=.002)
    gap=np.array([[.083,.018,.501]])
    assert contained(points,refined).all()
    assert contained(gap,coarse)[0] and not contained(gap,refined)[0]
    dense=np.vstack((points,points+[0,0,.0005]))
    filtered=filter_cloud(dense,.008,1)
    retained=supported_raw_points(dense,filtered)
    assert np.array_equal(retained,dense)
    report=dict(completed_points=80,full_sphere_coverage=True,all_points_on_sphere=True,
                explicit_inference_not_sensor_data=True,edge_reassigned=len(reassigned),
                foreground_preserved=True,support_table_preserved=True,hidden_unknown_preserved=True,
                unknown_sensor_origin_keeps_obstacles=True,observations_not_moved=True,
                local_measured_points_coverage=1.0,old_false_solid_gap_removed=True,
                coarse_boxes=len(coarse),local_boxes=len(refined),correction=stats,
                note='Synthetic calibrated RGB-D geometry; no live camera or real arm used')
    Path(__file__).with_name('reports').joinpath('apple_reconstruction_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
