"""Observation-only spatial sampling and local support filtering."""
from functools import lru_cache
import itertools
import logging
import os
import time
import numpy as np
from pcl_obstacle_filter import load_kernel, local_obstacles


@lru_cache(maxsize=1)
def _warn_pcl_unavailable(error):
    logging.getLogger(__name__).warning('PCL obstacle kernel unavailable, using Python: %s', error)


def obstacle_filter_backend():
    mode = os.environ.get('ORCHARD_OBSTACLE_FILTER', 'auto')
    if mode == 'python':
        return 'python'
    if mode not in ('auto', 'pcl'):
        raise ValueError('ORCHARD_OBSTACLE_FILTER must be auto, pcl or python')
    kernel, error = load_kernel()
    if kernel is not None:
        return 'pcl'
    if mode == 'pcl':
        raise ValueError(f'PCL obstacle kernel unavailable: {error}')
    _warn_pcl_unavailable(error)
    return 'python'


def local_obstacle_cloud(points,center,radius,range_m=.10,leaf=.008,*,timing=None,diagnostics=None):
    """Select the backend once for this frame and preserve the existing outputs."""
    backend = obstacle_filter_backend()
    if diagnostics is not None:
        diagnostics['spatial_filter_backend'] = backend
    if backend == 'pcl':
        return local_obstacles(load_kernel()[0],points,center,radius,range_m,leaf,timing,diagnostics)
    return _local_obstacle_cloud_python(points,center,radius,range_m,leaf,timing=timing)


def _local_obstacle_cloud_python(points,center,radius,range_m=.10,leaf=.008,*,timing=None):
    """Local observations, radius outlier removal and small-component removal.

    Range is measured from the apple surface, in metres. No synthetic points
    or new dependencies; radius neighbours use a spatial hash, not dense NxN.
    """
    values=np.asarray(points,float).reshape(-1,3)
    if timing is not None: timing['crop_start_ns']=time.perf_counter_ns()
    values=values[np.isfinite(values).all(1)]
    local=values[np.linalg.norm(values-np.asarray(center),axis=1)<=radius+range_m]
    if timing is not None: timing['voxel_start_ns']=time.perf_counter_ns()
    sampled=filter_cloud(local,leaf,3,min_z=-2)
    if timing is not None: timing['radius_start_ns']=time.perf_counter_ns()
    search_radius=.015
    keys=np.floor(sampled/search_radius).astype(np.int64)
    bins={}
    for index,key in enumerate(keys):bins.setdefault(tuple(key),[]).append(index)
    neighbours=[]
    for index,key in enumerate(keys):
        candidates=[j for offset in itertools.product((-1,0,1),repeat=3)
                    for j in bins.get(tuple(key+offset),()) if j!=index]
        indices=np.asarray(candidates,dtype=int)
        adjacent=indices[np.sum((sampled[indices]-sampled[index])**2,axis=1)<=search_radius**2]
        neighbours.append(adjacent)
    supported=np.asarray([len(row)>=3 for row in neighbours],dtype=bool)
    if timing is not None: timing['components_start_ns']=time.perf_counter_ns()
    visited=np.zeros(len(sampled),bool);keep=np.zeros(len(sampled),bool)
    for seed in np.flatnonzero(supported):
        if visited[seed]:continue
        visited[seed]=True;stack=[int(seed)];component=[]
        while stack:
            index=stack.pop();component.append(index)
            for adjacent in neighbours[index]:
                if supported[adjacent] and not visited[adjacent]:
                    visited[adjacent]=True;stack.append(int(adjacent))
        if len(component)>=8:keep[component]=True
    statistics=dict(obstacle_range_from_surface_m=range_m,roi_points=len(local),
                    voxel_points=len(sampled),radius_supported_points=int(supported.sum()),
                    filtered_obstacle_points=int(keep.sum()),radius_m=search_radius,
                    minimum_radius_neighbours=3,minimum_component_points=8)
    if timing is not None:
        timing.update(end_ns=time.perf_counter_ns(),input_points=len(values),**statistics)
    return local,sampled[keep],statistics


def filter_cloud(points, leaf, support=2, min_z=-.5):
    values=np.asarray(points,dtype=float).reshape(-1,3)
    values=values[np.isfinite(values).all(1)]
    values=values[(np.abs(values[:,:2])<2).all(1)&(values[:,2]>min_z)&(values[:,2]<2)]
    if not len(values):return values
    # Keep actual observations closest to the cell centroid, not synthetic points.
    keys=np.floor(values/leaf).astype(np.int64)
    minimum=keys.min(0);span=keys.max(0)-minimum+1
    shifted=keys-minimum
    # Lexicographic integer codes preserve the former np.unique(axis=0)
    # ordering without sorting 65k structured XYZ records in Python NumPy.
    packed=(shifted[:,0]*span[1]+shifted[:,1])*span[2]+shifted[:,2]
    distinct,inverse=np.unique(packed,return_inverse=True)
    unique=np.column_stack((distinct//(span[1]*span[2]),(distinct//span[2])%span[1],distinct%span[2]))+minimum
    counts=np.bincount(inverse)
    sums=np.column_stack([np.bincount(inverse,weights=values[:,i]) for i in range(3)])
    centers=sums/counts[:,None]
    distance=np.sum((values-centers[inverse])**2,axis=1)
    order=np.lexsort((distance,inverse))
    first=np.r_[True,np.diff(inverse[order])!=0]
    chosen=order[first]
    # Exact same 27-cell support rule, evaluated in NumPy rather than a Python
    # set lookup loop for every occupied cell. Bounds prevent index wraparound.
    origin=unique.min(0);local=unique-origin;extent=local.max(0)+1
    weights=np.array([1,extent[0],extent[0]*extent[1]],np.int64)
    codes=np.sort(local@weights)
    neighbours=np.zeros(len(unique),np.int32)
    for offset in itertools.product((-1,0,1),repeat=3):
        active=np.flatnonzero(neighbours<support)
        if not len(active):break
        query=local[active]+offset
        inside=((query>=0)&(query<extent)).all(1)
        active=active[inside];query_codes=query[inside]@weights
        positions=np.searchsorted(codes,query_codes)
        hits=(positions<len(codes))&(codes[np.minimum(positions,len(codes)-1)]==query_codes)
        neighbours[active]+=hits
    return values[chosen[neighbours>=support]]
