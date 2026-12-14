"""Explicit inferred apple surface and conservative observed-point ownership."""
import numpy as np


def clear_apple_region(points,center,radius,clearance=.001):
    """Exclude the target sphere interior and its outer measurement shell.

    This explicit ownership policy changes only scene copies of observations.
    It is geometric exclusion, not a measured instance segmentation result.
    """
    values=np.asarray(points,float).reshape(-1,3)
    distance=np.linalg.norm(values-np.asarray(center,float),axis=1)
    keep=distance>float(radius)+float(clearance)+1e-12
    return values[keep],int((~keep).sum())


def sphere_points(center,radius,count=80):
    index=np.arange(count,dtype=float)
    z=1-2*(index+.5)/count
    angle=index*(np.pi*(3-np.sqrt(5)))
    radial=np.sqrt(np.maximum(0,1-z*z))
    return np.asarray(center)+float(radius)*np.column_stack((radial*np.cos(angle),radial*np.sin(angle),z))


def supported_raw_points(raw,filtered,leaf=.008):
    """Retain all measured samples in supported cells, not just their representative."""
    if not len(raw) or not len(filtered):return np.empty((0,3))
    keys=np.floor(raw/leaf).astype(np.int64);retained=np.floor(filtered/leaf).astype(np.int64)
    origin=np.minimum(keys.min(0),retained.min(0));extent=np.maximum(keys.max(0),retained.max(0))-origin+1
    weights=np.array([extent[1]*extent[2],extent[2],1],np.int64)
    codes=(keys-origin)@weights;good=np.unique((retained-origin)@weights)
    positions=np.searchsorted(good,codes)
    keep=(positions<len(good))&(good[np.minimum(positions,len(good)-1)]==codes)
    return raw[keep]


def support_plane(points,center,radius):
    """Protect an extended supporting surface from apple boundary reassignment."""
    delta=points-center
    values=points[(np.linalg.norm(delta[:,:2],axis=1)<max(.12,4*radius))&
                  (delta[:,2]<-radius*.25)&(delta[:,2]>-2*radius)]
    if len(values)<40:return None
    if len(values)>1500:values=values[np.linspace(0,len(values)-1,1500,dtype=int)]
    matrix=np.column_stack((values[:,:2],np.ones(len(values))))
    keep=np.ones(len(values),bool)
    for _ in range(4):
        fit,_,rank,_=np.linalg.lstsq(matrix[keep],values[keep,2],rcond=None)
        if rank<3:return None
        error=np.abs(values[:,2]-matrix@fit)
        tolerance=min(.004,max(.002,3*float(np.median(error[keep]))))
        keep=error<=tolerance
        if keep.sum()<40:return None
    if (np.min(np.ptp(values[keep,:2],axis=0))<max(.04,1.5*radius)
        or np.linalg.norm(fit[:2])>np.tan(np.radians(20))
        or center[:2]@fit[:2]+fit[2]>center[2]-.65*radius):return None
    return fit,tolerance


def reconcile_obstacles(target,environment,center,radius,origin=None):
    """Reassign only a witnessed, depth-consistent apple surface; keep uncertain points."""
    target=np.asarray(target,float).reshape(-1,3)
    environment=np.asarray(environment,float).reshape(-1,3)
    radial=np.linalg.norm(target-center,axis=1)
    residual=float(np.median(np.abs(radial-radius)))
    tolerance=max(.0015,min(.003,3*residual))
    anchors=target[np.abs(radial-radius)<=tolerance]
    distances=np.linalg.norm(environment-center,axis=1)
    candidates=np.flatnonzero(np.abs(distances-radius)<=tolerance)
    remove=np.zeros(len(environment),bool)
    protected=0
    origin_valid=origin is not None and np.asarray(origin).shape==(3,) and np.isfinite(np.asarray(origin,float)).all()
    if origin_valid and len(anchors)>=8 and len(candidates):
        origin=np.asarray(origin,float)
        surface=environment[candidates]
        ray=surface-origin;length=np.linalg.norm(ray,axis=1)
        direction=ray/np.maximum(length[:,None],1e-20)
        offset=origin-center;b=direction@offset
        discriminant=b*b-float(offset@offset)+radius*radius
        entry=-b-np.sqrt(np.maximum(discriminant,0))
        # A foreground sample even 0.75 mm before the predicted front surface
        # is not erased to make the apple spherical. Unknowns remain obstacles.
        depth_ok=(discriminant>=0)&(entry>0)&(length>=entry-.0005)&(length<=entry+.006)
        plane=support_plane(environment,center,radius)
        plane_protected=np.zeros(len(surface),bool)
        if plane is not None:
            fit,plane_tolerance=plane
            plane_protected=np.abs(surface[:,2]-(surface[:,:2]@fit[:2]+fit[2]))<=plane_tolerance
            protected=int(plane_protected.sum())
        for start in range(0,len(candidates),128):
            end=min(start+128,len(candidates))
            delta=surface[start:end,None,:]-anchors[None,:,:]
            squared=np.einsum('ijk,ijk->ij',delta,delta)
            witnessed=(squared.min(1)<=.0025**2)&((squared<=.004**2).sum(1)>=2)
            accepted=witnessed&depth_ok[start:end]&~plane_protected[start:end]
            remove[candidates[start:end]]=accepted
    statistics=dict(raw_environment_points=len(environment),sphere_shell_candidates=len(candidates),
                    reassigned_apple_points=int(remove.sum()),corrected_environment_points=int((~remove).sum()),
                    protected_support_points=protected,surface_tolerance_m=tolerance,
                    sensor_origin_known=bool(origin_valid),
                    conservative_unknown_points=int(len(candidates)-remove.sum()))
    return environment[~remove],environment[remove],statistics
