"""Estimate a low, nearly horizontal plane; never translate observed clouds."""
import numpy as np


def estimate_ground(points,target_z):
    points=np.asarray(points,float).reshape(-1,3)
    points=points[np.isfinite(points).all(1)]
    # A support tabletop close to the apple must not be extrapolated as an
    # infinite floor underneath the robot. Look for a separate lower surface.
    points=points[(points[:,2]>-2)&(points[:,2]<target_z-.08)&(np.abs(points[:,:2])<2).all(1)]
    if len(points)<300:return None
    bins=np.floor(points[:,2]/.025).astype(int)
    unique,counts=np.unique(bins,return_counts=True)
    occupied=unique[counts>=80]
    if not len(occupied):return None
    splits=np.r_[0,np.flatnonzero(np.diff(occupied)>1)+1,len(occupied)]
    for lo,hi in zip(splits[:-1],splits[1:]):
        selected=points[(points[:,2]>=occupied[lo]*.025-.01)&(points[:,2]<(occupied[hi-1]+1)*.025+.01)]
        if len(selected)<300:continue
        # Bound work at a deterministic sample size without changing cloud data.
        if len(selected)>4000:selected=selected[np.linspace(0,len(selected)-1,4000,dtype=int)]
        matrix=np.column_stack((selected[:,:2],np.ones(len(selected))))
        keep=np.ones(len(selected),bool)
        for _ in range(4):
            coefficients,_,rank,_=np.linalg.lstsq(matrix[keep],selected[keep,2],rcond=None)
            if rank<3:break
            residual=np.abs(selected[:,2]-matrix@coefficients)
            threshold=min(.008,max(.004,2.5*1.4826*float(np.median(residual[keep]))))
            keep=residual<=threshold
            if keep.sum()<300:break
        if rank<3 or keep.sum()<300:continue
        span=np.ptp(selected[keep,:2],axis=0)
        normal=np.r_[-coefficients[:2],1.];normal/=np.linalg.norm(normal)
        rms=float(np.sqrt(np.mean(residual[keep]**2)))
        if np.min(span)<.08 or normal[2]<np.cos(np.radians(10)) or rms>.006:continue
        return dict(frame='base_link',normal=normal.tolist(),position=[0.,0.,float(coefficients[2])],
                    inliers=int(keep.sum()),xy_span_m=span.tolist(),residual_rms_m=rms,
                    source='observed_low_plane')
    return None


def plane_height(plane,xy):
    normal=np.asarray(plane['normal']);position=np.asarray(plane['position'])
    xy=np.asarray(xy)
    return position[2]-((xy-position[:2])*normal[:2]).sum(axis=-1)/normal[2]
