"""SAM boundary/tracking regions for the simulation RGB-D adapter only."""
import numpy as np
import cv2


class InstanceRegions:
    def __init__(self):
        self.reference=None;self.box=None;self.track_id=None

    def masks(self,mask,box,track_id,depth_m,valid,*,environment_valid=None):
        height,width=depth_m.shape
        if environment_valid is None:
            environment_valid=valid
        x1,y1,x2,y2=map(float,box)
        if x2<=x1 or y2<=y1:
            return np.zeros_like(valid),environment_valid.copy(),dict(mode='invalid_box')
        if mask is None:
            full=np.zeros((height,width),np.uint8)
            left=max(0,min(width,int(x1)));right=max(0,min(width,int(x2)+1))
            top=max(0,min(height,int(y1)));bottom=max(0,min(height,int(y2)+1))
            full[top:bottom,left:right]=1
            mode='box_depth_fallback'
        else:
            full=np.asarray(mask,np.uint8)
            if full.shape!=(height,width):full=cv2.resize(full,(width,height),interpolation=cv2.INTER_NEAREST)
            mode='instance_mask'
            if self.reference is mask and self.track_id==track_id:
                a,b,c,d=self.box
                sx=(x2-x1)/max(c-a,1);sy=(y2-y1)/max(d-b,1)
                transform=np.array([[sx,0,x1-sx*a],[0,sy,y1-sy*b]],np.float32)
                full=cv2.warpAffine(full,transform,(width,height),flags=cv2.INTER_NEAREST)
                mode='tracked_instance_mask'
            else:
                self.reference=mask;self.box=(x1,y1,x2,y2);self.track_id=track_id
        full=full>0
        core=cv2.erode(full.astype(np.uint8),np.ones((3,3),np.uint8))>0
        if (core&valid).sum()<8:core=full.copy()
        values=depth_m[core&valid]
        consistent=np.zeros_like(valid)
        if len(values):
            median=float(np.median(values));mad=float(np.median(np.abs(values-median)))
            band=min(.06,max(.025,4*1.4826*mad))
            consistent=valid&(np.abs(depth_m-median)<=band)
        # Erosion is for reliable target reconstruction only. Its removed ring
        # remains part of this apple instance, not a new environment object.
        target=core&consistent
        # A persisted depth with no current observation can be used outside
        # the apple silhouette. Inside it, keep those pixels unclassified.
        environment=environment_valid&~(full&(consistent|~valid))
        diagnostics=dict(mode=mode,full_pixels=int(full.sum()),core_pixels=int(core.sum()),
                         protected_boundary_pixels=int((full&~core&consistent).sum()),
                         depth_conflict_pixels=int((full&valid&~consistent).sum()))
        return target,environment,diagnostics
