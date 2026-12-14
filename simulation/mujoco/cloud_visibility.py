"""Pure visualization occlusion; never used to remove collision observations."""
import numpy as np


def visible_outside_sphere(points,eye,center,radius,parallel_direction=None):
    points=np.asarray(points,float).reshape(-1,3)
    if not len(points):return np.ones(0,bool)
    if parallel_direction is not None:
        direction=np.asarray(parallel_direction,float).copy()
        direction/=max(np.linalg.norm(direction),1e-20)
        delta=points-np.asarray(center)
        perpendicular=delta-np.outer(delta@direction,direction)
        squared=np.einsum('ij,ij->i',perpendicular,perpendicular)
        front=float((np.asarray(center)-eye)@direction)-np.sqrt(np.maximum(radius*radius-squared,0))
        depth=(points-eye)@direction
        return ~((squared<radius*radius)&(front>0)&(depth>front+1e-6))
    rays=points-np.asarray(eye);origin=np.asarray(eye)-np.asarray(center)
    a=np.einsum('ij,ij->i',rays,rays)
    b=rays@origin;c=float(origin@origin-radius*radius)
    discriminant=b*b-a*c
    t=(-b-np.sqrt(np.maximum(discriminant,0)))/np.maximum(a,1e-20)
    behind=(a>1e-20)&(discriminant>0)&(t>0)&(t<1-1e-6)
    return ~behind
