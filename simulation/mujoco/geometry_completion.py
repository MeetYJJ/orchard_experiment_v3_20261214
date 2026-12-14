"""Inferred sphere/box solids with observation-preserving separation."""
import numpy as np
from scene_freshness import SceneError


def uniform_sample(points,maximum=64):
    points=np.asarray(points,float).reshape(-1,3)
    if len(points)<=maximum:return points.copy()
    # Farthest point sampling, in metres, over the full observed surface.
    first=int(np.argmax(np.sum((points-points.mean(0))**2,axis=1)))
    indices=[first];distance=np.sum((points-points[first])**2,axis=1)
    for _ in range(maximum-1):
        index=int(np.argmax(distance));indices.append(index)
        distance=np.minimum(distance,np.sum((points-points[index])**2,axis=1))
    return points[indices]


def _sphere_from_silhouette(points, origin):
    if len(points) < 128 or origin is None or not np.isfinite(points).all():
        return None
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        return None
    offsets = points - origin
    depth = np.linalg.norm(offsets, axis=1)
    axis = np.median(offsets, axis=0)
    axis_length = np.linalg.norm(axis)
    if axis_length < .01 or np.any(depth < .01):
        return None
    axis /= axis_length
    horizontal = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    horizontal /= np.linalg.norm(horizontal)
    basis = np.column_stack((horizontal, np.cross(axis, horizontal)))
    forward = offsets @ axis
    if np.any(forward <= 0):
        return None
    image = (offsets @ basis) / forward[:, None]
    low, high = np.percentile(image, (.5, 99.5), axis=0)
    midpoint = (low + high) / 2
    axis = axis + basis @ midpoint
    axis /= np.linalg.norm(axis)

    cosine = np.clip((offsets @ axis) / depth, 0, 1)
    sine = np.sqrt(1 - cosine**2)
    silhouette = float(np.percentile(sine, 99.5))
    rim = (sine >= .82 * silhouette) & (sine <= 1.05 * silhouette)
    u, v = (image[rim] - midpoint).T
    sectors = np.floor((np.arctan2(v, u) + np.pi) * (4 / np.pi)).astype(int) % 8
    if silhouette <= 0 or np.any(np.bincount(sectors, minlength=8) < 3):
        return None

    # For a sphere tangent to the silhouette cone, R = L * sin(half_angle).
    # Solve the front ray intersection for L from the interior observations.
    interior = sine < .92 * silhouette
    if np.count_nonzero(interior) < 32:
        return None
    ray_entry = cosine[interior] - np.sqrt(silhouette**2 - sine[interior]**2)
    if np.any(ray_entry <= 0):
        return None
    center_distance = np.median(depth[interior] / ray_entry)
    center = origin + center_distance * axis
    radius = float(center_distance * silhouette)
    residual = np.abs(np.linalg.norm(points - center, axis=1) - radius)
    if .005 <= radius <= .15 and np.median(residual) <= .005:
        return center, radius
    return None


def sphere_from_cloud(points, observed, camera_origin=None):
    points=np.asarray(points,float)
    if observed:
        silhouette_fit = _sphere_from_silhouette(points, camera_origin)
        if silhouette_fit is not None:
            return silhouette_fit
    center=(points.min(0)+points.max(0))/2
    radius=float(np.max(np.linalg.norm(points-center,axis=1)))
    if observed:
        retained=points
        for _ in range(3):
            matrix=np.column_stack((2*retained,np.ones(len(retained))))
            fit,_,rank,_=np.linalg.lstsq(matrix,np.sum(retained*retained,axis=1),rcond=None)
            value=fit[3]+np.dot(fit[:3],fit[:3])
            if rank<4 or value<=0:raise SceneError('TARGET_GEOMETRY_INVALID','苹果球拟合退化')
            center=fit[:3];radius=float(np.sqrt(value))
            residual=np.abs(np.linalg.norm(points-center,axis=1)-radius)
            mask=residual<=max(.002,3*float(np.median(residual)))
            if mask.sum()<8:break
            retained=points[mask]
        if np.median(np.abs(np.linalg.norm(points-center,axis=1)-radius))>.005:
            raise SceneError('TARGET_GEOMETRY_INVALID','苹果观测与球体几何不一致')
    if not .005<=radius<=.15:raise SceneError('TARGET_GEOMETRY_INVALID','苹果半径超出范围')
    return center,radius


def distance_to_box(center,low,high):
    return float(np.linalg.norm(np.maximum(np.maximum(low-center,center-high),0)))


def complete_boxes(points,center,radius,leaf,capacity,max_adjustment=.002,
                   refine_local=False,local_radius=.20,local_padding=.002,source_groups=None):
    """Fill local observed bounds, split inferred overlap; never delete observations."""
    points=np.asarray(points,float).reshape(-1,3)
    if not len(points):return [],radius,dict(overlap_points=0,radius_adjustment_m=0.)
    nearest=float(np.linalg.norm(points-center,axis=1).min())
    adjustment=max(0.,radius-nearest) if nearest<radius-1e-10 else 0.
    if adjustment:adjustment+=1e-8
    # Small fitting uncertainty is reconciled against measured environment.
    # A larger conflict needs another segmentation/depth observation.
    if adjustment>max_adjustment:
        raise SceneError('GEOMETRY_CONFLICT','苹果球与环境实测点冲突 {:.1f} mm，请复核分割或深度'.format(adjustment*1000))
    effective=radius-adjustment
    overlap_points=int(np.sum(np.linalg.norm(points-center,axis=1)<radius))
    # Do not infer a large solid across unobserved gaps when voxel adaptation
    # coarsens the collision grid. Completion blocks are at most 4 cm wide.
    near=(np.linalg.norm(points-center,axis=1)<=local_radius) if refine_local else np.zeros(len(points),bool)
    widths=np.where(near,leaf,min(leaf*4,.04))
    keys=np.column_stack((near.astype(np.int64),np.floor(points/widths[:,None]).astype(np.int64)))
    _,inverse=np.unique(keys,axis=0,return_inverse=True)
    order=np.argsort(inverse);edges=np.r_[0,np.flatnonzero(np.diff(inverse[order]))+1,len(order)]
    boxes=[]

    def record(low,high,group):
        boxes.append(((low+high)/2,(high-low)/2))
        if source_groups is not None:
            source_groups.append(group)

    def append(group,padding):
        low=group.min(0)-padding;high=group.max(0)+padding
        if distance_to_box(center,low,high)>=effective:
            record(low,high,group);return
        # Try clipping an inferred box face, preserving every measured point.
        choices=[]
        for axis in range(3):
            other=[i for i in range(3) if i!=axis]
            lateral=np.maximum(np.maximum(low[other]-center[other],center[other]-high[other]),0)
            reach=np.sqrt(max(0.,effective**2-float(lateral@lateral)))
            lower_plane=center[axis]+reach
            upper_plane=center[axis]-reach
            if group[:,axis].min()>=lower_plane:
                new_low=low.copy();new_low[axis]=max(low[axis],lower_plane)
                choices.append((new_low,high.copy()))
            if group[:,axis].max()<=upper_plane:
                new_high=high.copy();new_high[axis]=min(high[axis],upper_plane)
                choices.append((low.copy(),new_high))
        if choices:
            low,high=max(choices,key=lambda pair:np.prod(pair[1]-pair[0]))
            record(low,high,group);return
        if len(group)>1:
            axis=int(np.argmax(np.ptp(group,axis=0)));ordered=group[np.argsort(group[:,axis])]
            middle=len(ordered)//2
            append(ordered[:middle],padding);append(ordered[middle:],padding)
        elif padding>1e-8:
            append(group,padding/2)
        else:raise SceneError('GEOMETRY_CONFLICT','环境点无法构成与苹果分离的碰撞体')

    for start,end in zip(edges[:-1],edges[1:]):
        group=order[start:end]
        append(points[group],min(leaf/2,local_padding) if near[group[0]] else leaf/2)
        if len(boxes)>capacity:raise SceneError('COLLISION_CAPACITY','补全长方体超过碰撞池容量')
    if any(distance_to_box(center,pos-half,pos+half)<effective-1e-10 for pos,half in boxes):
        raise SceneError('GEOMETRY_CONFLICT','补全后的球体与长方体仍有交叠')
    return boxes,effective,dict(overlap_points=overlap_points,radius_adjustment_m=adjustment,
                                refined_local_points=int(near.sum()),local_padding_m=local_padding if refine_local else None)
