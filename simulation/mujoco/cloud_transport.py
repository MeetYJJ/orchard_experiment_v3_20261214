"""Vectorized PointCloud2 XYZ decoding and rigid transforms (Python 3.8+)."""
import math
import base64
import numpy as np


def xyz_points(message,as_array=False):
    fields={field.name:field for field in message.fields}
    if not all(name in fields for name in ('x','y','z')):
        raise ValueError('PointCloud2 missing XYZ fields')
    if not message.point_step or message.row_step < message.width*message.point_step:
        raise ValueError('Invalid PointCloud2 layout')
    formats={7:'f4',8:'f8'}
    definitions=[]
    for name in ('x','y','z'):
        field=fields[name]
        if field.datatype not in formats or field.count!=1:
            raise ValueError('XYZ must be scalar FLOAT32 or FLOAT64')
        definition=('>' if message.is_bigendian else '<')+formats[field.datatype]
        if field.offset<0 or field.offset+np.dtype(definition).itemsize>message.point_step:
            raise ValueError('Invalid XYZ offset')
        definitions.append(definition)
    if len(message.data)<message.height*message.row_step:raise ValueError('Truncated cloud')
    if message.width==0 or message.height==0:return np.empty((0,3)) if as_array else []
    dtype=np.dtype(dict(names=['x','y','z'],formats=definitions,
                        offsets=[fields[name].offset for name in ('x','y','z')],itemsize=message.point_step))
    cloud=np.ndarray(shape=(message.height,message.width),dtype=dtype,buffer=message.data,
                     strides=(message.row_step,message.point_step))
    points=np.column_stack([cloud[name].reshape(-1) for name in ('x','y','z')])
    result=points[np.isfinite(points).all(axis=1)]
    return result if as_array else result.tolist()


def transform_points(points, transform,as_array=False):
    q=transform.rotation;t=transform.translation
    x,y,z,w=q.x,q.y,q.z,q.w
    norm=math.sqrt(x*x+y*y+z*z+w*w)
    if norm<1e-9:raise ValueError('Invalid TF quaternion')
    x,y,z,w=[v/norm for v in (x,y,z,w)]
    rotation=np.asarray(((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
                         (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
                         (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y))))
    values=np.asarray(points,dtype=float).reshape(-1,3)
    result=values@rotation.T+np.array([t.x,t.y,t.z])
    return result if as_array else result.tolist()


def pack_points(points):
    values=np.asarray(points,dtype='<f8').reshape(-1,3)
    return dict(encoding='xyz_f64_le_base64',count=len(values),data=base64.b64encode(values.tobytes()).decode('ascii'))


def unpack_points(points):
    if not isinstance(points,dict):return np.asarray(points,float).reshape(-1,3)
    if points.get('encoding')!='xyz_f64_le_base64':raise ValueError('Unknown scene XYZ encoding')
    raw=base64.b64decode(points['data'],validate=True)
    if len(raw)!=int(points['count'])*24:raise ValueError('Truncated scene XYZ buffer')
    return np.frombuffer(raw,dtype='<f8').reshape(-1,3)
