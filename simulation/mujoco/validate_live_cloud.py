#!/usr/bin/env python3
"""Offline cloud transport and native collision integration regression."""
import math
import struct
import time
from types import SimpleNamespace as Obj
import numpy as np
import mujoco
from cloud_transport import xyz_points,transform_points
from live_cloud_scene import load_model,LiveCloudScene
from collision_checker import CollisionChecker
from simulation_model import MODEL


def main():
    # Organized padded big-endian cloud with nonzero XYZ offsets and a NaN.
    fields=[Obj(name=name,offset=offset,datatype=7,count=1) for name,offset in [('x',4),('y',8),('z',12)]]
    raw=bytearray(48)
    struct.pack_into('>fff',raw,4,1,2,3);struct.pack_into('>fff',raw,28,float('nan'),0,0)
    msg=Obj(fields=fields,point_step=20,row_step=24,width=1,height=2,data=raw,is_bigendian=True)
    assert xyz_points(msg)==[[1,2,3]]
    tf=Obj(rotation=Obj(x=0,y=0,z=math.sqrt(.5),w=math.sqrt(.5)),translation=Obj(x=1,y=2,z=3))
    assert np.allclose(transform_points([[1,0,0]],tf),[[1,3,3]])
    m=load_model(MODEL);d=mujoco.MjData(m);mujoco.mj_forward(m,d);scene=LiveCloudScene(m,d)
    target=[[.5+x,.3+y,.3+z] for x in [-.02,.02] for y in [-.02,.02] for z in [-.02,.02]]
    point=d.geom_xpos[m.geom('Link2_collision_3').id].copy()
    snapshot=dict(frame='base_link',received_wall=time.time(),target=target,obstacles=[point.tolist()])
    scene.apply(snapshot)
    collisions=[c for c in CollisionChecker(m).read(d) if c.forbidden and (c.geom1.startswith('scene_voxel') or c.geom2.startswith('scene_voxel'))]
    assert collisions and all(c.category=='environment' for c in collisions)
    snapshot['obstacles']=[];snapshot['received_wall']=time.time();scene.apply(snapshot)
    assert not any(c.geom1.startswith('scene_voxel') or c.geom2.startswith('scene_voxel') for c in CollisionChecker(m).read(d))
    scene.physics_active=True
    address=m.joint('apple_free').qposadr[0]
    d.qpos[address+2]+=.05
    physical_position=d.qpos[address:address+3].copy()
    snapshot['received_wall']=time.time();scene.apply(snapshot)
    assert np.array_equal(d.qpos[address:address+3],physical_position), 'Camera overwrote dynamic apple'
    expired=dict(snapshot,received_wall=time.time()-3)
    try:scene.apply(expired)
    except ValueError:pass
    else:raise AssertionError('Expired clouds accepted')
    print('PASS padded PointCloud2 / endian / NaN / timestamped rigid TF')
    print('PASS live native voxel collision / classification / removed voxel clearing / expired scene rejection')
    print('MuJoCo',mujoco.__version__,'voxel capacity',m.nmocap)


if __name__=='__main__':main()
