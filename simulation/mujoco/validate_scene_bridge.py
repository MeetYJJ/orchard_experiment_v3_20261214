#!/usr/bin/env python3
"""Foxy message/callback tests without a DDS node or camera restart."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as Obj
import numpy as np
from sensor_msgs.msg import PointCloud2,PointField
import ros_trajectory_bridge as module
from scene_freshness import scene_age
from cloud_transport import unpack_points
from cloud_pairing import CloudPairs
from observed_cloud_cache import write_pair


def cloud(frame='camera_link',offset=0):
    message=PointCloud2();message.header.frame_id=frame
    ns=int((time.time()+offset)*1e9)
    message.header.stamp.sec=ns//1000000000;message.header.stamp.nanosec=ns%1000000000
    points=np.asarray([[.1+i*.001,.2,.4] for i in range(12)],'<f4')
    message.height=1;message.width=len(points)
    message.fields=[PointField(name=n,offset=i*4,datatype=7,count=1) for i,n in enumerate(('x','y','z'))]
    message.point_step=12;message.row_step=12*len(points);message.data=points.tobytes()
    return message


class TransformBuffer:
    def __init__(self):self.failed=True;self.lookups=[]
    def lookup_transform(self,target,source,stamp,timeout):
        self.lookups.append((target,source,stamp.nanoseconds))
        if self.failed:raise RuntimeError('transform not yet available at cloud stamp')
        return Obj(transform=Obj(rotation=Obj(x=0,y=0,z=0,w=1),translation=Obj(x=1,y=0,z=0)))


def main():
    bridge=object.__new__(module.Bridge)
    bridge.clouds={};bridge.pending_clouds=None;bridge.last_published_stamps=None
    bridge.cloud_pairs=CloudPairs();bridge.ground_plane=None
    diagnostics=[]
    bridge.diagnostic=lambda code, message: diagnostics.append(code)
    bridge.get_clock=lambda:Obj(now=lambda:Obj(nanoseconds=int(time.time()*1e9)))
    bridge.get_logger=lambda:Obj(info=print)
    bridge.tf_buffer=TransformBuffer()
    with tempfile.TemporaryDirectory(prefix='orchard_bridge_') as directory:
        module.CHANNEL=Path(directory)
        bridge.observed_cache=module.CHANNEL / 'observed_cloud_pair.npz'
        bridge.last_cache_mtime=None
        bridge.publish_scene();assert diagnostics[-1]=='CAMERA_CLOUD_MISSING'
        message=cloud()
        bridge.cloud_callback('target',message);bridge.cloud_callback('obstacles',message)
        bridge.publish_scene();assert diagnostics[-1]=='TF_FAILURE' and not (module.CHANNEL/'scene.json').exists()
        bridge.tf_buffer.failed=False;bridge.publish_scene()
        def read_scene():
            return json.loads((module.CHANNEL/'scene.json').read_text())

        scene=read_scene()
        assert scene['frame']=='base_link' and scene_age(scene)<2
        assert abs(unpack_points(scene['target'])[0][0]-1.1)<1e-6
        assert bridge.tf_buffer.lookups[-1][2]==message.header.stamp.sec*1000000000+message.header.stamp.nanosec
        assert json.loads((module.CHANNEL/'scene.json').read_text())['source_frames']==['camera_link']*2
        previous=scene['cache_updated_monotonic'];bridge.publish_scene()
        assert read_scene()['cache_updated_monotonic']==previous,'Duplicate receipt refreshed stale scene'
        bridge.cloud_pairs=CloudPairs()  # independent stale-producer fixture
        stale=cloud(offset=-3)
        for kind in ('target','obstacles'):bridge.cloud_callback(kind,stale)
        bridge.publish_scene();assert diagnostics[-1]=='CAMERA_CLOUD_EXPIRED'
        future=cloud(offset=10)
        for kind in ('target','obstacles'):bridge.cloud_callback(kind,future)
        bridge.publish_scene();assert diagnostics[-1]=='CLOCK_MISMATCH'
        zero=cloud();zero.header.stamp.sec=0;zero.header.stamp.nanosec=0
        for kind in ('target','obstacles'):bridge.cloud_callback(kind,zero)
        bridge.publish_scene();assert bridge.pending_clouds is None
        base=cloud('base_link')
        for kind in ('target','obstacles'):bridge.cloud_callback(kind,base)
        calls=len(bridge.tf_buffer.lookups);bridge.publish_scene()
        assert len(bridge.tf_buffer.lookups)==calls,'Already-base cloud was transformed twice'
        # Reproduce target n+1 arriving before environment n: keep both target
        # frames and match n, rather than combining two unrelated latest slots.
        first=cloud();second=cloud()
        bridge.cloud_callback('target',first);bridge.cloud_callback('target',second)
        bridge.cloud_callback('obstacles',first);bridge.publish_scene()
        assert read_scene()['source_stamps'][0]==first.header.stamp.sec+first.header.stamp.nanosec/1e9
        bridge.cloud_callback('obstacles',second);bridge.publish_scene()
        assert read_scene()['source_stamps'][0]==second.header.stamp.sec+second.header.stamp.nanosec/1e9

        # Only the small target message arrived through DDS. The bridge must use
        # the exact same-frame 65k-point local observation and the regular TF path.
        target_message=cloud()
        bridge.cloud_callback('target',target_message)
        raw_target=np.frombuffer(target_message.data,dtype='<f4').reshape(-1,3)
        raw_env=np.random.RandomState(8).uniform(-.3,.3,(65000,3)).astype('<f4')
        stamp = module.stamp_ns({'message': target_message})
        write_pair(bridge.observed_cache, stamp, target_message.header.frame_id,
                   raw_target, raw_env, time.time())
        assert bridge.cloud_pairs.status()['obstacles']['count']==0
        bridge.publish_scene()
        scene=read_scene()
        assert scene['cloud_transport']=='local_rgbd_cache' and scene['source_stamps']==[stamp/1e9]*2
        assert bridge.tf_buffer.lookups[-1][2]==stamp
        np.testing.assert_array_equal(unpack_points(scene['target']), raw_target+[1.,0.,0.])
        np.testing.assert_array_equal(unpack_points(scene['obstacles']), raw_env+[1.,0.,0.])

        previous=scene['cache_updated_monotonic']
        bridge.publish_scene()
        assert read_scene()['cache_updated_monotonic']==previous
        bridge.cloud_pairs=CloudPairs()
        write_pair(bridge.observed_cache, stamp-3*10**9, target_message.header.frame_id,
                   raw_target, raw_env, time.time())
        bridge.publish_scene()
        assert diagnostics[-1]=='CAMERA_CLOUD_EXPIRED' and read_scene()['cache_updated_monotonic']==previous
    print('PASS Foxy PointCloud2 / exact stamped TF retry / no double transform / header-age expiry / future clock / duplicate suppression / interleaved frame pairing')
    print('PASS target-only DDS fallback / all 65,000 environment points preserved / stale local cache rejected')
    print('Offline callbacks only; no ROS node, DDS transport, camera or hardware started')


if __name__=='__main__':main()
