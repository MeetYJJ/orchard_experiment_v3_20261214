#!/usr/bin/env python3
"""Bridge synchronized ROS RGB-D clouds and measured joints into MuJoCo."""
from collections import deque
import fcntl
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace
import rclpy
import tf2_ros
from builtin_interfaces.msg import Time as HeaderTime
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Header
from arm_scene_feedback import JOINT_NAMES, LocalArmFeedback
from cloud_transport import xyz_points, transform_points, pack_points
from scene_freshness import SceneError, scene_age
from cloud_pairing import CloudPairs,stamp_ns
from observed_cloud_cache import OBSERVED_PAIR_PATH, read_pair
from observed_ground import estimate_ground
from rclpy.node import Node
import scene_timing
from scene_versions import BRIDGE_STATUS, RUNTIME, apple_tracks, write_message

ROOT=Path(__file__).resolve().parents[2]
CHANNEL=RUNTIME


class Bridge(Node):
    def __init__(self):
        super().__init__('mujoco_trajectory_bridge')
        CHANNEL.mkdir(parents=True, exist_ok=True)
        self.clouds={}
        self.cloud_pairs=CloudPairs()
        self.ground_plane=None
        self.pending_clouds=None
        self.target_tags = {}
        self.arm_history = deque(maxlen=40)
        self.last_arm_written_ns = 0
        self.local_feedback = LocalArmFeedback()
        self.last_diagnostic=0
        self.last_published_stamps=None
        self.observed_cache=Path(os.environ.get('ORCHARD_OBSERVED_PAIR', OBSERVED_PAIR_PATH))
        self.last_cache_mtime=None
        self.tf_buffer=tf2_ros.Buffer()
        self.tf_listener=tf2_ros.TransformListener(self.tf_buffer,self)
        self.declare_parameter('target_cloud_topic','/apple/target_cloud_observed')
        self.declare_parameter('environment_cloud_topic','/scene/environment_cloud_observed')
        # Match the reliable RGB-D publishers so DDS can repair missing
        # fragments of the large environment cloud before exact-stamp pairing.
        cloud_qos=QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE)
        for kind,parameter in [('target','target_cloud_topic'),('obstacles','environment_cloud_topic')]:
            self.create_subscription(PointCloud2,self.get_parameter(parameter).value,
                                     lambda msg,k=kind:self.cloud_callback(k,msg),cloud_qos)
        for source, topic in enumerate(('/apple/target_cloud', '/apple/obstacle_cloud')):
            self.create_subscription(PointCloud2, topic, lambda msg, i=source: self.tag_callback(i, msg), cloud_qos)
        self.create_timer(.2,self.publish_scene)
        self.create_subscription(JointState, '/mujoco/live_joint_states', self.live_arm_state, 1)
        self.get_logger().info(
            f'[SCENE INPUT] runtime={CHANNEL} domain={os.environ.get("ROS_DOMAIN_ID", "0")} '
            f'localhost_only={os.environ.get("ROS_LOCALHOST_ONLY", "0")} '
            f'rmw={rclpy.get_rmw_implementation_identifier()}')

    def live_arm_state(self, message):
        stamp = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) / 1e9
        if stamp <= 0 or not 0 <= age <= 1.0 or len(message.name) != len(message.position):
            return
        positions = dict(zip(message.name, message.position))
        names = list(JOINT_NAMES)
        if not all(name in positions and math.isfinite(positions[name]) for name in names):
            return
        sample = dict(joint_names=names, positions_rad=[positions[name] for name in names],
                      stamp_ns=stamp, received_monotonic=time.monotonic() - age)
        self.arm_history.append(sample)
        self.write_arm_sample(sample)

    def write_arm_sample(self, sample):
        if sample['stamp_ns'] <= self.last_arm_written_ns:
            return
        try:
            write_message(CHANNEL / 'live_arm.json', sample)
        except OSError as exc:
            self.get_logger().warning('MuJoCo 实机关节状态写入失败：{}'.format(exc), throttle_duration_sec=3.)
        else:
            self.last_arm_written_ns = sample['stamp_ns']

    @staticmethod
    def target_id(message):
        field = next((field for field in message.fields if field.name == 'target_id'
                      and field.datatype == field.INT32 and field.count == 1), None)
        if (field is None or not message.width or message.is_bigendian
                or not 0 <= field.offset <= min(message.point_step, len(message.data))-4):
            return None
        return struct.unpack_from('<i', message.data, field.offset)[0]

    def tag_callback(self, source, message):
        target = self.target_id(message)
        if target is not None:
            stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            key = (stamp, message.header.frame_id)
            entry = self.target_tags.setdefault(key, {})
            entry[source] = target
            if len(self.target_tags) > 32:
                self.target_tags.pop(min(self.target_tags))

    def cloud_callback(self,kind,message):
        self.clouds[kind]=dict(message=message,wall=time.time(),monotonic=time.monotonic(),
                               ros=self.get_clock().now().nanoseconds/1e9, target_id=self.target_id(message))
        self.cloud_pairs.add(kind,self.clouds[kind])

    def diagnostic(self,code,message):
        now = time.monotonic()
        if now-self.last_diagnostic>3:
            self.get_logger().info('[SCENE {}] {}'.format(code,message))
            self.last_diagnostic=now
            try:
                write_message(BRIDGE_STATUS, dict(code=code, updated_monotonic=now))
            except OSError as exc:
                self.get_logger().warning(f'场景桥接状态写入失败：{exc}')

    def read_local_pair(self):
        try:
            mtime = self.observed_cache.stat().st_mtime_ns
        except FileNotFoundError:
            return None
        if mtime == self.last_cache_mtime:
            return None
        self.last_cache_mtime = mtime
        try:
            stamp, frame, clocks, points = read_pair(self.observed_cache)
        except (OSError, ValueError, KeyError, EOFError) as exc:
            self.diagnostic('LOCAL_CACHE_INVALID', str(exc))
            return None
        if stamp <= self.cloud_pairs.committed:
            return None
        header = Header(frame_id=frame, stamp=HeaderTime(sec=stamp // 1000000000,
                                                        nanosec=stamp % 1000000000))
        return {kind: dict(message=SimpleNamespace(header=header), raw_points=cloud, **clocks)
                for kind, cloud in points.items()}

    def publish_scene(self):
        collect=scene_timing.enabled()
        timing_tags={}
        if collect:
            start_ns=time.monotonic_ns()
        try:
            local_samples = self.local_feedback.refresh(self.get_clock().now().nanoseconds, time.monotonic())
            if local_samples:
                self.write_arm_sample(local_samples[-1])
            incoming = self.cloud_pairs.pop()
            local = self.read_local_pair()
            choices = [pair for pair in (self.pending_clouds, incoming, local) if pair is not None]
            if choices:
                self.pending_clouds = max(choices, key=lambda pair: stamp_ns(pair['target']))
            if self.pending_clouds is None:
                status=self.cloud_pairs.status()
                if any(value['count'] for value in status.values()):
                    reason='等待同一 RGB-D 时间戳的另一话题；队列 {}'.format(status)
                    self.diagnostic('PAIR_WAIT',reason)
                elif not all(kind in self.clouds for kind in ('target','obstacles')):
                    self.diagnostic('CAMERA_CLOUD_MISSING','等待同帧目标和环境观测')
                return
            items=[self.pending_clouds[k] for k in ('target','obstacles')]
            transport='local_rgbd_cache' if 'raw_points' in items[0] else 'ros_pointcloud2'
            stamps=[item['message'].header.stamp.sec+item['message'].header.stamp.nanosec/1e9 for item in items]
            if collect:
                source_frame=items[0]['message'].header.frame_id
                exact=stamp_ns(items[0])
                timing_tags=dict(scene_id=f'{source_frame}:{exact}',source_stamp_ns=exact,frame_id=source_frame,
                                 pair_stamp_ns=[stamp_ns(item) for item in items],transport=transport,
                                 pair_clocks=[{k:item[k] for k in ('monotonic','ros','wall')} for item in items],
                                 receive_clock_kind='producer_cache_write' if transport=='local_rgbd_cache' else 'dds_callback')
                transform_start_ns=time.monotonic_ns()
            if stamps==self.last_published_stamps:
                self.pending_clouds=None
                return
            if min(stamps)<=0:raise SceneError('CLOCK_MISMATCH','点云 header.stamp 为零')
            header_ages=[item['ros']-stamp for item,stamp in zip(items,stamps)]
            if min(header_ages)<-.1:
                self.pending_clouds=None
                raise SceneError('CLOCK_MISMATCH','点云时间戳位于 ROS 时钟未来，检查 use_sim_time')
            received_monotonic=min(item['monotonic']-max(0,age) for item,age in zip(items,header_ages))
            age=time.monotonic()-received_monotonic
            if age < 0:
                self.pending_clouds=None
                raise SceneError('CLOCK_MISMATCH','观测时钟无效')
            scene=dict(cloud_source='observed',frame='base_link',received_wall=min(item['wall'] for item in items),
                       received_monotonic=received_monotonic,source_stamps=stamps,
                       source_frames=[item['message'].header.frame_id for item in items],
                       received_ros=[item['ros'] for item in items],source_age_at_receipt=header_ages,
                       cloud_transport=transport)
            ids = {item.get('target_id') for item in items}
            if ids == {None}:
                tags = self.target_tags.get((stamp_ns(items[0]), items[0]['message'].header.frame_id), {})
                if len(tags) != 2:
                    # Older producers write the dense cache before publishing the
                    # labeled companion clouds. Keep this pair until both arrive
                    # or a newer observation supersedes it.
                    return
                ids = set(tags.values())
            if len(ids) == 1:
                target = next(iter(ids))
                if type(target) is int and target >= 0:
                    scene['target_id'] = target
                    track = apple_tracks(stamp_ns(items[0])).get(str(target))
                    if track is not None:
                        scene['target_track'] = track
            arrays={}
            scene['source_transforms']={}
            scene['tf_transport'] = 'ros_tf'
            for kind,item in zip(('target','obstacles'),items):
                message=item['message']
                points=item['raw_points'] if 'raw_points' in item else xyz_points(message,as_array=True)
                if message.header.frame_id!='base_link':
                    if not message.header.frame_id:raise SceneError('TF_FAILURE','点云 frame_id 为空')
                    query_time = Time.from_msg(message.header.stamp)
                    try:
                        transform=self.tf_buffer.lookup_transform('base_link',message.header.frame_id,
                            query_time,timeout=Duration(seconds=0))
                    except Exception as exc:
                        try:
                            if not local_samples:
                                raise ValueError('no fresh local read-only arm feedback')
                            transform = self.local_feedback.lookup(message.header.frame_id, query_time)
                        except Exception as local_exc:
                            raise SceneError('TF_FAILURE','{} -> base_link header={} age={:.3f}s: {}; local: {}'.format(
                                message.header.frame_id, stamps[0 if kind=='target' else 1],
                                scene_age(scene), exc, local_exc)) from local_exc
                        scene['tf_transport'] = 'local_arm_feedback'
                    points=transform_points(points,transform.transform,as_array=True)
                    t=transform.transform.translation
                    q=transform.transform.rotation
                    scene['source_transforms'][kind]=dict(translation=[t.x,t.y,t.z],
                        rotation_xyzw=[q.x,q.y,q.z,q.w],target_frame='base_link',
                        source_frame=message.header.frame_id,stamp=stamps[0 if kind=='target' else 1])
                    if kind=='obstacles':
                        translation=transform.transform.translation
                        scene['sensor_origin_base']=[translation.x,translation.y,translation.z]
                        scene['sensor_origin_frame']=message.header.frame_id
                else:
                    scene['source_transforms'][kind]=dict(translation=[0.,0.,0.],rotation_xyzw=[0.,0.,0.,1.],
                        target_frame='base_link',source_frame='base_link',stamp=stamps[0 if kind=='target' else 1])
                scene[kind]=pack_points(points)
                arrays[kind]=points
            arm_history = local_samples if scene['tf_transport'] == 'local_arm_feedback' else self.arm_history
            if arm_history:
                closest = min(arm_history, key=lambda row: abs(row['received_monotonic'] - received_monotonic))
                if abs(closest['received_monotonic'] - received_monotonic) <= 1.:
                    scene['joint_feedback'] = closest
            target_available = scene['target']['count'] >= 8
            fitted_ground=(estimate_ground(arrays['obstacles'],float(arrays['target'][:,2].mean()))
                           if self.ground_plane is None and target_available else None)
            if fitted_ground is not None and self.ground_plane is None:
                fitted_ground['source_stamp']=stamps[1];self.ground_plane=fitted_ground
                self.get_logger().info('[GROUND] 观测低位平面：{}'.format(fitted_ground))
            scene['ground_plane']=self.ground_plane
            if collect:
                scene_timing.emit('T4_tf_transform_pack',transform_start_ns,**timing_tags,
                                  transforms=scene['source_transforms'],target_points=len(arrays['target']),
                                  environment_points=len(arrays['obstacles']))
            scene['bridge_write_wall']=time.time();scene['cache_updated_monotonic']=time.monotonic()
            temporary=CHANNEL/'scene.tmp'
            temporary.write_text(json.dumps(scene,separators=(',',':')))
            os.replace(str(temporary),str(CHANNEL/'scene.json'))
            if collect:
                scene_timing.emit('T4_bridge_publish',start_ns,**timing_tags,source_age_s=scene_age(scene),
                                  source_capture_monotonic_s=received_monotonic,
                                  target_points=len(arrays['target']),environment_points=len(arrays['obstacles']))
            self.last_published_stamps=stamps
            self.cloud_pairs.commit(stamp_ns(items[0]))
            self.pending_clouds=None
            bounds = {kind: (points.min(axis=0).tolist(), points.max(axis=0).tolist()) if len(points) else None
                      for kind, points in arrays.items()}
            self.diagnostic('READY' if target_available else 'VIEW_ONLY',
                            'header={} frames={} -> base_link age_s={:.3f} target={} environment={} '
                            'bounds_m={} transport={} tf_transport={}'.format(
                                stamps, scene['source_frames'], scene_age(scene), scene['target']['count'],
                                scene['obstacles']['count'], bounds, transport, scene['tf_transport']))
        except Exception as exc:
            code=getattr(exc,'code','CLOUD_INVALID')
            if collect:
                scene_timing.emit('T4_bridge_failure',start_ns,**timing_tags,outcome='ERROR',code=code,error=str(exc))
            # Only a missing historical transform is retriable for this exact
            # pair. Invalid/zero-stamp pairs must not trap newer valid input.
            if code!='TF_FAILURE' or 'extrapolation into the past' in str(exc):
                self.pending_clouds=None
            self.diagnostic(code,str(exc))


def main():
    CHANNEL.mkdir(parents=True, exist_ok=True)
    with (CHANNEL / 'grasp_bridge.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'[SCENE BRIDGE] Runtime already locked by another bridge: {CHANNEL}',
                  file=sys.stderr, flush=True)
            return 1
        rclpy.init()
        node = Bridge()
        try:
            rclpy.spin(node)
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__=='__main__':sys.exit(main())
