#!/usr/bin/env python3
"""Add observed RGB-D clouds to the existing detector's single camera pipeline."""
from collections import deque
from types import SimpleNamespace
import threading
import time
import numpy as np
import rclpy
from sensor_msgs.msg import PointCloud2
from apple_vision.apple_detector_node import AppleDetectorNode
from rgbd_projection import AlignedDepthProjector
from instance_regions import InstanceRegions
from observed_cloud_cache import OBSERVED_PAIR_PATH, write_pair
from temporal_depth import TemporalDepth
import scene_timing
from scene_versions import RUNTIME, write_message


class DenseCloudNode(AppleDetectorNode):
    def __init__(self):
        self.temporal_depth = TemporalDepth()
        super().__init__()
        import pyrealsense2 as rs
        self.depth_projector=AlignedDepthProjector(rs)
        self.instance_regions=InstanceRegions()
        self.observed_target=self.create_publisher(PointCloud2,'/apple/target_cloud_observed',2)
        self.observed_environment=self.create_publisher(PointCloud2,'/scene/environment_cloud_observed',2)
        self.last_quality=0
        self.last_temporal_warning=0
        self.last_cache_warning=0
        self.environment_depth=None
        self.temporal_ms=None
        self.timing_frame_start=None
        self.latest_frames = None
        self.frame_source_stamp = None
        self.frame_received = None
        self.capture_replaced = 0
        self.projection_replaced = 0
        self.frame_lock = threading.Lock()
        self.capture_stop = threading.Event()
        self.capture_history = deque(maxlen=30)
        self.inference_history = deque(maxlen=30)
        self.cloud_history = deque(maxlen=30)
        self.last_metrics = 0.
        self.projection_queue = threading.Condition()
        self.latest_cloud_input = None
        self.target_epoch = 0
        self.projection_thread = threading.Thread(target=self.project_frames, name='rgbd-projection', daemon=True)
        self.projection_thread.start()
        self.capture_thread = threading.Thread(target=self.capture_frames, name='realsense-capture', daemon=True)
        self.capture_thread.start()
        self.get_logger().info('Obstacle depth: RealSense disparity temporal filter, alpha=0.4 delta=20 persistence=3')

    def capture_frames(self):
        while not self.capture_stop.is_set():
            try:
                frames = self.pipeline.poll_for_frames()
            except RuntimeError as exc:
                self.get_logger().error(f'RealSense capture failed: {exc}')
                return
            if not frames:
                self.capture_stop.wait(.002)
                continue
            color = frames.get_color_frame()
            if not color:
                continue
            sample = (time.monotonic(), color.get_frame_number(), color.get_timestamp())
            stamp = self.get_clock().now().to_msg()
            with self.frame_lock:
                self.capture_history.append(sample)
                if self.latest_frames is not None:
                    self.capture_replaced += 1
                self.latest_frames = (frames, stamp, sample[0])

    def _next_frames(self):
        with self.frame_lock:
            sample, self.latest_frames = self.latest_frames, None
        if sample is None:
            return None
        frames, self.frame_source_stamp, self.frame_received = sample
        self.inference_history.append(time.monotonic())
        return frames

    def _frame_stamp(self):
        return self.frame_source_stamp

    @staticmethod
    def fps(stamps, now):
        if len(stamps) < 2 or now - stamps[-1] > 5.:
            return None
        return (len(stamps) - 1) / max(.001, stamps[-1] - stamps[0])

    def process_frame(self):
        self.timing_frame_start=time.monotonic_ns() if scene_timing.enabled() else None
        super().process_frame()
        now = time.monotonic()
        if now - self.last_metrics >= .5:
            with self.frame_lock:
                captured = tuple(self.capture_history)
                projected = tuple(self.cloud_history)
                capture_replaced = self.capture_replaced
            with self.projection_queue:
                projection_replaced = self.projection_replaced
            camera_fps = None
            if len(captured) > 1 and now - captured[-1][0] < 5.:
                _, first_frame, first_ms = captured[0]
                _, last_frame, last_ms = captured[-1]
                if last_frame > first_frame and last_ms > first_ms:
                    camera_fps = 1000. * (last_frame-first_frame)/(last_ms-first_ms)
            write_message(RUNTIME / 'vision_fps.json', dict(
                updated_monotonic=now, camera=camera_fps,
                inference=self.fps(self.inference_history, now), cloud=self.fps(projected, now),
                capture_replaced=capture_replaced, projection_replaced=projection_replaced))
            self.last_metrics = now

    def destroy_node(self):
        self.capture_stop.set()
        with self.projection_queue:
            self.projection_queue.notify()
        self.capture_thread.join()
        self.projection_thread.join()
        super().destroy_node()

    def _on_aligned_depth(self, depth_frame):
        if getattr(self,'timing_frame_start',None) is not None:
            self.timing_aligned_ns=time.monotonic_ns()
            try:
                self.timing_device_stamp=dict(device_frame_number=depth_frame.get_frame_number(),
                                             device_stamp_ms=depth_frame.get_timestamp(),
                                             device_stamp_domain=str(depth_frame.get_frame_timestamp_domain()))
            except (AttributeError,RuntimeError):
                self.timing_device_stamp={}
        self.environment_depth = None
        self.temporal_ms = None
        started = time.monotonic()
        try:
            self.environment_depth = self.temporal_depth.process(depth_frame)
        except RuntimeError as exc:
            if started - self.last_temporal_warning >= 3.:
                self.last_temporal_warning = started
                self.get_logger().warning('Obstacle depth uses raw frame after temporal filter failure: {}'.format(exc))
        else:
            self.temporal_ms = (time.monotonic() - started) * 1000
        if getattr(self,'timing_frame_start',None) is not None:
            self.timing_temporal_end_ns=time.monotonic_ns()

    def _select_target_cb(self, message):
        super()._select_target_cb(message)
        self.target_epoch += 1

    def _publish_cloud_pair(self, depth_image, depth_frame, intrinsics, header, detections, masks, apples):
        incoming = SimpleNamespace(
            depth=depth_image, frame=depth_frame, intrinsics=intrinsics, header=header,
            detections=detections, masks=masks, apples=list(apples), selected=self.target_apple_id,
            epoch=self.target_epoch, env_frame=self.environment_depth,
            capture_received=self.frame_received,
            frame_start=self.timing_frame_start, temporal_ms=self.temporal_ms,
            aligned=getattr(self, 'timing_aligned_ns', None), temporal_end=getattr(self, 'timing_temporal_end_ns', None),
            device_stamp=getattr(self, 'timing_device_stamp', {}))
        with self.projection_queue:
            if self.latest_cloud_input is not None:
                self.projection_replaced += 1
            self.latest_cloud_input = incoming
            self.projection_queue.notify()

    def project_frames(self):
        while not self.capture_stop.is_set():
            with self.projection_queue:
                self.projection_queue.wait_for(lambda: self.capture_stop.is_set() or self.latest_cloud_input is not None)
                if self.capture_stop.is_set():
                    return
                incoming, self.latest_cloud_input = self.latest_cloud_input, None
            if incoming.epoch != self.target_epoch:
                continue
            try:
                self._project_cloud(incoming)
            except (OSError, ValueError, RuntimeError) as exc:
                self.get_logger().warning(f'Observed cloud projection failed: {exc}')

    def _project_cloud(self, incoming):
        depth_image, depth_frame, intrinsics = incoming.depth, incoming.frame, incoming.intrinsics
        header, detections, masks = incoming.header, incoming.detections, incoming.masks
        started=time.monotonic()
        collect=scene_timing.enabled()
        if collect:
            projection_start_ns=time.monotonic_ns()
        target=next((d for d in detections if d.get('display_id')==incoming.selected),None)
        if target is None and incoming.selected<0 and detections:target=detections[0]
        height,width=depth_image.shape
        depth=depth_image.astype(np.float32)*depth_frame.get_units()
        valid=np.isfinite(depth)&(depth>.15)&(depth<1.2)
        env_frame = incoming.env_frame if incoming.env_frame is not None else depth_frame
        env_depth = (np.asanyarray(env_frame.get_data()).astype(np.float32)*env_frame.get_units()
                     if env_frame is not depth_frame else depth)
        env_valid = np.isfinite(env_depth)&(env_depth>.15)&(env_depth<1.2)
        u,v=np.meshgrid(np.arange(width),np.arange(height))
        # Use the same aligned-color intrinsics as the original pipeline.
        self.depth_projector.begin(depth_frame,intrinsics,depth_image.shape)
        def points_from(region,stride,depth_m):
            selected=region&((u%stride)==0)&((v%stride)==0)
            vv,uu=np.where(selected);z=depth_m[vv,uu]
            return self.depth_projector.selected(vv,uu,z,intrinsics)
        region=np.zeros((height,width),bool);environment_region=env_valid;region_quality={}
        with scene_timing.span('T3_instance_separation') as separation:
            if target is not None:
                mask=masks.get(target['id'])
                region,environment_region,region_quality=self.instance_regions.masks(
                    mask,target['box'],target['id'],depth,valid,environment_valid=env_valid)
            if collect:
                separation.update(frame_id=header.frame_id,
                                  source_stamp_ns=header.stamp.sec*1000000000+header.stamp.nanosec,
                                  target_id=None if target is None or target.get('display_id') is None else int(target['display_id']),
                                  input_pixels=int(depth.size),output_target_pixels=int(region.sum()))
        target_points=points_from(region&valid,1,depth)
        if len(target_points):
            middle=np.median(target_points[:,2]);mad=np.median(np.abs(target_points[:,2]-middle))
            target_points=target_points[np.abs(target_points[:,2]-middle)<max(.025,4*1.4826*mad)]
        if env_frame is not depth_frame:
            self.depth_projector.begin(env_frame,intrinsics,depth_image.shape)
        environment=points_from(environment_region,2,env_depth)
        target_id = int(target['display_id']) if target is not None else -1
        stamp = header.stamp.sec * 1000000000 + header.stamp.nanosec
        if collect:
            projection_end_ns=time.monotonic_ns()
            tags=dict(scene_id=f'{header.frame_id}:{stamp}',source_stamp_ns=stamp,frame_id=header.frame_id,
                      target_id=None if target is None or target.get('display_id') is None else int(target['display_id']),
                      requested_target_id=int(incoming.selected))
        if incoming.epoch != self.target_epoch:
            return
        try:
            write_pair(OBSERVED_PAIR_PATH, stamp, header.frame_id, target_points, environment,
                       self.get_clock().now().nanoseconds / 1e9, target_id=target_id)
        except OSError as exc:
            now = time.monotonic()
            if now - self.last_cache_warning >= 3.:
                self.last_cache_warning = now
                self.get_logger().warning(f'Observed RGB-D shared cache write failed: {exc}')
        pair_published_ns = time.monotonic_ns()
        with self.frame_lock:
            self.cloud_history.append(pair_published_ns / 1e9)
        for publisher,points in [(self.observed_target,target_points),(self.observed_environment,environment)]:
            publisher.publish(self._pick_point_cloud(header, points, target_id))
        if incoming.epoch == self.target_epoch:
            # Publish the legacy detector topics after the versioned consumer can read the pair.
            super()._publish_target_cloud(depth_image, depth_frame, intrinsics, header, detections, masks,
                                          selected_id=incoming.selected)
            super()._publish_obstacle_cloud(depth_image, depth_frame, intrinsics, header, detections, masks,
                                            incoming.apples, selected_id=incoming.selected)
        now=time.monotonic()
        if collect:
            if incoming.frame_start is not None:
                scene_timing.emit('T1_camera_poll_align',incoming.frame_start,end_ns=incoming.aligned,
                                  **tags,**incoming.device_stamp,camera_receive_aligned_monotonic_ns=incoming.aligned)
                scene_timing.emit('T2_temporal_filter_hook',incoming.aligned,end_ns=incoming.temporal_end,
                                  **tags,filter_returned_frame=incoming.env_frame is not None,
                                  filter_reported_ms=incoming.temporal_ms)
                scene_timing.emit('detector_processing_before_cloud',incoming.temporal_end,
                                  end_ns=projection_start_ns,**tags,
                                  note='YOLO, masks, detection assembly and apple messages')
            scene_timing.emit('T3_point_cloud_projection',projection_start_ns,end_ns=projection_end_ns,
                              **tags,input_pixels=int(depth.size),target_points=len(target_points),
                              environment_points=len(environment))
            scene_timing.emit('point_cloud_cache_publish',projection_end_ns,end_ns=pair_published_ns,**tags,
                              capture_to_cache_ms=(pair_published_ns / 1e9-incoming.capture_received)*1000)
        if now-self.last_quality>3:
            self.get_logger().info('Observed RGB-D mask={} valid_depth_ratio={:.3f} target={} environment={} frame={}'.format(
                int(region.sum()),float(valid.mean()),len(target_points),len(environment),header.frame_id))
            self.get_logger().info('RGB-D projection={} processing_ms={:.1f} header_age_s={:.3f} {}'.format(
                self.depth_projector.mode,(now-started)*1000,
                self.get_clock().now().nanoseconds/1e9-header.stamp.sec-header.stamp.nanosec/1e9,
                self.depth_projector.error))
            self.get_logger().info('Instance separation: {}'.format(region_quality))
            if incoming.temporal_ms is not None:
                self.get_logger().info(
                    'Obstacle temporal_ms={:.2f} raw_valid={} filtered_valid={}'.format(
                        incoming.temporal_ms, int(valid.sum()), int(env_valid.sum())))
            self.last_quality=now


if __name__=='__main__':
    rclpy.init();node=None
    try:
        node=DenseCloudNode();rclpy.spin(node)
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()
