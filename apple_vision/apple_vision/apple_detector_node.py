#!/usr/bin/env python3

import json
import math
import os
import time
import uuid
from collections import deque

import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy
import torch
from geometry_msgs.msg import PointStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, PointCloud2, PointField
from std_msgs.msg import Empty, String
from std_msgs.msg import Int32
from ultralytics import SAM, YOLO

from apple_interfaces.msg import ApplePosition, ApplePositionArray
from simulation.mujoco.scene_versions import APPLE_TRACKS, TARGET, read_message, write_message


class AppleDetectorNode(Node):
    """Detect tracked apples and publish their 3D camera coordinates."""

    def __init__(self):
        super().__init__('apple_detector')

        self.declare_parameter('yolo_model_path', '')
        self.declare_parameter('sam_model_path', '')
        self.declare_parameter('confidence_threshold', 0.9)
        self.declare_parameter('enable_sam', False)
        self.declare_parameter('sam_every_n_frames', 3)
        # The PyQt GUI subscribes to the annotated image topic.  Keep OpenCV's
        # separate desktop window disabled unless explicitly requested.
        self.declare_parameter('show_image', False)
        self.declare_parameter('publish_topic', '/apple_positions')
        self.declare_parameter('publish_target_point', True)
        self.declare_parameter('target_point_topic', '/apple/target_point')
        self.declare_parameter(
            'annotated_image_topic', '/apple/annotated_image')
        self.declare_parameter('target_info_topic', '/apple/target_info')
        self.declare_parameter('target_cloud_topic', '/apple/target_cloud')
        self.declare_parameter('obstacle_cloud_topic', '/apple/obstacle_cloud')
        self.declare_parameter('target_volume_margin_m', 0.003)
        self.declare_parameter('obstacle_region_radius_m', 0.20)
        self.declare_parameter('cloud_publish_period', 0.10)
        self.declare_parameter('target_cloud_stride', 3)
        self.declare_parameter('obstacle_cloud_stride', 4)
        self.declare_parameter('target_mask_erode_px', 2)
        self.declare_parameter('target_apple_id', -1)
        self.declare_parameter(
            'camera_frame', 'camera_color_optical_frame')
        self.declare_parameter('camera_serial', '')
        self.declare_parameter('timer_period', 0.01)
        self.declare_parameter('depth_window_radius', 3)
        self.declare_parameter('apple_radius_m', 0.03)
        self.declare_parameter('target_stability_frames', 5)
        self.declare_parameter('target_max_jitter_m', 0.015)
        self.declare_parameter('target_min_distance_m', 0.15)
        self.declare_parameter('target_max_distance_m', 1.20)

        yolo_path = self.get_parameter(
            'yolo_model_path').get_parameter_value().string_value
        sam_path = self.get_parameter(
            'sam_model_path').get_parameter_value().string_value
        self.confidence = self.get_parameter(
            'confidence_threshold').get_parameter_value().double_value
        self.add_on_set_parameters_callback(self._on_parameters_set)
        self.enable_sam = self.get_parameter(
            'enable_sam').get_parameter_value().bool_value
        self.sam_every_n_frames = max(
            1,
            self.get_parameter(
                'sam_every_n_frames').get_parameter_value().integer_value)
        self.show_image = self.get_parameter(
            'show_image').get_parameter_value().bool_value
        publish_topic = self.get_parameter(
            'publish_topic').get_parameter_value().string_value
        self.publish_target_point = self.get_parameter(
            'publish_target_point').get_parameter_value().bool_value
        target_point_topic = self.get_parameter(
            'target_point_topic').get_parameter_value().string_value
        annotated_image_topic = self.get_parameter(
            'annotated_image_topic').get_parameter_value().string_value
        target_info_topic = self.get_parameter(
            'target_info_topic').get_parameter_value().string_value
        target_cloud_topic = self.get_parameter(
            'target_cloud_topic').get_parameter_value().string_value
        obstacle_cloud_topic = self.get_parameter(
            'obstacle_cloud_topic').get_parameter_value().string_value
        self.target_volume_margin_m = float(self.get_parameter(
            'target_volume_margin_m').value)
        self.obstacle_region_radius_m = float(self.get_parameter(
            'obstacle_region_radius_m').value)
        self.cloud_publish_period = max(0.02, float(self.get_parameter(
            'cloud_publish_period').value))
        self.target_cloud_stride = max(1, int(self.get_parameter(
            'target_cloud_stride').value))
        self.obstacle_cloud_stride = max(1, int(self.get_parameter(
            'obstacle_cloud_stride').value))
        self.target_mask_erode_px = max(0, int(self.get_parameter(
            'target_mask_erode_px').value))
        self.target_apple_id = self.get_parameter(
            'target_apple_id').get_parameter_value().integer_value
        self.camera_frame = self.get_parameter(
            'camera_frame').get_parameter_value().string_value
        camera_serial = self.get_parameter(
            'camera_serial').get_parameter_value().string_value.strip()
        timer_period = self.get_parameter(
            'timer_period').get_parameter_value().double_value
        self.depth_window_radius = max(
            0,
            self.get_parameter(
                'depth_window_radius').get_parameter_value().integer_value)
        self.apple_radius_m = max(
            0.0,
            self.get_parameter(
                'apple_radius_m').get_parameter_value().double_value)
        self.target_stability_frames = max(
            1,
            self.get_parameter(
                'target_stability_frames').get_parameter_value().integer_value)
        self.target_max_jitter_m = max(
            0.0,
            self.get_parameter(
                'target_max_jitter_m').get_parameter_value().double_value)
        self.target_min_distance_m = max(
            0.0,
            self.get_parameter(
                'target_min_distance_m').get_parameter_value().double_value)
        self.target_max_distance_m = max(
            self.target_min_distance_m,
            self.get_parameter(
                'target_max_distance_m').get_parameter_value().double_value)

        if not yolo_path:
            raise RuntimeError(
                'Parameter "yolo_model_path" must point to the YOLO weights.')
        if not os.path.isfile(yolo_path):
            raise FileNotFoundError(
                'YOLO model was not found: {0}'.format(yolo_path))
        if self.enable_sam and not sam_path:
            raise RuntimeError(
                'Parameter "sam_model_path" is required when enable_sam=true.')
        if self.enable_sam and not os.path.isfile(sam_path):
            raise FileNotFoundError(
                'SAM model was not found: {0}'.format(sam_path))

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.get_logger().info(
            'Loading YOLO model on {0}: {1}'.format(
                self.device, yolo_path))
        self.yolo_model = YOLO(yolo_path)
        self.sam_model = SAM(sam_path) if self.enable_sam else None

        self.publisher = self.create_publisher(
            ApplePositionArray, publish_topic, 10)
        self.target_point_publisher = self.create_publisher(
            PointStamped, target_point_topic, 10)
        self.annotated_image_publisher = self.create_publisher(
            CompressedImage, annotated_image_topic, 2)
        self.target_info_publisher = self.create_publisher(
            String, target_info_topic, 10)
        self.target_cloud_publisher = self.create_publisher(
            PointCloud2, target_cloud_topic, 2)
        self.obstacle_cloud_publisher = self.create_publisher(
            PointCloud2, obstacle_cloud_topic, 2)
        self.last_target_cloud_log = 0.0
        self.last_cloud_publish = 0.0
        self.latest_target_sphere = None
        self.create_subscription(Int32, '/apple/select_target_id', self._select_target_cb, 10)
        self.create_subscription(Empty, '/apple/reset_ids', self._reset_ids_cb, 10)

        self.pipeline = None
        self.pipeline_started = False
        pipeline_profile = None
        last_camera_error = None
        for attempt in range(3):
            try:
                self.pipeline = rs.pipeline()
                config = rs.config()
                if camera_serial:
                    config.enable_device(camera_serial)
                config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                pipeline_profile = self.pipeline.start(config)
                break
            except Exception as exc:
                last_camera_error = exc
                self.get_logger().warning(
                    'RealSense start attempt {0}/3 failed: {1}'.format(attempt + 1, exc))
                try:
                    if self.pipeline is not None:
                        self.pipeline.stop()
                except Exception:
                    pass
                self.pipeline = None
                time.sleep(1.0)
        if pipeline_profile is None:
            raise RuntimeError('RealSense pipeline failed after 3 attempts: {}'.format(last_camera_error))
        self.pipeline_started = True
        self.align = rs.align(rs.stream.color)
        camera_device = pipeline_profile.get_device()
        camera_name = camera_device.get_info(rs.camera_info.name)
        selected_serial = camera_device.get_info(rs.camera_info.serial_number)
        firmware = camera_device.get_info(rs.camera_info.firmware_version)
        self.get_logger().info(
            'RealSense started: {0}, serial={1}, firmware={2}'.format(
                camera_name, selected_serial, firmware))

        self.frame_count = 0
        self.last_masks_by_id = {}
        self.target_history_id = None
        self.target_history = []
        self.confidence_by_id = {}
        self.track_session = uuid.uuid4().hex
        self.apple_track_frames = deque(maxlen=64)
        self.current_tracks = {}
        self.last_process_started = None
        self.timer = self.create_timer(timer_period, self.process_frame)

        if self.show_image:
            cv2.namedWindow('Apple detector', cv2.WINDOW_NORMAL)

        self.get_logger().info(
            'Apple detector started; publishing on {0}'.format(
                publish_topic))
        if self.publish_target_point:
            self.get_logger().info(
                'Publishing picker target point on {0}'.format(
                    target_point_topic))

    def _on_parameters_set(self, parameters):
        for parameter in parameters:
            if parameter.name != 'confidence_threshold':
                continue
            try:
                confidence = float(parameter.value)
            except (TypeError, ValueError):
                return SetParametersResult(
                    successful=False,
                    reason='confidence_threshold must be a number')
            if not 0.0 <= confidence <= 1.0:
                return SetParametersResult(
                    successful=False,
                    reason='confidence_threshold must be in [0, 1]')
            self.confidence = confidence
        return SetParametersResult(successful=True)

    def _on_aligned_depth(self, depth_frame):
        """Extension point for consumers of each aligned depth frame."""

    def _next_frames(self):
        return self.pipeline.poll_for_frames()

    def _frame_stamp(self):
        return self.get_clock().now().to_msg()

    def process_frame(self):
        self.last_process_started = time.monotonic()

        frames = self._next_frames()
        if not frames:
            return
        source_stamp = self._frame_stamp()

        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame:
            return

        self._on_aligned_depth(depth_frame)
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        color_intrinsics = (
            color_frame.profile.as_video_stream_profile().intrinsics)

        results = self.yolo_model.track(
            color_image,
            conf=self.confidence,
            device=self.device,
            persist=True,
            tracker='bytetrack.yaml',
            verbose=False)

        detections = self._extract_detections(results)
        masks = self._get_masks(color_image, detections)
        message = ApplePositionArray()

        message.header.stamp = source_stamp
        message.header.frame_id = self.camera_frame

        display_image = color_image.copy()
        current_confidence_by_id = {}
        observed = []

        for detection in detections:
            track_id = detection['id']
            if track_id < 0:
                continue
            x1, y1, x2, y2 = detection['box']
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            depth = self._get_depth(
                depth_frame,
                depth_image,
                center_x,
                center_y,
                masks.get(track_id))
            if depth <= 0.0:
                continue

            detection['point'] = rs.rs2_deproject_pixel_to_point(
                color_intrinsics, [center_x, center_y], depth)
            observed.append(detection)

        self._assign_display_ids(observed)
        for detection in observed:
            display_id = detection['display_id']
            point = detection['point']
            apple = ApplePosition()
            apple.id = int(display_id)
            apple.confidence = float(detection['confidence'])
            apple.x = float(point[0])
            apple.y = float(point[1])
            apple.z = float(point[2])
            message.apples.append(apple)
            current_confidence_by_id[display_id] = float(
                detection['confidence'])

            x1, y1, x2, y2 = detection['box']
            self._draw_detection(display_image, detection, apple, int((x1+x2)/2), int((y1+y2)/2))

        self.confidence_by_id = current_confidence_by_id
        stamp_ns = source_stamp.sec * 10**9 + source_stamp.nanosec
        self.apple_track_frames.append(dict(stamp_ns=stamp_ns, tracks=self.current_tracks))
        try:
            write_message(APPLE_TRACKS, dict(frames=list(self.apple_track_frames)))
        except OSError as exc:
            self.get_logger().warning(f'Apple track identities could not be saved: {exc}', throttle_duration_sec=3.)

        # An empty array is also published. The receiver can then distinguish
        # "no apples in this frame" from "the detector stopped publishing".
        self.publisher.publish(message)
        now = time.monotonic()
        if now - self.last_cloud_publish >= self.cloud_publish_period:
            self._publish_cloud_pair(depth_image, depth_frame, color_intrinsics,
                                     message.header, observed, masks, message.apples)
            self.last_cloud_publish = now
        self._publish_target_point(message)
        self._publish_annotated_image(display_image, message.header)

        if self.show_image:
            cv2.imshow('Apple detector', display_image)
            cv2.waitKey(1)

        self.frame_count += 1

    @staticmethod
    def _extract_detections(results):
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = [
                    int(value) for value in box.xyxy[0].tolist()]
                track_id = (
                    int(box.id[0].item()) if box.id is not None else -1)
                detections.append({
                    'id': track_id,
                    'confidence': float(box.conf[0].item()),
                    'box': [x1, y1, x2, y2],
                })
        return detections

    def _assign_display_ids(self, detections):
        deferred = set(read_message(TARGET).get('deferred_tracks', []))
        for detection in detections:
            detection['track'] = f"{self.track_session}:{detection['id']}"
        detections.sort(key=lambda detection: (detection['track'] in deferred, detection['id']))
        self.current_tracks = {}
        for number, detection in enumerate(detections, 1):
            detection['display_id'] = number
            self.current_tracks[str(number)] = detection['track']

    def _reset_ids_cb(self, _message):
        self.track_session = uuid.uuid4().hex
        self.current_tracks = {}
        self.apple_track_frames.clear()
        write_message(APPLE_TRACKS, dict(frames=[]))
        self.last_masks_by_id.clear()
        self._reset_target_history()
        self.get_logger().info('Apple track session reset')

    def _get_masks(self, color_image, detections):
        if not self.enable_sam or not detections:
            return {}

        if self.frame_count % self.sam_every_n_frames != 0:
            return {
                detection['id']: self.last_masks_by_id[detection['id']]
                for detection in detections
                if detection['id'] in self.last_masks_by_id
            }

        boxes = [detection['box'] for detection in detections]
        results = self.sam_model(
            color_image,
            bboxes=boxes,
            device=self.device,
            verbose=False)
        if not results or results[0].masks is None:
            return {}

        masks = {}
        mask_data = results[0].masks.data.cpu().numpy()
        for detection, raw_mask in zip(detections, mask_data):
            track_id = detection['id']
            if track_id < 0:
                continue
            mask = cv2.resize(
                raw_mask.astype(np.uint8),
                (color_image.shape[1], color_image.shape[0]),
                interpolation=cv2.INTER_NEAREST).astype(bool)
            masks[track_id] = mask
            self.last_masks_by_id[track_id] = mask
        return masks

    def _get_depth(
            self, depth_frame, depth_image, center_x, center_y, mask):
        if mask is not None:
            values = depth_image[mask]
            values = values[values > 0]
            if values.size:
                return float(np.median(values) * depth_frame.get_units())

        radius = self.depth_window_radius
        height, width = depth_image.shape
        x1 = max(0, center_x - radius)
        x2 = min(width, center_x + radius + 1)
        y1 = max(0, center_y - radius)
        y2 = min(height, center_y + radius + 1)
        values = depth_image[y1:y2, x1:x2]
        values = values[values > 0]
        if values.size:
            return float(np.median(values) * depth_frame.get_units())
        return float(depth_frame.get_distance(center_x, center_y))

    @staticmethod
    def _draw_detection(image, detection, apple, center_x, center_y):
        x1, y1, x2, y2 = detection['box']
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = (
            'ID {0} {1:.2f} X:{2:.3f} Y:{3:.3f} Z:{4:.3f}m'.format(
                apple.id,
                detection['confidence'],
                apple.x,
                apple.y,
                apple.z))
        cv2.putText(
            image,
            text,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2)
        cv2.circle(image, (center_x, center_y), 4, (255, 0, 0), -1)

    def _publish_annotated_image(self, image, header):
        success, encoded = cv2.imencode(
            '.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not success:
            self.get_logger().warning('Failed to encode annotated camera frame')
            return
        message = CompressedImage()
        message.header = header
        message.format = 'jpeg'
        message.data = encoded.tobytes()
        self.annotated_image_publisher.publish(message)

    def _publish_cloud_pair(self, depth_image, depth_frame, intrinsics, header, detections, masks, apples):
        selected = self.target_apple_id
        self._publish_target_cloud(depth_image, depth_frame, intrinsics, header, detections, masks, selected_id=selected)
        self._publish_obstacle_cloud(depth_image, depth_frame, intrinsics, header, detections, masks, apples, selected_id=selected)

    def _publish_target_cloud(
            self, depth_image, depth_frame, intrinsics, header,
            detections, masks, *, selected_id=None):
        target_id = self.target_apple_id if selected_id is None else selected_id
        self.latest_target_sphere = None
        target = None
        if target_id >= 0:
            target = next(
                (item for item in detections
                 if item.get('display_id') == target_id),
                None,
            )
        elif detections:
            target = detections[0]
        if target is None:
            return
        mask = masks.get(target['id'])
        if mask is not None and self.target_mask_erode_px > 0:
            size = self.target_mask_erode_px * 2 + 1
            mask = cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
        x1, y1, x2, y2 = target['box']
        stride = self.target_cloud_stride
        points = []
        units = depth_frame.get_units()
        height, width = depth_image.shape
        for v in range(max(0, y1), min(height, y2 + 1), stride):
            for u in range(max(0, x1), min(width, x2 + 1), stride):
                if mask is not None and not mask[v, u]:
                    continue
                depth = float(depth_image[v, u]) * units
                if 0.15 < depth < 1.20:
                    points.append(rs.rs2_deproject_pixel_to_point(
                        intrinsics, [u, v], depth))
        fitted = self._fit_sphere(points)
        if fitted is not None:
            center, radius = fitted
            self.latest_target_sphere = (center, radius)
            points = self._sphere_surface(center, radius)
        cloud = self._pick_point_cloud(header, points, target.get('display_id', -1))
        self.target_cloud_publisher.publish(cloud)
        if time.monotonic() - self.last_target_cloud_log >= 2.0:
            self.get_logger().info(
                'Target cloud quality: mask_pixels={}, valid_points={}, published_points={}'.format(
                    int(mask.sum()) if mask is not None else -1,
                    len(points), cloud.width
                )
            )
        now = time.monotonic()
        if now - self.last_target_cloud_log >= 2.0:
            self.get_logger().info(
                'Target cloud published: id={}, valid_points={}, frame={}'.format(
                    target.get('display_id', target['id']), len(points), header.frame_id
                )
            )
            self.last_target_cloud_log = now

    def _publish_obstacle_cloud(
            self, depth_image, depth_frame, intrinsics, header,
            detections, masks, apples, *, selected_id=None):
        if not apples:
            return
        selected = self.target_apple_id if selected_id is None else selected_id
        target_id = selected if selected >= 0 else int(apples[0].id)
        target_apple = next(
            (apple for apple in apples if int(apple.id) == target_id), None
        )
        if target_apple is None:
            return
        target = np.array([target_apple.x, target_apple.y, target_apple.z], dtype=np.float32)
        target_radius = float(self.get_parameter('apple_radius_m').value)
        if self.latest_target_sphere is not None:
            target = np.asarray(self.latest_target_sphere[0], dtype=np.float32)
            target_radius = float(self.latest_target_sphere[1])
        detection = next(
            (item for item in detections if item.get('display_id') == target_id), None
        )
        if detection is None:
            return
        mask = masks.get(detection['id'])
        stride = self.obstacle_cloud_stride
        units = depth_frame.get_units()
        depths = depth_image[::stride, ::stride].astype(np.float64) * units
        eligible = (depths > 0.15) & (depths < 1.20)
        if mask is not None:
            eligible &= ~np.asarray(mask[::stride, ::stride], dtype=bool)
        # SDK deprojection preserves Z. Its distance from the target's Z is
        # a lower bound on the 3D distance. Pad only this early filter for
        # float32 rounding and keep the original SDK and full distance check.
        depth_margin = 4 * np.finfo(np.float32).eps
        eligible &= np.abs(depths - float(target[2])) <= self.obstacle_region_radius_m + depth_margin
        points = np.asarray([
            rs.rs2_deproject_pixel_to_point(intrinsics, [int(column) * stride, int(row) * stride],
                                           float(depths[row, column]))
            for row, column in zip(*np.nonzero(eligible))
        ], dtype=np.float32).reshape(-1, 3)
        offsets = points - target
        distances = np.linalg.norm(offsets, axis=1).astype(np.float64)
        inner = target_radius + self.target_volume_margin_m
        outer = self.obstacle_region_radius_m
        # Retain the scalar norm at the strict classification boundaries.
        near_boundary = (np.abs(distances - inner) <= depth_margin) | (np.abs(distances - outer) <= depth_margin)
        for index in np.flatnonzero(near_boundary):
            distances[index] = float(np.linalg.norm(offsets[index]))
        points = self._voxel_filter(points[(distances <= outer) & (distances > inner)], 0.008)
        if len(points) < 3:
            return
        self.obstacle_cloud_publisher.publish(self._pick_point_cloud(header, points, target_id))

    @staticmethod
    def _pick_point_cloud(header, points, target_id):
        """Keep XYZ in the camera frame and tag both legacy clouds with the selected apple."""
        values = np.empty(len(points), dtype=[('xyz', '<f4', 3), ('target_id', '<i4')])
        values['xyz'] = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        values['target_id'] = target_id
        cloud = PointCloud2()
        cloud.header = header
        cloud.height = 1
        cloud.width = len(points)
        cloud.point_step = values.dtype.itemsize
        cloud.row_step = cloud.point_step * cloud.width
        cloud.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='target_id', offset=12, datatype=PointField.INT32, count=1),
        ]
        cloud.data = values.tobytes()
        return cloud

    @staticmethod
    def _fit_sphere(points):
        if len(points) < 8:
            return None
        values = np.asarray(points, dtype=np.float64)
        values = values[np.isfinite(values).all(axis=1)]
        if len(values) < 8:
            return None
        matrix = np.column_stack((2.0 * values, np.ones(len(values))))
        rhs = np.sum(values * values, axis=1)
        solution, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
        if rank < 4:
            return None
        center = solution[:3]
        radius_sq = solution[3] + float(np.dot(center, center))
        radius = math.sqrt(radius_sq) if radius_sq > 0.0 else 0.0
        if not 0.015 <= radius <= 0.08:
            return None
        return center.astype(np.float32), radius

    @staticmethod
    def _sphere_surface(center, radius):
        points = []
        for latitude in np.linspace(-math.pi / 2.0, math.pi / 2.0, 16):
            cos_lat = math.cos(latitude)
            for longitude in np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False):
                points.append((
                    float(center[0] + radius * cos_lat * math.cos(longitude)),
                    float(center[1] + radius * cos_lat * math.sin(longitude)),
                    float(center[2] + radius * math.sin(latitude)),
                ))
        return points

    @staticmethod
    def _voxel_filter(points, voxel_size):
        voxels = {}
        for point in points:
            key = tuple(int(math.floor(float(value) / voxel_size)) for value in point)
            voxels.setdefault(key, []).append(point)
        return [
            np.mean(np.asarray(values, dtype=np.float32), axis=0).tolist()
            for values in voxels.values()
            if len(values) >= 2
        ]



    def _publish_target_point(self, message):

        if not self.publish_target_point or not message.apples:
            self._reset_target_history()
            return



        target = self._select_target_apple(message.apples)

        if target is None:
            self._reset_target_history()
            return

        surface = np.array([target.x, target.y, target.z], dtype=np.float64)
        distance = float(np.linalg.norm(surface))
        if (
                not np.isfinite(distance)
                or distance < self.target_min_distance_m
                or distance > self.target_max_distance_m):
            self._reset_target_history()
            return

        # RealSense measures the visible apple surface.  Approximate the fruit
        # as a sphere and move one radius farther along the camera ray so the
        # published target represents the sphere center.
        center = surface * ((distance + self.apple_radius_m) / distance)

        track = self.current_tracks.get(str(target.id))
        if self.target_history_id != track:
            self.target_history_id = track
            self.target_history = []
        self.target_history.append(center)
        self.target_history = self.target_history[-self.target_stability_frames:]
        if len(self.target_history) < self.target_stability_frames:
            return

        samples = np.stack(self.target_history)
        stable_center = samples.mean(axis=0)
        jitter = np.linalg.norm(samples - stable_center, axis=1)
        if self.target_max_jitter_m > 0.0 and float(jitter.max()) > self.target_max_jitter_m:
            return

        point = PointStamped()
        point.header = message.header
        point.point.x = float(stable_center[0])
        point.point.y = float(stable_center[1])
        point.point.z = float(stable_center[2])
        self.target_point_publisher.publish(point)

        target_info = {
            'id': int(target.id),
            'track': track,
            'confidence': float(
                self.confidence_by_id.get(target.id, 0.0)),
            'camera_xyz_m': [float(value) for value in stable_center],
        }
        self.target_info_publisher.publish(
            String(data=json.dumps(target_info, separators=(',', ':'))))

    def _reset_target_history(self):
        self.target_history_id = None
        self.target_history = []



    def _select_target_apple(self, apples):

        if self.target_apple_id >= 0:

            for apple in apples:

                if apple.id == self.target_apple_id:

                    return apple

            return None



        # -1 means that the operator has not confirmed a target.  Never fall
        # back to an automatic nearest/highest-confidence choice.
        return None

    def _select_target_cb(self, message):
        self.target_apple_id = int(message.data)
        self._reset_target_history()
        self.get_logger().info('Selected apple ID set to {}'.format(self.target_apple_id))



    def destroy_node(self):
        if getattr(self, 'pipeline_started', False):
            self.pipeline.stop()
            self.pipeline_started = False
        if getattr(self, 'show_image', False):
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = AppleDetectorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        if node is not None:
            node.get_logger().fatal(str(exc))
        else:
            print('Failed to start apple_detector: {0}'.format(exc))
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
