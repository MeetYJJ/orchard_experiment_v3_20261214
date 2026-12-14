"""Local transport for the same stamped transforms and joints published on ROS."""
from collections import deque
import math
import os

from geometry_msgs.msg import TransformStamped
from rclpy.time import Time
from tf2_ros import Buffer

if __package__:
    from .grasp_playback_request import RUNTIME, read_message, write_message
else:
    from grasp_playback_request import RUNTIME, read_message, write_message


SESSION_ENV = 'ORCHARD_ARM_FEEDBACK_SESSION'
JOINT_NAMES = tuple(f'joint{i}' for i in range(1, 7))
ARM_HISTORY = RUNTIME / 'arm_tf_history.json'
HAND_EYE = RUNTIME / 'hand_eye_tf.json'
SECOND_NS = 10**9


def transform_record(transform):
    translation, rotation = transform.transform.translation, transform.transform.rotation
    stamp = transform.header.stamp
    return dict(stamp_ns=stamp.sec * SECOND_NS + stamp.nanosec, parent=transform.header.frame_id,
                child=transform.child_frame_id, translation=[translation.x, translation.y, translation.z],
                rotation=[rotation.x, rotation.y, rotation.z, rotation.w])


class ArmFeedbackWriter:
    def __init__(self):
        self.session = os.environ.get(SESSION_ENV)
        self.samples = deque(maxlen=40)

    def publish(self, transform, joints=None):
        if not self.session:
            return
        record = transform_record(transform)
        validate_transform(record)
        if joints is None:
            write_message(HAND_EYE, dict(session=self.session, transform=record))
            return
        positions = list(joints.position)
        if tuple(joints.name) != JOINT_NAMES or not valid_vector(positions, len(JOINT_NAMES)):
            raise ValueError('Invalid six-axis feedback')
        record['positions_rad'] = positions
        if self.samples and record['stamp_ns'] <= self.samples[-1]['stamp_ns']:
            self.samples.clear()
        self.samples.append(record)
        write_message(ARM_HISTORY, dict(session=self.session, samples=list(self.samples)))


def valid_vector(value, size):
    return (isinstance(value, list) and len(value) == size
            and all(type(item) in (int, float) and math.isfinite(item) for item in value))


def validate_transform(record):
    stamp = record.get('stamp_ns')
    parent, child = record.get('parent'), record.get('child')
    xyz, quat = record.get('translation'), record.get('rotation')
    if (type(stamp) is not int or stamp <= 0 or not isinstance(parent, str) or not parent
            or not isinstance(child, str) or not child or parent == child
            or not valid_vector(xyz, 3) or not valid_vector(quat, 4)
            or not math.isclose(sum(value * value for value in quat), 1., abs_tol=.001)):
        raise ValueError('Invalid local arm transform')


def decode_transform(record):
    validate_transform(record)
    result = TransformStamped()
    result.header.stamp = Time(nanoseconds=record['stamp_ns']).to_msg()
    result.header.frame_id = record['parent']
    result.child_frame_id = record['child']
    result.transform.translation.x, result.transform.translation.y, result.transform.translation.z = record['translation']
    (result.transform.rotation.x, result.transform.rotation.y,
     result.transform.rotation.z, result.transform.rotation.w) = record['rotation']
    return result


class LocalArmFeedback:
    """Keep local evidence separate from the DDS TF buffer."""
    def __init__(self):
        self._identity = None
        self._buffer = None
        self._samples = []
        self._calibration_stamp = 0

    def _reload(self):
        def identity(path):
            stat = path.stat()
            return stat.st_ino, stat.st_mtime_ns, stat.st_size

        files = (identity(ARM_HISTORY), identity(HAND_EYE))
        if files == self._identity:
            return
        arm, hand_eye = read_message(ARM_HISTORY), read_message(HAND_EYE)
        if not arm.get('session') or hand_eye.get('session') != arm['session']:
            raise ValueError('Local hand-eye and arm feedback sessions differ')
        samples = arm['samples']
        if not isinstance(samples, list) or not 1 <= len(samples) <= 40:
            raise ValueError('Invalid local arm history')
        calibration = hand_eye['transform']
        buffer = Buffer()
        buffer.set_transform_static(decode_transform(calibration), 'local_hand_eye')
        previous = 0
        for record in samples:
            transform = decode_transform(record)
            stamp = record['stamp_ns']
            if stamp <= previous or not valid_vector(record.get('positions_rad'), 6):
                raise ValueError('Local joint feedback timestamps or positions are invalid')
            previous = stamp
            buffer.set_transform(transform, 'local_arm_feedback')
        self._identity, self._buffer, self._samples = files, buffer, samples
        self._calibration_stamp = calibration['stamp_ns']

    def refresh(self, now_ros_ns, now_monotonic):
        try:
            self._reload()
        except (OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError):
            self._identity, self._buffer, self._samples = None, None, []
            return ()
        latest = self._samples[-1]['stamp_ns']
        if latest < self._calibration_stamp or not 0 <= now_ros_ns - latest <= SECOND_NS:
            return ()
        return tuple(dict(joint_names=list(JOINT_NAMES), positions_rad=row['positions_rad'], stamp_ns=row['stamp_ns'],
                          received_monotonic=now_monotonic - (now_ros_ns - row['stamp_ns']) / SECOND_NS)
                     for row in self._samples)

    def lookup(self, frame, stamp):
        if self._buffer is None or stamp.nanoseconds < self._calibration_stamp:
            raise ValueError('No local calibration valid at this camera stamp')
        return self._buffer.lookup_transform('base_link', frame, stamp)
