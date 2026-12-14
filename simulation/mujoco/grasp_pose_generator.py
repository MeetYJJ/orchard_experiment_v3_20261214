"""Geometry-only grasp candidates in the MuJoCo world frame."""
from dataclasses import dataclass

import mujoco
import numpy as np
from moveit.planning_model import TCP


@dataclass(frozen=True)
class GripperBox:
    name: str
    center_tcp: np.ndarray
    rotation_tcp: np.ndarray
    half_size_m: np.ndarray


@dataclass(frozen=True)
class GripperGeometry:
    face_centers_tcp: np.ndarray
    fingertip_centers_tcp: np.ndarray
    finger_lengths_m: np.ndarray
    opening_tcp: np.ndarray
    transverse_tcp: np.ndarray
    approach_tcp: np.ndarray
    boxes: tuple[GripperBox, ...]

    @property
    def midpoint_tcp(self):
        return self.face_centers_tcp.mean(axis=0)

    @property
    def fingertip_midpoint_tcp(self):
        return self.fingertip_centers_tcp.mean(axis=0)

    @property
    def basis_tcp(self):
        return np.column_stack((self.opening_tcp, self.transverse_tcp, self.approach_tcp))


@dataclass(frozen=True)
class GraspPose:
    id: int
    tcp_world_m: np.ndarray
    quaternion_wxyz: np.ndarray
    rotation_world_from_tcp: np.ndarray
    approach_direction_world: np.ndarray
    feed_direction_world: np.ndarray
    tilt_deg: float
    azimuth_deg: int
    roll_deg: int
    face_centers_world_m: np.ndarray
    midpoint_world_m: np.ndarray
    midpoint_error_m: float
    fingertip_centers_world_m: np.ndarray
    fingertip_midpoint_world_m: np.ndarray
    fingertip_alignment_error_m: float
    fingertip_depth_m: float


@dataclass(frozen=True)
class Generation:
    candidates: tuple[GraspPose, ...]
    apple_center_world_m: np.ndarray
    apple_radius_m: float
    visible_center_world_m: np.ndarray | None
    visible_inliers: int
    initial_direction_world: np.ndarray
    fallback_reason: str | None


def _unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-10:
        raise ValueError('Degenerate geometry direction')
    return vector / norm


def read_gripper_geometry(model, data):
    """Read inner faces, distal faces and visual boxes from the current MuJoCo geometry."""
    tcp = data.site(TCP)
    world_to_tcp = tcp.xmat.reshape(3, 3).T
    left, right = (data.geom('finger_' + side + '_geom_collision') for side in ('left', 'right'))
    faces = []
    normals = []
    for finger, other in ((left, right), (right, left)):
        if model.geom_type[finger.id] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError('Finger contact geometry must be a model box')
        axes = finger.xmat.reshape(3, 3)
        local_to_other = axes.T @ _unit(other.xpos - finger.xpos)
        axis = int(np.argmax(np.abs(local_to_other)))
        normal = axes[:, axis] * np.sign(local_to_other[axis])
        normals.append(normal)
        faces.append(finger.xpos + normal * model.geom_size[finger.id, axis])
    sliders = [model.joint('finger_' + side + '_joint').id for side in ('left', 'right')]
    left_axis, right_axis = (_unit(data.xaxis[joint]) for joint in sliders)
    opening = _unit(left.xpos - right.xpos)
    if (any(model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_SLIDE for joint in sliders)
            or left_axis @ right_axis > -.999 or abs(opening @ left_axis) < .999
            or normals[0] @ opening > -.999 or normals[1] @ opening < .999):
        raise ValueError('Finger contact faces do not agree with the opposed slide axis')

    palm = data.geom('gripper_body_collision')
    palm_to_fingers = np.mean(faces, axis=0) - palm.xpos
    approach = _unit(palm_to_fingers - (palm_to_fingers @ opening) * opening)
    transverse = np.cross(approach, opening)
    tips, lengths = [], []
    for finger in (left, right):
        axes = finger.xmat.reshape(3, 3)
        local_feed = axes.T @ approach
        axis = int(np.argmax(np.abs(local_feed)))
        if not np.isclose(abs(local_feed[axis]), 1., atol=1e-6, rtol=0):
            raise ValueError('Finger distal face is not perpendicular to the approach axis')
        half_length = model.geom_size[finger.id, axis]
        tips.append(finger.xpos + axes[:, axis] * np.copysign(half_length, local_feed[axis]))
        lengths.append(2 * half_length)
    tips = np.asarray(tips)
    if abs((tips[0] - tips[1]) @ approach) > 1e-6:
        raise ValueError('Finger distal faces do not share one depth plane')
    if np.linalg.norm(tips.mean(axis=0) - tcp.xpos) > 1e-6:
        raise ValueError('Distal midpoint differs from the fixed TCP. Check symmetric jaw positions and model geometry.')

    boxes = []
    for name in ('gripper_body', 'gripper_transmission', 'finger_left_geom', 'finger_right_geom'):
        visual = data.geom(name)
        if model.geom_type[visual.id] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError('Unsupported gripper visual geometry: ' + name)
        boxes.append(GripperBox(name, world_to_tcp @ (visual.xpos - tcp.xpos),
                               world_to_tcp @ visual.xmat.reshape(3, 3),
                               model.geom_size[visual.id].copy()))
    return GripperGeometry((np.asarray(faces) - tcp.xpos) @ world_to_tcp.T,
                           (tips - tcp.xpos) @ world_to_tcp.T, np.asarray(lengths),
                           world_to_tcp @ opening, world_to_tcp @ transverse,
                           world_to_tcp @ approach, tuple(boxes))


def generate_grasp_poses(apple_center, visible_points, apple_radius, gripper, camera_origin=None, *, reduced=False):
    """Sample a camera-side cone and TCP roll using the measured gripper axes."""
    center = np.asarray(apple_center, dtype=float)
    radius = float(apple_radius)
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError('Apple center or radius is invalid')
    visible = np.asarray(visible_points, dtype=float).reshape(-1, 3)
    visible = visible[np.isfinite(visible).all(axis=1)]
    radial_error = np.abs(np.linalg.norm(visible - center, axis=1) - radius)
    inliers = visible[radial_error <= max(.003, .25 * radius)]
    visible_center = np.median(inliers, axis=0) if len(inliers) else None
    camera = np.asarray(camera_origin, dtype=float)
    camera_vector = camera - center if camera.shape == (3,) and np.isfinite(camera).all() else None
    if camera_vector is not None and np.linalg.norm(camera_vector) < 1e-8:
        camera_vector = None

    fallback = None
    if len(inliers) < 8:
        fallback = 'fewer than 8 valid visible surface points'
    else:
        visible_vector = visible_center - center
        if np.linalg.norm(visible_vector) < max(.001, .05 * radius):
            fallback = 'visible surface center is too close to the apple center'
        elif camera_vector is not None and visible_vector @ camera_vector <= 0:
            fallback = 'visible surface estimate points away from the camera'
    if fallback and camera_vector is None:
        raise ValueError(f'No reliable approach direction: {fallback}; camera position unavailable')
    outward = _unit(camera_vector if fallback else visible_vector)

    reference = np.eye(3)[np.argmin(np.abs(outward))]
    u = _unit(reference - (reference @ outward) * outward)
    v = np.cross(outward, u)
    candidates = []
    if np.linalg.norm(gripper.fingertip_midpoint_tcp) > 1e-6:
        raise ValueError('Grasp geometry must be expressed at the distal fingertip midpoint')
    direction_index = 0
    for ring, tilt in enumerate((0., 22.5, 45.)):
        theta = np.radians(tilt)
        for azimuth in ((0,) if tilt == 0 else range(0, 360, 45)):
            phi = np.radians(azimuth)
            direction = _unit(np.cos(theta) * outward + np.sin(theta) * (np.cos(phi) * u + np.sin(phi) * v))
            # The sampling vector points from the fruit to the visible side.
            # The physical palm-to-fingertips axis points toward the fruit.
            feed = -direction
            opening = _unit(u - (u @ feed) * feed)
            transverse = np.cross(feed, opening)
            rolls = range(0, 360, 45)
            if reduced and ring:
                # Interleave the roll grids across azimuths and rings.
                phase = (azimuth // 45 + ring - 1) % 2
                rolls = range(phase * 45, 360, 90)
            for roll in rolls:
                angle = np.radians(roll)
                roll_opening = np.cos(angle) * opening + np.sin(angle) * transverse
                basis = np.column_stack((roll_opening, np.cross(feed, roll_opening), feed))
                rotation = basis @ gripper.basis_tcp.T
                tcp = center.copy()
                quaternion = np.empty(4)
                mujoco.mju_mat2Quat(quaternion, rotation.ravel())
                faces = np.empty((2, 3))
                for position, face in zip(faces, gripper.face_centers_tcp):
                    mujoco.mju_rotVecQuat(position, face, quaternion)
                faces += tcp
                midpoint = faces.mean(axis=0)
                error = float(np.linalg.norm(midpoint - center))
                tips = gripper.fingertip_centers_tcp @ rotation.T + tcp
                tip_midpoint = tips.mean(axis=0)
                tip_error = float(np.linalg.norm(tip_midpoint - center))
                tip_depth = radius + float((tip_midpoint - center) @ feed)
                if tip_error >= .002:
                    raise ValueError(f'Candidate fingertip alignment error exceeds 2 mm: {tip_error * 1000:.3f}')
                # Keep the same IDs in both grids for plans and playback.
                candidate_id = direction_index * 8 + roll // 45
                candidates.append(GraspPose(candidate_id, tcp, quaternion, rotation,
                                           direction, feed, tilt, azimuth, roll, faces, midpoint, error,
                                           tips, tip_midpoint, tip_error, tip_depth))
            direction_index += 1
    return Generation(tuple(candidates), center.copy(), radius, visible_center, len(inliers), outward, fallback)
