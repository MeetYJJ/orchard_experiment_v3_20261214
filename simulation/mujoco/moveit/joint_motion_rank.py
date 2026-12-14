"""Estimate arm joint travel without contacting the robot controller."""

import mujoco
import numpy as np

from moveit.planning_model import ARM_JOINTS, ORIENTATION_TOLERANCE_RAD, POSITION_TOLERANCE_M


def _solve_pose(model, data, site, addresses, dofs, limits, seed, position, quaternion, tolerance_scale):
    q = np.clip(seed, *limits)
    jacp = np.empty((3, model.nv))
    jacr = np.empty_like(jacp)
    actual_quat = np.empty(4)
    rotation_error = np.empty(3)
    damping = .01 ** 2 * np.eye(6)
    rotation_scale_m = .15
    for _ in range(50):
        data.qpos[addresses] = q
        mujoco.mj_kinematics(model, data)
        rotation = site.xmat.reshape(3, 3)
        mujoco.mju_mat2Quat(actual_quat, site.xmat)
        mujoco.mju_subQuat(rotation_error, quaternion, actual_quat)
        translation_error = position - site.xpos
        if (np.linalg.norm(translation_error) <= tolerance_scale * POSITION_TOLERANCE_M
                and np.linalg.norm(rotation_error) <= tolerance_scale * ORIENTATION_TOLERANCE_RAD):
            return q
        mujoco.mj_comPos(model, data)
        mujoco.mj_jacSite(model, data, jacp, jacr, site.id)
        jacobian = np.vstack((jacp[:, dofs], rotation_scale_m * jacr[:, dofs]))
        error = np.r_[translation_error, rotation_scale_m * (rotation @ rotation_error)]
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, error)
        updated = np.clip(q + delta / max(1., np.max(np.abs(delta)) / .25), *limits)
        if np.max(np.abs(updated - q)) < 1e-7:
            break
        q = updated
    return None


def _choose_joint6_turn(q, reference, joint6_limits):
    options = q[-1] + 2 * np.pi * np.arange(-2, 3)
    options = options[(options >= joint6_limits[0]) & (options <= joint6_limits[1])]
    q[-1] = options[np.argmin(np.abs(options - reference[-1]))]


def _travel_cost(estimate, prefer_wrist):
    if estimate is None:
        return (np.inf, np.inf)
    total = estimate['joint_travel_deg']
    if prefer_wrist:
        return (estimate['joint_travel_by_axis_deg'][-1], total)
    return (total,)


def rank_by_joint_travel(model, start, targets, controller_tcp=None, *, prefer_wrist=False):
    """Rank screened TCP poses using model IK for pregrasp and grasp."""
    data = mujoco.MjData(model)
    joints = [model.joint(name).id for name in ARM_JOINTS]
    addresses, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    limits = model.jnt_range[joints].T
    start = np.asarray(start, dtype=float)
    site = data.site('gripper_fingertip_midpoint' if controller_tcp is None else 'robot_end')
    if controller_tcp is not None:
        mount = np.asarray(controller_tcp, dtype=float)
        if (mount.shape != (7,) or not np.isfinite(mount).all()
                or abs(np.linalg.norm(mount[3:]) - 1.) > .001):
            raise ValueError('Invalid controller TCP calibration for joint ranking')
        mount_inverse = mount[3:] * [1., -1., -1., -1.] / np.linalg.norm(mount[3:])
    # Same starting pose plus two wrist-biased seeds. They explore alternatives
    # while keeping the work bounded independently of the robot controller.
    seeds = start + np.radians([[0, 0, 0, 0, 0, 0], [0, 0, 0, -90, 0, 90], [0, 0, 0, 90, 0, -90]])
    tolerance_scale = .25 if prefer_wrist else 1.
    ranked = []
    for goal, pregrasp, grasp in targets:
        quaternion = np.asarray(goal['quaternion_wxyz'], dtype=float)
        if controller_tcp is not None:
            flange_quat = np.empty(4)
            offset = np.empty(3)
            mujoco.mju_mulQuat(flange_quat, quaternion, mount_inverse)
            mujoco.mju_rotVecQuat(offset, mount[:3], flange_quat)
            pregrasp, grasp, quaternion = pregrasp - offset, grasp - offset, flange_quat
        best = None
        for seed in seeds:
            q_pre = _solve_pose(model, data, site, addresses, dofs, limits, seed,
                                pregrasp, quaternion, tolerance_scale)
            if q_pre is None:
                continue
            _choose_joint6_turn(q_pre, start, limits[:, -1])
            q_grasp = _solve_pose(model, data, site, addresses, dofs, limits, q_pre,
                                  grasp, quaternion, tolerance_scale)
            if q_grasp is None:
                continue
            _choose_joint6_turn(q_grasp, q_pre, limits[:, -1])
            travel = np.degrees(np.abs(q_pre - start) + np.abs(q_grasp - q_pre))
            estimate = dict(joint_travel_deg=float(travel.sum()), joint_travel_by_axis_deg=travel.tolist(),
                            pregrasp_joint_deg=np.degrees(q_pre).tolist(), grasp_joint_deg=np.degrees(q_grasp).tolist())
            if _travel_cost(estimate, prefer_wrist) < _travel_cost(best, prefer_wrist):
                best = estimate
        ranked.append(dict(goal, joint_travel_estimate=best))
    # Python's stable sort retains the existing clearance order for ties and
    # for unscored candidates.
    return sorted(ranked, key=lambda goal: _travel_cost(goal['joint_travel_estimate'], prefer_wrist))
