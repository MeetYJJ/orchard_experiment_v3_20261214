"""Force-limited closure and physical carry for one audited MuJoCo arm path."""

from dataclasses import asdict

from collision_checker import POINT_CLOUD_PENETRATION_TOLERANCE_M
import mujoco
import numpy as np
from moveit.planning_model import TCP


FINGER_SPEED_M_S = .006
CONTACT_SETTLE_S = .30
MIN_GRIP_FORCE_N = 4.
CONTACT_LOSS_S = .20
CLOSE_TIMEOUT_S = 7.
HOLD_S = .5
MAX_HOLD_SLIP_M = .015
MIN_CARRIED_TRAVEL_M = .01
PAD_EDGE_TOLERANCE_M = .001
MAX_PAD_PENETRATION_M = .0015
MIN_PAD_NORMAL_ALIGNMENT = .94


class GraspPlaybackCycle:
    def __init__(self, player, jaw_start):
        match = next((row for row in player.plan.report.get('attempts', [])
                      if row.get('candidate_id') == player.plan.candidate_id and row.get('pregrasp_end_time_s') is not None), None)
        self.pregrasp_end = (match['pregrasp_end_time_s'] * player.plan.timing['time_scale'] if match else None)
        self.phase = 'PRE_GRASP' if self.pregrasp_end is not None else 'APPROACH'
        self.phase_start = 0.
        self.command = jaw_start.copy()
        self.actuators = [player.model.actuator(f'finger_{side}_position').id for side in ('left', 'right')]
        self.minimum = player.model.actuator_ctrlrange[self.actuators, 0]
        self.apple_geom = player.model.geom('apple_geom_collision').id
        self.finger_boxes = {player.model.geom(box.name).id: box
                             for box in player.apple.boxes if box.inner_face is not None}
        self.contact_since = None
        self.both_contacts = False
        self.contacts = set()
        self.grasp_offset = self.apple_at_grasp = None
        self.release_anchor = player.scene.apple_anchor
        self.endpoint = None
        self.carried_m = 0.
        player.data.ctrl[self.actuators] = self.command

    def sample(self, plan, elapsed):
        if self.phase in ('PRE_GRASP', 'APPROACH'):
            return plan.sample(elapsed)
        if self.phase == 'RETREAT':
            remaining = plan.duration - (elapsed - self.phase_start)
            if remaining > 0.:
                q, velocity, acceleration = plan.sample(remaining)
                return q, -velocity, acceleration
        point = plan.positions[0] if self.phase in ('RETREAT', 'HOLD') else plan.positions[-1]
        return point, np.zeros_like(point), np.zeros_like(point)

    def drive_jaws(self, player, dt):
        if self.phase == 'CLOSE_GRIPPER':
            self.command = np.maximum(self.minimum, self.command - FINGER_SPEED_M_S * dt)
        player.data.ctrl[self.actuators] = self.command

    def _phase(self, player, name):
        self.phase = name
        self.phase_start = player.elapsed

    def check_contacts(self, player, contacts):
        """Allow only inward pad contact after closure. Inspect the carried apple too."""
        data, model = player.data, player.model
        center = data.geom_xpos[self.apple_geom]
        self.contacts = set()
        for contact in contacts:
            distances = (contact.geom1, contact.geom2)
            if 'apple_geom_collision' not in distances or contact.distance > 1e-6:
                continue
            other = next(name for name in distances if name != 'apple_geom_collision')
            geom = model.geom(other).id
            box = self.finger_boxes.get(geom)
            if box is None:
                if self.phase in ('RETREAT', 'HOLD'):
                    if (other.startswith('scene_voxel_geom_')
                            and contact.distance >= -POINT_CLOUD_PENETRATION_TOLERANCE_M - 1e-12):
                        continue
                    return dict(asdict(contact), category='carried_apple_collision', forbidden=True)
                continue
            axis, sign = box.inner_face
            axes = data.geom_xmat[geom].reshape(3, 3)
            surface = (np.asarray(contact.position) - data.geom_xpos[geom]) @ axes
            normal = np.asarray(contact.frame[:3]) * (1. if contact.geom1 == other else -1.)
            towards_apple = (center - data.geom_xpos[geom]) @ axes[:, axis] * sign
            lateral = np.arange(3) != axis
            if (towards_apple <= box.half_size_m[axis]
                    or normal @ axes[:, axis] * sign < MIN_PAD_NORMAL_ALIGNMENT
                    or abs(sign * surface[axis] - box.half_size_m[axis]) > PAD_EDGE_TOLERANCE_M
                    or np.any(abs(surface[lateral]) > box.half_size_m[lateral] + PAD_EDGE_TOLERANCE_M)
                    or contact.distance < -MAX_PAD_PENETRATION_M):
                return dict(asdict(contact), category='unexpected_finger_contact', forbidden=True)
            if contact.distance <= 0.:
                self.contacts.add(geom)
        self.both_contacts = self.contacts == self.finger_boxes.keys()
        return None

    def advance(self, player, endpoint, goal_hold_s):
        elapsed = player.elapsed
        if self.phase == 'PRE_GRASP':
            if elapsed >= self.pregrasp_end:
                self._phase(player, 'APPROACH')
            return None
        if self.phase == 'APPROACH':
            if elapsed < player.plan.duration + goal_hold_s:
                return None
            self.endpoint = endpoint(player.model, player.data, player.plan.report, player.scene)
            if not (self.endpoint['meets_position_goal'] and self.endpoint['meets_orientation_goal']):
                return 'TARGET_MISS'
            player.data.eq_active[player.jaw_constraints] = False
            self._phase(player, 'CLOSE_GRIPPER')
            return None

        center = player.data.geom_xpos[self.apple_geom].copy()
        tcp = player.data.site(TCP)
        offset = (center - tcp.xpos) @ tcp.xmat.reshape(3, 3)
        if self.phase == 'CLOSE_GRIPPER':
            if self.both_contacts and np.all(-player.data.actuator_force[self.actuators] >= MIN_GRIP_FORCE_N):
                if self.contact_since is None:
                    self.contact_since = elapsed
                if elapsed - self.contact_since >= CONTACT_SETTLE_S:
                    self.apple_at_grasp, self.grasp_offset = center, offset
                    player.data.eq_active[self.release_anchor] = False
                    player.scene.physics_active = True
                    self._phase(player, 'RETREAT')
                    self.contact_since = elapsed
            else:
                self.contact_since = None
            if self.phase == 'CLOSE_GRIPPER' and elapsed - self.phase_start > CLOSE_TIMEOUT_S:
                return 'NO_BILATERAL_GRASP'
            return None

        self.carried_m = float(np.linalg.norm(center - self.apple_at_grasp))
        if self.both_contacts:
            self.contact_since = elapsed
        if (elapsed - self.contact_since > CONTACT_LOSS_S
                or np.linalg.norm(offset - self.grasp_offset) > MAX_HOLD_SLIP_M):
            return 'APPLE_SLIPPED'
        if self.phase == 'RETREAT' and elapsed - self.phase_start >= player.plan.duration:
            self._phase(player, 'HOLD')
        elif self.phase == 'HOLD' and elapsed - self.phase_start >= HOLD_S:
            return 'COMPLETED' if self.both_contacts and self.carried_m >= MIN_CARRIED_TRAVEL_M else 'APPLE_NOT_CARRIED'
        return None
