"""Read MuJoCo native contacts without changing simulation state or controls."""
from dataclasses import dataclass
import logging
import mujoco

ROBOT_BODIES = {'base_link', 'gripper_mount', 'finger_left', 'finger_right'} | {
    'Link'+str(index) for index in range(1, 7)
}
ENVIRONMENT_BODIES = {'world', 'obstacle_left', 'obstacle_back'}
FINGERS = {'finger_left', 'finger_right'}
# Measurement tolerance applies only to camera-cloud environment proxies.
# Keep native contact distances/forces and exact robot/static-scene checks.
POINT_CLOUD_PENETRATION_TOLERANCE_M = 0.001


@dataclass(frozen=True)
class Contact:
    category: str
    state: str
    forbidden: bool
    geom1: str
    geom2: str
    position: tuple
    distance: float
    frame: tuple


class CollisionChecker:
    def __init__(self, model):
        self.model = model
        self.previous_state = None

    def read(self, data):
        contacts = []
        for index in range(data.ncon):
            contact = data.contact[index]
            first = self.model.geom(int(contact.geom1))
            second = self.model.geom(int(contact.geom2))
            bodies = {self.model.body(int(first.bodyid[0])).name,
                      self.model.body(int(second.bodyid[0])).name}
            if 'apple' in bodies and bodies & FINGERS:
                category = 'legal_grasp'
            elif bodies <= ROBOT_BODIES:
                category = 'self_collision'
            elif bodies & ROBOT_BODIES and (bodies & ENVIRONMENT_BODIES or any(b.startswith('scene_voxel_') for b in bodies)):
                category = 'environment'
            elif 'apple' in bodies and bodies & ROBOT_BODIES:
                category = 'target_collision'
            else:
                category = 'scene_contact'
            distance = float(contact.dist)
            state = 'penetration' if distance < -1e-6 else ('precontact' if distance > 1e-6 else 'touching')
            forbidden = category in {'environment', 'self_collision', 'target_collision'} and distance <= 1e-6
            if category == 'environment' and any(b.startswith('scene_voxel_') for b in bodies):
                forbidden = distance < -POINT_CLOUD_PENETRATION_TOLERANCE_M - 1e-12
            contacts.append(Contact(category, state, forbidden, first.name, second.name,
                                    tuple(contact.pos), distance, tuple(contact.frame)))
        return contacts

    def update(self, data):
        contacts = self.read(data)
        # Ignore contact point jitter. Log transitions of pair/category/state only.
        state = frozenset((c.geom1, c.geom2, c.category, c.state, c.forbidden) for c in contacts)
        if state != self.previous_state:
            if not contacts:
                logging.info('collision status clear')
            for contact in contacts:
                logging.info('collision category=%s state=%s forbidden=%s pair=%s/%s pos=%s dist=%.6f',
                             contact.category, contact.state, contact.forbidden,
                             contact.geom1, contact.geom2, contact.position, contact.distance)
            self.previous_state = state
        return contacts
