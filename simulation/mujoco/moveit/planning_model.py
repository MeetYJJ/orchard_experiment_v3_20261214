"""Build a MoveIt-only robot description from the calibrated MuJoCo model."""

import hashlib
import json
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

SIMULATION = Path(__file__).resolve().parents[1]
MODEL = SIMULATION.parents[1] / 'rml63b_mujoco_portable/rml63b.xml'
SOURCE_URDF = SIMULATION.parents[1] / 'rm_63_b_description/urdf/rm_63_b_description.urdf'
ARM_JOINTS = tuple('joint{}'.format(i) for i in range(1, 7))
FINGER_JOINTS = ('finger_left_joint', 'finger_right_joint')
TCP = 'gripper_fingertip_midpoint'
LEGACY_TCP = 'gripper_tip_center'
GROUP = 'arm'
NAMESPACE = 'orchard_moveit'
ARM_ACCELERATION_LIMIT = 1.0
VELOCITY_SCALE = ACCELERATION_SCALE = .2
POSITION_TOLERANCE_M = .001
ORIENTATION_TOLERANCE_RAD = .01


def arm_limits():
    return {joint.get('name'): joint.find('limit').attrib
            for joint in ET.parse(SOURCE_URDF).getroot().findall('joint')
            if joint.get('name') in ARM_JOINTS}


def collision_scene_checksum(boxes, center, radius, ground):
    geometry = (boxes, center, radius, ground)
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _origin(parent, element):
    from scipy.spatial.transform import Rotation

    w, x, y, z = (float(v) for v in element.get('quat', '1 0 0 0').split())
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Gimbal lock detected.*', category=UserWarning)
        angles = Rotation.from_quat([x, y, z, w]).as_euler('xyz')
    ET.SubElement(parent, 'origin', xyz=element.get('pos', '0 0 0'),
                  rpy=' '.join(format(angle, '.17g') for angle in angles))


def robot_descriptions(model_path=MODEL):
    """Transfer the actual joint frames and active box/cylinder envelopes."""
    source = ET.parse(model_path).getroot()
    limits = arm_limits()
    robot = ET.Element('robot', name='orchard_rml63b')
    semantic = ET.Element('robot', name=robot.get('name'))
    group = ET.SubElement(semantic, 'group', name=GROUP)
    ET.SubElement(group, 'chain', base_link='base_link', tip_link=TCP)
    for exclude in source.findall('contact/exclude'):
        ET.SubElement(semantic, 'disable_collisions', link1=exclude.get('body1'),
                      link2=exclude.get('body2'), reason='Adjacent')

    def add_joint(element, parent, child, native=None):
        kind = {'hinge': 'revolute', 'slide': 'prismatic'}[native.get('type')] if native is not None else 'fixed'
        name = native.get('name') if native is not None else child + '_fixed'
        joint = ET.SubElement(robot, 'joint', name=name, type=kind)
        _origin(joint, element)
        ET.SubElement(joint, 'parent', link=parent)
        ET.SubElement(joint, 'child', link=child)
        if native is not None:
            if any(float(value) != 0 for value in native.get('pos', '0 0 0').split()):
                raise ValueError('Unsupported off-origin native joint: ' + name)
            ET.SubElement(joint, 'axis', xyz=native.get('axis'))
            low, high = native.get('range').split()
            dynamics = limits.get(name, {'effort': '10', 'velocity': '0.03'})
            ET.SubElement(joint, 'limit', lower=low, upper=high,
                          effort=dynamics['effort'], velocity=dynamics['velocity'])

    def add_body(body, parent=None):
        name = body.get('name')
        link = ET.SubElement(robot, 'link', name=name)
        if parent is not None:
            add_joint(body, parent, name, body.find('joint'))
        for geom in body.findall('geom'):
            if geom.get('contype', '1') == geom.get('conaffinity', '1') == '0':
                continue
            collision = ET.SubElement(link, 'collision', name=geom.get('name'))
            _origin(collision, geom)
            shape = ET.SubElement(collision, 'geometry')
            dims = [float(value) for value in geom.get('size').split()]
            if geom.get('type') == 'box':
                ET.SubElement(shape, 'box', size=' '.join(str(2 * value) for value in dims))
            elif geom.get('type') == 'cylinder':
                ET.SubElement(shape, 'cylinder', radius=str(dims[0]), length=str(2 * dims[1]))
            else:
                raise ValueError('Unsupported active collision shape: ' + geom.get('name'))
        for site in body.findall('site'):
            if site.get('name') == TCP:
                ET.SubElement(robot, 'link', name=TCP)
                add_joint(site, name, TCP)
        for child in body.findall('body'):
            add_body(child, name)

    add_body(source.find("worldbody/body[@name='base_link']"))
    return ET.tostring(robot, encoding='unicode'), ET.tostring(semantic, encoding='unicode')
