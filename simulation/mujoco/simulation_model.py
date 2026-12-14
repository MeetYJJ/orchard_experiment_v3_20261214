"""Paths and native actuator configuration for the RML63-B model."""
from pathlib import Path
import xml.etree.ElementTree as ET


MODEL = Path(__file__).resolve().parents[2] / 'rml63b_mujoco_portable/rml63b.xml'


def configure_finger_dynamics(root):
    root.find('option').set('cone','elliptic')
    root.find('option').set('impratio','10')
    for name in ('finger_left_geom_collision','finger_right_geom_collision','apple_geom_collision'):
        geom=root.find('.//geom[@name="'+name+'"]')
        geom.set('solref','.005 1');geom.set('solimp','.95 .99 .001')
    actuators=root.find('actuator')
    for side in ('left','right'):
        ET.SubElement(actuators,'position',name='finger_'+side+'_position',joint='finger_'+side+'_joint',
                      kp='4000',kv='30',ctrlrange='-.0355 0',forcerange='-8 8',forcelimited='true')


def dynamic_model_path(output=None):
    # Keep the calibrated source and six-axis actuator definitions intact.
    tree=ET.parse(MODEL);root=tree.getroot()
    root.find('compiler').set('meshdir',str(MODEL.parent/'assets/rml63b'))
    configure_finger_dynamics(root)
    path = Path(output) if output is not None else Path(__file__).resolve().parent/'runtime/grasp_scene.xml'
    path.parent.mkdir(exist_ok=True)
    temporary=path.with_suffix('.tmp');tree.write(temporary,encoding='unicode');temporary.replace(path)
    return path

