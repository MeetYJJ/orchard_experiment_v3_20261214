#!/usr/bin/env python3
"""Validate the official robot source without modifying it or running dynamics."""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / 'rm_63_b_description' / 'urdf' / 'rm_63_b_description.urdf'
MESH_DIR = ROOT / 'rm_63_b_description' / 'meshes'

print('URDF:', URDF)
print('URDF exists:', URDF.is_file())
root = ET.parse(URDF).getroot()
links = root.findall('link')
joints = root.findall('joint')
meshes = [m.get('filename') for m in root.findall('.//mesh')]
print('Bodies/links:', len(links), [x.get('name') for x in links])
print('Joints:', len(joints), [x.get('name') for x in joints])
print('Geometries:', len(meshes), meshes)
for ref in sorted(set(Path(x.split('/')[-1]).stem + '.stl' for x in meshes)):
    print('Mesh:', ref, 'exists:', (MESH_DIR / ref).is_file())
print('MuJoCo:', mujoco.__version__)
try:
    model = mujoco.MjModel.from_xml_path(str(URDF))
    print('DIRECT_LOAD: success')
    print('model bodies:', model.nbody, 'joints:', model.njnt, 'geoms:', model.ngeom)
except Exception as exc:
    print('DIRECT_LOAD: failed')
    print(type(exc).__name__ + ':', exc)
    print('This is expected because MjModel.from_xml_path accepts MJCF/XML, not ROS URDF.')
