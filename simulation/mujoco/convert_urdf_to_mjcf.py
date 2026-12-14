#!/usr/bin/env python3
import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path


def xyz(node, tag='origin'):
    e = node.find(tag)
    if e is None: return (0., 0., 0.)
    return tuple(float(v) for v in e.get('xyz', '0 0 0').split())

def rpy(node):
    e=node.find('origin')
    return e.get('rpy','0 0 0') if e is not None else '0 0 0'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('urdf'); ap.add_argument('output'); a=ap.parse_args()
    root=ET.parse(a.urdf).getroot(); links={x.get('name'):x for x in root.findall('link')}
    joints={x.find('child').get('link'):x for x in root.findall('joint')}
    children={x.find('parent').get('link'):x.find('child').get('link') for x in root.findall('joint')}
    meshdir=Path(a.urdf).parent.parent/'meshes'
    assets=[]
    for link in links.values():
        for m in link.findall('./visual/geometry/mesh'):
            path=Path(m.get('filename').split('/')[-1]); name=link.get('name')+'_mesh'
            assets.append((name, str(meshdir/path)))
    out=['<mujoco model="rml63_b_from_gui_urdf">','  <compiler angle="degree" eulerseq="ZYX" meshdir="{}" autolimits="true"/>'.format(meshdir),'  <option timestep="0.002" gravity="0 0 -9.81"/>','  <asset>']
    for name,path in assets: out.append('    <mesh name="{}" file="{}"/>'.format(name,path))
    out += ['  </asset>','  <worldbody>']
    rootlink=next(n for n in links if n not in joints)
    def emit(link, depth):
        ind='  '*depth; j=joints.get(link)
        if j is None: out.append(ind+'<body name="{}">'.format(link))
        else:
            pos=xyz(j); axis=j.find('axis').get('xyz','0 0 1'); lim=j.find('limit'); rng=''
            if lim is not None: rng=' range="{} {}"'.format(math.degrees(float(lim.get('lower','-6.28'))),math.degrees(float(lim.get('upper','6.28'))))
            out.append(ind+'<body name="{}" pos="{}" euler="{}">'.format(link,' '.join(map(str,pos)),rpy(j)))
            out.append(ind+'  <joint name="{}" type="hinge" axis="{}"{} />'.format(j.get('name'),axis,rng))
        if link in links:
            for m in links[link].findall('./visual/geometry/mesh'):
                out.append(ind+'  <geom type="mesh" mesh="{}_mesh" contype="0" conaffinity="0"/>'.format(link))
        if link in children: emit(children[link],depth+1)
        out.append(ind+'</body>')
    emit(rootlink,2)
    out += ['    <body name="gripper_tcp" pos=".0005 -.005 .158">','      <geom type="box" size=".035 .035 .045" rgba=".35 .35 .38 1"/>','      <body name="finger_left" pos="0 .039 .065"><joint name="finger_left_joint" type="slide" axis="0 1 0" range="-.03 .03"/><geom type="box" size=".008 .008 .055"/></body>','      <body name="finger_right" pos="0 -.039 .065"><joint name="finger_right_joint" type="slide" axis="0 1 0" range="-.03 .03"/><geom type="box" size=".008 .008 .055"/></body>','    </body>','  </worldbody>','</mujoco>']
    Path(a.output).write_text('\n'.join(out)+'\n')
if __name__=='__main__': main()
