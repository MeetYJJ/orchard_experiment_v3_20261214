#!/usr/bin/env python3
"""Fit and measure STL-derived cylindrical collision envelopes in link coordinates."""
import argparse
import json
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'rml63b_mujoco_portable/rml63b.xml'
LINKS = ['base_link'] + ['Link'+str(i) for i in range(1,7)]


def triangles(name):
    raw = (ROOT/'rml63b_mujoco_portable/assets/rml63b'/(name+'.stl')).read_bytes()
    dtype = np.dtype([('normal','<f4',3),('v','<f4',(3,3)),('attr','<u2')])
    return np.frombuffer(raw,dtype,struct.unpack_from('<I',raw,80)[0],84)['v'].astype(float)


def clip(polygon, boundary, above):
    result=[]
    for first,second in zip(polygon, np.roll(polygon,-1,axis=0)):
        inside_first = first[2]>=boundary if above else first[2]<=boundary
        inside_second = second[2]>=boundary if above else second[2]<=boundary
        if inside_first:
            result.append(first)
        if inside_first != inside_second:
            fraction=(boundary-first[2])/(second[2]-first[2])
            result.append(first+fraction*(second-first))
    return np.asarray(result)


def basis(axis):
    z=axis/np.linalg.norm(axis)
    reference=np.eye(3)[np.argmin(np.abs(z))]
    x=np.cross(reference,z);x/=np.linalg.norm(x)
    return np.column_stack([x,np.cross(z,x),z])


def fit(name):
    tri=triangles(name)
    vertices=tri.reshape(-1,3)
    _,vectors=np.linalg.eigh(np.cov(np.unique(vertices,axis=0).T))
    choices=[]
    for axis in list(np.eye(3))+[vectors[:,-1]]:
        rotation=basis(axis);local=tri@rotation
        low,high=local[:,:,2].min(),local[:,:,2].max()
        edges=np.linspace(low,high,max(4,math.ceil((high-low)/.025))+1)
        cylinders=[]
        for start,end in zip(edges[:-1],edges[1:]):
            selected=local[(local[:,:,2].min(1)<=end)&(local[:,:,2].max(1)>=start)]
            clipped=[]
            for triangle in selected:
                polygon=clip(triangle,start,True)
                if len(polygon):
                    polygon=clip(polygon,end,False)
                    if len(polygon): clipped.extend(polygon)
            if not clipped: continue
            points=np.asarray(clipped)
            center_xy=(points[:,:2].min(0)+points[:,:2].max(0))/2
            radius=np.linalg.norm(points[:,:2]-center_xy,axis=1).max()+.003
            half=(end-start)/2+.003
            center=rotation@np.r_[center_xy,(start+end)/2]
            cylinders.append((center,radius,half,rotation))
        volume=sum(math.pi*r*r*2*h for _,r,h,_ in cylinders)
        choices.append((volume,cylinders))
    return min(choices,key=lambda choice:choice[0])[1]


def samples(name):
    tri=triangles(name)
    rng=np.random.default_rng(630)
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    picked=tri[rng.choice(len(tri),30000,p=area/area.sum())]
    weights=rng.dirichlet([1,1,1],len(picked))
    return np.concatenate([tri.reshape(-1,3),np.einsum('ni,nij->nj',weights,picked),tri.mean(1)])


def coverage(model_path):
    model=mujoco.MjModel.from_xml_path(str(model_path))
    result={}
    for name in LINKS:
        points=samples(name);distances=[]
        for i in range(model.ngeom):
            if model.geom_bodyid[i]!=model.body(name).id or not model.geom_contype[i]:continue
            rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,model.geom_quat[i])
            local=(points-model.geom_pos[i])@rotation.reshape(3,3)
            size=model.geom_size[i];kind=model.geom_type[i]
            if kind==mujoco.mjtGeom.mjGEOM_CYLINDER:
                components=np.column_stack([np.linalg.norm(local[:,:2],axis=1)-size[0],np.abs(local[:,2])-size[1]])
            elif kind==mujoco.mjtGeom.mjGEOM_BOX:
                components=np.abs(local)-size
            else:raise ValueError('Unsupported geometry '+str(kind))
            distances.append(np.max(components,axis=1))
        signed=np.min(distances,axis=0)
        # 1e-12 m handles floating-point roundoff at exact analytic boundaries.
        missing=points[signed>1e-12]
        sections={}
        for axis in range(3):
            lower,upper=points[:,axis].min(),points[:,axis].max()
            for label,mask in [('bottom',points[:,axis]<=lower+.005),('top',points[:,axis]>=upper-.005)]:
                sections[f'axis{axis}_{label}']=float(np.mean(signed[mask]<=1e-12)*100)
        result[name]=dict(samples=len(points),coverage_percent=float(np.mean(signed<=1e-12)*100),
                          uncovered=len(missing),maximum_miss_m=float(signed.max()) if len(missing) else 0.0,
                          missing_bounds=None if not len(missing) else [missing.min(0).tolist(),missing.max(0).tolist()],sections=sections)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fit',action='store_true');parser.add_argument('--before',type=Path)
    args=parser.parse_args()
    report={}
    if args.before: report['before']=coverage(args.before.resolve())
    if args.fit:
        tree=ET.parse(MODEL);root=tree.getroot();geometry=[]
        for name in LINKS:
            body=root.find('.//body[@name="'+name+'"]')
            for geom in list(body.findall('geom')):
                if geom.get('name','').startswith(name+'_collision_'):body.remove(geom)
            for index,(pos,radius,half,rotation) in enumerate(fit(name)):
                quat=np.empty(4);mujoco.mju_mat2Quat(quat,rotation.reshape(-1))
                attrs=dict(name=name+'_collision_'+str(index),type='cylinder',pos=' '.join(map(str,pos)),
                           quat=' '.join(map(str,quat)),size=f'{radius} {half}',group='3',rgba='1 .4 0 .25',contype='1',conaffinity='1',margin='0')
                ET.SubElement(body,'geom',**attrs)
                geometry.append(dict(body=name,**attrs,axis_local=rotation[:,2].tolist(),radius_m=radius,length_m=2*half))
        ET.indent(tree,space='  ');tree.write(MODEL,encoding='unicode')
        (ROOT/'simulation/mujoco/reports/cylinder_geometry.json').write_text(json.dumps(geometry,indent=2))
    report['after']=coverage(MODEL)
    (ROOT/'simulation/mujoco/reports/envelope_coverage.json').write_text(json.dumps(report,indent=2))
    for name,row in report['after'].items():print(name,json.dumps(row))
    assert all(row['coverage_percent']>=99.5 for row in report['after'].values())


if __name__=='__main__':main()
