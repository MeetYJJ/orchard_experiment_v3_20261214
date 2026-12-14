#!/usr/bin/env python3
"""Native contact boundary checks; no camera, ROS or robot commands."""
import json
from pathlib import Path
import mujoco
from collision_checker import CollisionChecker


def fixture(depth,second_body,first_body='Link1'):
    geometry='<geom name="other" type="sphere" size=".01"/>'
    other=(geometry if second_body=='world' else
           '<body name="'+second_body+'" mocap="true">'+geometry+'</body>')
    xml='<mujoco><worldbody>'+other+'<body name="'+first_body+'" pos="0 0 '+str(.02-depth)+'"><freejoint/><geom name="robot" type="sphere" size=".01" mass="1"/></body></worldbody></mujoco>'
    model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    checker=CollisionChecker(model);contacts=checker.read(data)
    assert len(contacts)==1,contacts
    return checker,data,contacts[0]


def main():
    results=[]
    for depth in (.000137,.000999,.001,.001001,.002):
        checker,data,contact=fixture(depth,'scene_voxel_969')
        expected=depth>.001
        assert contact.forbidden==expected,contact
        assert contact.state=='penetration'
        assert abs(contact.distance+depth)<1e-12
        results.append(dict(penetration_mm=depth*1000,forbidden=contact.forbidden))
    for body,category in [('world','environment'),('obstacle_left','environment'),
                          ('Link3','self_collision'),('apple','target_collision')]:
        _,_,contact=fixture(.000137,body)
        assert contact.category==category and contact.forbidden,contact
    checker,data,contact=fixture(.000137,'apple','finger_left')
    assert not contact.forbidden and contact.category=='legal_grasp'
    report=dict(mujoco=mujoco.__version__,cloud_tolerance_mm=1,cloud_boundaries=results,
                native_distances_preserved=True,static_obstacles_ground_self_target_unchanged=True,
                finger_apple_contact_classified=True,note='Headless native contacts; no live Viewer/ROS validation')
    Path(__file__).with_name('reports').joinpath('cloud_tolerance_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
