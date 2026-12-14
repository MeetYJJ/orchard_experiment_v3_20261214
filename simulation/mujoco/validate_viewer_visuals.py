#!/usr/bin/env python3
"""Inspect native scene glyph sizes without requiring a GPU or Viewer window."""
import importlib.util
from pathlib import Path
import time
import numpy as np
import mujoco
from live_cloud_scene import load_model, LiveCloudScene
from viewer_visuals import configure_visuals, draw_contact_directions

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT/'rml63b_mujoco_portable/rml63b.xml'


def main():
    backup = sorted((ROOT/'backups').glob('visual_scale_*'))[-1]/'live_cloud_scene.py'
    spec=importlib.util.spec_from_file_location('old_live_cloud',backup)
    old_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(old_module)
    old=old_module.load_model(MODEL)
    model=load_model(MODEL)
    print('before meansize/extent',old.stat.meansize,old.stat.extent)
    print('after meansize/extent',model.stat.meansize,model.stat.extent)
    for i in range(old.ngeom):
        name=old.geom(i).name
        if name.startswith('scene_voxel_'):continue
        j=model.geom(name).id
        for field in ('geom_size','geom_pos','geom_quat','geom_contype','geom_conaffinity','geom_margin','geom_friction'):
            assert np.array_equal(getattr(old,field)[i],getattr(model,field)[j]),(name,field)
    for field in ('jnt_pos','jnt_axis','jnt_range','site_pos','site_size','actuator_trnid'):
        assert np.array_equal(getattr(old,field),getattr(model,field)),field
    old_data=mujoco.MjData(old);data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    location=data.geom_xpos[model.geom('Link2_collision_3').id].copy()
    snapshot=dict(frame='base_link',received_wall=time.time(),target=[
        [.5+x,.3+y,.3+z] for x in [-.02,.02] for y in [-.02,.02] for z in [-.02,.02]],
        obstacles=[location.tolist()])
    old_live=old_module.LiveCloudScene(old,old_data);new_live=LiveCloudScene(model,data)
    old_live.apply(snapshot);new_live.apply(snapshot)
    # Completed box now follows the observed bounds, rather than grid center.
    position,half=new_live.completion_boxes[0]
    assert np.all(np.abs(location-position)<=half+1e-12)
    assert np.array_equal(old_data.qpos,data.qpos)
    assert np.array_equal(old_live.target,new_live.target)
    assert np.array_equal(old_live.obstacles,new_live.obstacles)
    configure_visuals(model)
    opt=mujoco.MjvOption();opt.geomgroup[3:5]=0
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=True
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE]=False
    camera=mujoco.MjvCamera();scene=mujoco.MjvScene(model,maxgeom=6000)
    for distance in [1.5,6.0]:
        camera.distance=distance
        mujoco.mjv_updateScene(model,data,opt,None,camera,mujoco.mjtCatBit.mjCAT_ALL,scene)
        glyphs=[g for g in scene.geoms[:scene.ngeom] if g.objtype==mujoco.mjtObj.mjOBJ_UNKNOWN]
        assert glyphs and all(np.max(g.size)<.012 for g in glyphs)
        assert not any(g.type in [mujoco.mjtGeom.mjGEOM_ARROW,mujoco.mjtGeom.mjGEOM_ARROW2] for g in glyphs)
        print('camera distance',distance,'native contact size',glyphs[0].size)
    user_scene=mujoco.MjvScene(model,maxgeom=6000)
    draw_contact_directions(model,data,user_scene)
    assert user_scene.ngeom<=16
    for geom in user_scene.geoms[:user_scene.ngeom]:
        assert np.isclose(geom.size[2],.06)
    print('contact normal arrows',user_scene.ngeom,'example size',user_scene.geoms[0].size)
    print('PASS robot source geometry unchanged / observed XYZ preserved / fixed world debug sizes')


if __name__=='__main__':main()
