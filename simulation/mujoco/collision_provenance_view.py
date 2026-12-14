"""Native Viewer overlay for a frozen, read-only collision provenance replay."""

import os
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np

from viewer_display import launch_viewer


PALETTE = {
    'POINT_CLOUD_SUPPORTED': (.95,.12,.09),
    'OCCUPANCY_DISCRETIZATION_ONLY': (1.,.46,.07),
    'MUJOCO_PROXY_SUPPORTED': (1.,.84,.10),
    'MUJOCO_PROXY_ONLY': (.73,.30,.95),
    'UNKNOWN_OR_UNTRACEABLE': (.20,.55,1.),
    'APPLE_UNEXPECTED_COLLISION': (1.,.14,.29),
    'APPLE_ALLOWED_CONTACT': (.20,.85,.45),
    'VALID': (.08,.88,.30),
}


class DiagnosticOverlay:
    def __init__(self,state,candidate_id):
        self.state=state
        self.keys=SimpleQueue()
        self.candidate_id=candidate_id
        self.stage='ENDPOINT'
        self.hidden=False
        self.report=state.candidate(candidate_id)
        self.index=0
        self.last_hud=None

    def on_key(self, key):
        if key in map(ord,'NBEPJKH'):
            self.keys.put(chr(key))

    def events(self):
        entries=[e for e in self.report['events'] if e['collision_stage']==self.stage]
        primary=self.report.get('first_event_id')
        return sorted(entries,key=lambda e:(e['event_id']!=primary,not e['blocking'],-e['retreat_m']))

    def selected_event(self):
        current=self.events()
        return current[self.index % len(current)] if current else None

    def update(self):
        while True:
            try:
                key=self.keys.get_nowait()
            except Empty:
                return
            if key in 'NB':
                count=len(self.state.view.generation.candidates)
                self.candidate_id=(self.candidate_id+(1 if key=='N' else -1))%count
                self.report=self.state.candidate(self.candidate_id)
                self.index=0
            elif key in 'EP':
                self.stage='ENDPOINT' if key=='E' else 'APPROACH'
                self.index=0
            elif key in 'JK':
                self.index += 1 if key=='K' else -1
            else:
                self.hidden=not self.hidden

    @staticmethod
    def geom(scene,kind,center,half,rgb,opacity,rotation=None,label=None):
        if scene.ngeom>=scene.maxgeom:
            return
        geom=scene.geoms[scene.ngeom]
        axes=np.eye(3) if rotation is None else rotation
        mujoco.mjv_initGeom(geom,kind,np.asarray(half),np.asarray(center),axes.ravel(),
                           np.asarray((*rgb,opacity),dtype=np.float32))
        geom.category=mujoco.mjtCatBit.mjCAT_DECOR
        if label:
            geom.label=label
        scene.ngeom+=1

    def draw(self,scene):
        if self.hidden:
            return
        event=self.selected_event()
        pose=self.state.view.generation.candidates[self.candidate_id]
        kind=event['reason'] if event else 'VALID' if self.report['status']=='VALID' else 'UNKNOWN_OR_UNTRACEABLE'
        color=PALETTE[kind]
        retreat=event['retreat_m'] if event else 0.
        for box in self.state.view.boxes:
            center,rotation=box.world(pose)
            hit=event is not None and box.name==event['collision_body']
            self.geom(scene,mujoco.mjtGeom.mjGEOM_BOX,center-retreat*pose.feed_direction_world,
                      box.half_size_m,color,.53 if hit else .19,rotation)
        if event is None:
            return
        events_by_id=self.report['events']
        related=None
        relation=self.report.get('association') or {}
        for match in relation.get('coincident_contact_matches',[]):
            left,right=match['occupancy_event_id'],match['proxy_event_id']
            if event['event_id'] in (left,right):
                related=events_by_id[right if event['event_id']==left else left]
                # A grouped event may have contacts at different offsets.
                # Draw the paired box only at the displayed event's sample.
                if abs(match['native_retreat_m']-retreat)>.00125+1e-9:
                    related=None
                    continue
                break
        for row in (event,related):
            if row is None:
                continue
            if row['kind']=='occupancy':
                self.geom(scene,mujoco.mjtGeom.mjGEOM_BOX,row['contact_position'],row['voxel_half_sizes_m'],
                          PALETTE[row['reason']],.24,label='5 mm occupancy')
            elif row['kind']=='proxy':
                self.geom(scene,mujoco.mjtGeom.mjGEOM_BOX,row['proxy_center_world_m'],row['proxy_half_sizes_m'],
                          PALETTE[row['reason']],.25,label=row['proxy_name'])
        self.geom(scene,mujoco.mjtGeom.mjGEOM_SPHERE,event['contact_position'],np.full(3,.0027),
                  color,1.,label=event['collision_body'])
        for point in event.get('original_points_world_m',[])[:160]:
            self.geom(scene,mujoco.mjtGeom.mjGEOM_SPHERE,point,np.full(3,.0012),(.98,.95,.85),.96)

    def hud(self,viewer):
        events=self.events()
        caption=[f'FROZEN COLLISION PROVENANCE   #{self.candidate_id}   {self.stage}',
                 f"Production result: {self.report['production_status']}"]
        if self.hidden:
            caption.append('Overlay hidden')
        elif events:
            event=events[self.index%len(events)]
            caption.extend([f"{self.index%len(events)+1}/{len(events)}  {event['reason']}",
                            f"{event['collision_body']}   retreat {event['retreat_m']*1000:.1f} mm"])
            distance=event.get('nearest_original_point_distance')
            penetration=event.get('penetration_depth')
            if distance is not None:
                caption.append(f'Raw point gap {distance*1000:.2f} mm')
            if penetration is not None:
                caption.append(f'Native proxy penetration {penetration*1000:.2f} mm')
        else:
            caption.append('No reported events in this stage')
        caption.append('N/B candidate   E/P stage   J/K event   H hide')
        text='\n'.join(caption)
        if text!=self.last_hud:
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,text,None))
            self.last_hud=text


def show(state,candidate_id):
    overlay=DiagnosticOverlay(state,candidate_id)
    scene=state.scene
    scene.show_apple_fit=True
    lock=Path(__file__).resolve().parent/'runtime'/f'provenance-viewer-{os.geteuid()}.lock'
    with launch_viewer(state.model,state.data,lock,key_callback=overlay.on_key) as viewer:
        viewer.opt.geomgroup[3:5]=0
        while viewer.is_running():
            overlay.update()
            with viewer.lock():
                # Replay freshness stays local to this frozen Viewer; ROS input
                # and the archived original timestamp remain untouched.
                scene.snapshot['received_monotonic']=time.monotonic()
                scene.draw(viewer)
                overlay.draw(viewer.user_scn)
            overlay.hud(viewer)
            viewer.sync()
            time.sleep(1/30)
