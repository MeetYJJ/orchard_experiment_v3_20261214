#!/usr/bin/env python3
"""View the RML63-B model, live clouds, and measured joint pose."""
import logging
import argparse
import os
from collision_checker import CollisionChecker
from grasp_candidate_view import GraspCandidateView
from grasp_cloud_collision import CollisionConfig
from grasp_playback_request import GUI_PLAN
from live_cloud_scene import APPLE_DRAW_LIMIT, LiveCloudScene, load_model
from live_arm_pose import LiveArmPose
from pick_snapshots import PickSnapshotError, read_pick_candidate
from plan_overlay import PlanOverlay
from scene_versions import RUNTIME, TARGET, get_preview_status, read_message
from viewer_hud import AsciiHud
from viewer_visuals import configure_visuals, draw_contact_directions
import time
import mujoco
from simulation_model import MODEL
from trajectory_playback import PlaybackView
from viewer_display import ViewerStartupError, launch_viewer, prepare_display


def update_best_preview(candidate_view, model, data, scene):
    status, preview_state = get_preview_status()
    raw_valid = scene.valid()
    raw_expired = not raw_valid and (scene.error == 'Camera clouds expired'
                                    or scene.error is None and scene.snapshot is not None)
    raw_reason = 'OBSERVATION_EXPIRED' if raw_expired else scene.error or 'OBSERVATION_MISSING'
    lines = [] if raw_valid else [f'RAW_SCENE_INVALID: {raw_reason}']
    snapshot = status.get('preview_scene') if preview_state == 'READY' else None
    snapshot_id = None
    try:
        if status.get('replay'):
            if snapshot is None:
                raise ValueError(preview_state)
        else:
            request = read_message(TARGET)
            pinned, best = read_pick_candidate(request.get('target_id'), request.get('request_id'))
            # The active snapshot is the click source in both clients. CACHE
            # and STATUS can be between commits and only supply the point layer.
            if (pinned['scene_version'] != status.get('version') or best['candidate_id'] != status.get('best')
                    or best['preview_pose'] != status.get('preview_pose')
                    or best['preview_verdict'] != status.get('preview_verdict')):
                snapshot = None
            status = dict(status, target_id=pinned['target_id'], version=pinned['scene_version'],
                          best=best['candidate_id'], preview_pose=best['preview_pose'],
                          preview_verdict=best['preview_verdict'], apple=pinned['apple'],
                          valid_candidates=pinned['valid_candidates'], candidate_grid=pinned['candidate_grid_size'])
            if request.get('preview_only') is False:
                snapshot_id = pinned['snapshot_id']
        if not candidate_view.update_from_cache(model, data, status):
            raise ValueError('INVALID_VERIFIED_CANDIDATE')
        if snapshot is not None:
            scene.prepare_verified_display(snapshot, status['apple'])
        else:
            scene.verified_display_source = None
    except PickSnapshotError as exc:
        lines.append(f'CANDIDATE_NOT_READY: {exc.state}: {exc}')
    except (KeyError, TypeError, ValueError) as exc:
        lines.append(f'CANDIDATE_NOT_READY: {exc}')
    else:
        same_observation = raw_valid and snapshot is not None and (
            scene.snapshot.get('source_stamps') == snapshot.get('source_stamps'))
        if snapshot is not None and not same_observation:
            lines.append('APPLE_DISPLAY: LAST_VALID_SNAPSHOT')
        if status.get('replay'):
            label = 'CANDIDATE_OFFLINE_REPLAY'
        elif snapshot_id is None:
            label = 'CANDIDATE_PREVIEW_ONLY'
        elif not same_observation:
            label = 'CANDIDATE_LAST_VERIFIED'
        else:
            label = 'CANDIDATE_READY_LIVE'
        lines.append(f"{label}: target {status['target_id']}  candidate #{status['best']}")
        lines.append(f"Scene {status['version']}")
        if snapshot_id is not None:
            lines.append(f'Snapshot {snapshot_id}')
        if status.get('state') == 'PROCESSING':
            lines.append('Checking a newer observation')
        elif raw_valid and not same_observation:
            lines.append('Waiting for the latest raw frame to be checked')
        return True, '\n'.join(lines), (status['version'], status['best'], label, snapshot_id)
    candidate_view.update_from_cache(model, data, {})
    return False, '\n'.join(lines), None


p = argparse.ArgumentParser()
p.add_argument('--xml', default=str(MODEL))
p.add_argument('--ros-bridge', action='store_true', help='Read live clouds and measured joint positions from the ROS bridge')
p.add_argument('--contacts', action='store_true', help='Show small translucent contact point markers')
p.add_argument('--hide-environment-cloud', action='store_true', help='Hide environment observation markers while retaining collision boxes')
p.add_argument('--show-ambiguous-cloud', action='store_true', help='Show grey uncertain apple-boundary environment points; collisions always retain them')
p.add_argument('--no-apple-occlusion', action='store_true', help='Debug: show environment points behind the inferred apple surface')
apple_view = p.add_mutually_exclusive_group()
apple_view.add_argument('--apple-observed-only', dest='show_apple_fit', action='store_false', help='Show only measured apple points')
apple_view.add_argument('--show-apple-fit', action='store_true', help='Opt in to the fitted sphere debug overlay')
p.set_defaults(show_apple_fit=False)
p.add_argument('--apple-cloud-points', type=int, default=APPLE_DRAW_LIMIT, choices=range(40,257),
               metavar='40..256', help='Maximum measured apple points displayed (default %(default)s)')
p.add_argument('--contact-directions', action='store_true', help='Show up to 16 fixed 6 cm contact-normal arrows')
candidate_mode = p.add_mutually_exclusive_group()
candidate_mode.add_argument('--show-grasp-candidates', '--valid-grasp-candidates-only',
                            dest='show_best_candidate', action='store_true',
                            help='Show only the highest-ranked collision-free grasp')
candidate_mode.add_argument('--compare-grasp-candidates', action='store_true',
                            help='Enable the full candidate grid and diagnostic comparison modes')
p.add_argument('--debug-grasp-collisions', action='store_true', help='Show detailed diagnostics for the selected candidate')
p.add_argument('--grasp-voxel-m', type=float, default=.005)
p.add_argument('--grasp-inflation-m', type=float, default=.001)
p.add_argument('--grasp-safety-m', type=float, default=.001)
p.add_argument('--grasp-approach-m', type=float, default=.030)
mode = p.add_mutually_exclusive_group()
mode.add_argument('--headless', action='store_true', help='Check model loading and contacts without opening a window')
mode.add_argument('--check-display', action='store_true', help='Test GLFW and OpenGL in this desktop session without loading the model')
args = p.parse_args()
logging.basicConfig(level=logging.INFO, format='%(message)s')
logging.raiseExceptions = False
if args.check_display:
    try:
        prepare_display()
    except ViewerStartupError as exc:
        p.exit(1, f'[VIEWER] {exc}\n')
    raise SystemExit(0)
show_candidates = args.show_best_candidate or args.compare_grasp_candidates
if show_candidates and not args.ros_bridge:
    p.error('Grasp candidate display requires --ros-bridge for observed apple data')
if args.debug_grasp_collisions and not show_candidates:
    p.error('--debug-grasp-collisions requires a grasp candidate display mode')
if show_candidates:
    try:
        collision_config = CollisionConfig(args.grasp_voxel_m, args.grasp_inflation_m,
                                           args.grasp_safety_m, args.grasp_approach_m)
    except ValueError as exc:
        p.error(str(exc))
reference_model = mujoco.MjModel.from_xml_path(args.xml)
model = load_model(args.xml, grasp_playback=True, reference_model=reference_model) if args.ros_bridge else reference_model
configure_visuals(model)
data = mujoco.MjData(model)
checker = CollisionChecker(model)
mujoco.mj_forward(model, data)
checker.update(data)
if args.headless:
    print('validation: bodies={}, joints={}, geoms={}, contacts={}'.format(model.nbody, model.njnt, model.ngeom, data.ncon))
    raise SystemExit(0)
scene = LiveCloudScene(model, data) if args.ros_bridge else None
if scene is not None:
    scene.show_environment = not args.hide_environment_cloud
    scene.show_ambiguous = args.show_ambiguous_cloud
    scene.occlude_environment = not args.no_apple_occlusion
    scene.show_apple_fit = args.show_apple_fit
    scene.target_display_limit = args.apple_cloud_points
live_arm = LiveArmPose(model, data) if args.ros_bridge else None
plan_overlay = PlanOverlay(model, path=GUI_PLAN) if args.ros_bridge else None
candidate_view = (GraspCandidateView(collision_config, args.debug_grasp_collisions, stabilize=True,
                                     best_only=args.show_best_candidate)
                  if show_candidates else None)
playback = (PlaybackView(model, data, scene, live_arm, candidate_view, model_path=args.xml)
            if scene is not None else None)
key_callback = playback.on_key if playback is not None else None
lock_path = RUNTIME / f'viewer-{os.geteuid()}.lock'
if args.ros_bridge:
    logging.info('[VIEWER] Scene runtime: %s', RUNTIME)
try:
    with launch_viewer(model, data, lock_path, key_callback=key_callback) as viewer:
        hud_viewer = AsciiHud(viewer)
        last_render=0.
        last_tick = time.monotonic()
        last_playback_hud = None
        last_best = None
        viewer.opt.geomgroup[0] = 1
        viewer.opt.geomgroup[3] = 0
        viewer.opt.geomgroup[4] = 0
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = args.contacts
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
        while viewer.is_running():
            tick_started = time.monotonic()
            if playback is not None:
                with viewer.lock():
                    playback.tick(tick_started, tick_started - last_tick)
            elif live_arm is not None:
                live_arm.poll()
            last_tick = tick_started
            frozen = playback is not None and playback.frozen
            if scene is not None and not frozen:
                scene.poll()
            if not frozen:
                mujoco.mj_forward(model, data)
            checker.update(data)
            if plan_overlay is not None and not frozen:
                plan_overlay.poll(data)
            best_visible = cached_scene_valid = False
            preview_text = None
            if candidate_view is not None and not frozen:
                if args.show_best_candidate:
                    best_visible, preview_text, best = update_best_preview(candidate_view, model, data, scene)
                    cached_scene_valid = best_visible and scene.verified_display_source is not None
                    if best != last_best:
                        logging.info('[BEST] %s', preview_text.replace('\n', ' | '))
                        last_best = best
                else:
                    candidate_view.update(model, data, scene)
            if time.monotonic()-last_render>=1/30:
                with viewer.lock():
                    if scene is not None:
                        (playback.player.scene if frozen else scene).draw(
                            viewer, frozen=frozen, verified=cached_scene_valid)
                    else:
                        viewer.user_scn.ngeom = 0
                    if args.contact_directions:
                        draw_contact_directions(model, data, viewer.user_scn)
                    if plan_overlay is not None:
                        plan_overlay.draw(viewer.user_scn)
                    if playback is not None and playback.player is not None:
                        playback.player.draw(viewer.user_scn)
                    scene_valid = candidate_view is not None and (frozen or (best_visible if args.show_best_candidate else scene.valid()))
                    if scene_valid and not frozen:
                        candidate_view.draw(viewer.user_scn, draw_apple_center=False)
                if candidate_view is not None:
                    candidate_view.draw_hud(hud_viewer, scene_valid, apple_held=not cached_scene_valid
                                            and scene.apple_display_status() == 'held',
                                            playback_text=playback.hud(), preview_text=preview_text)
                elif playback is not None:
                    hud = playback.hud()
                    if hud != last_playback_hud:
                        hud_viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                          hud, None))
                        last_playback_hud = hud
                viewer.sync()
                last_render=time.monotonic()
            period=1/30
            time.sleep(max(0, period - (time.monotonic() - tick_started)))
except (ViewerStartupError, OSError) as exc:
    p.exit(1, f'[VIEWER] {exc}\n')
finally:
    if playback is not None:
        playback.close()
