"""Passive Viewer overlay for collision-checked grasp candidates."""
from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations
from types import SimpleNamespace
import logging
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np
import scene_timing

from grasp_pose_generator import GraspPose, generate_grasp_poses, read_gripper_geometry
from grasp_screen import rank_valid_grasps
from moveit.joint_motion_rank import rank_by_joint_travel
from moveit.planning_model import ARM_JOINTS, TCP
from grasp_cloud_collision import (
    CollisionConfig, GraspCloudCollision, Verdict, observed_clouds, read_collision_boxes,
)


COLORS = {
    'VALID': (.10, .90, .25),
    'ENDPOINT_COLLISION': (.95, .12, .08),
    'APPROACH_COLLISION': (1., .80, .05),
    'UNKNOWN': (.72, .28, .95),
    'OTHER': (.63, .65, .69),
}
MODES = {
    'VALID': 'VALID',
    'STABLE': 'VALID',
    'ENDPOINT': 'ENDPOINT_COLLISION',
    'APPROACH': 'APPROACH_COLLISION',
    'UNKNOWN': 'UNKNOWN',
}
MODE_KEYS = {'S': 'STABLE', 'V': 'VALID', 'C': 'ENDPOINT', 'P': 'APPROACH', 'U': 'UNKNOWN'}


def phase_collision(environment, apple):
    if 'FAIL' in (environment, apple):
        return True
    if environment == apple == 'PASS':
        return False
    return None


def collision_class(verdict):
    if verdict.status in ('VALID', 'UNKNOWN'):
        return verdict.status
    if phase_collision(verdict.final_environment, verdict.final_apple):
        return 'ENDPOINT_COLLISION'
    if phase_collision(verdict.approach_environment, verdict.approach_apple):
        return 'APPROACH_COLLISION'
    return 'OTHER'


def millimeters(distance_m):
    return None if distance_m is None else float(distance_m * 1000)


def format_gap(distance_m):
    return '--' if distance_m is None else f'{distance_m * 1000:.1f}'


def diverse_pose_indices(candidates, opening_tcp):
    if not candidates:
        return ()
    by_direction = {}
    for index, pose in enumerate(candidates):
        by_direction.setdefault((pose.tilt_deg, pose.azimuth_deg), []).append(index)
    groups = tuple(by_direction.values())
    feeds = np.stack([candidates[group[0]].feed_direction_world for group in groups])
    count = min(5, len(groups))
    # Keep the initial direction and choose the directions whose closest pair
    # has the largest angle. Only the 17 directions take part in this search.
    choices = np.asarray([(0, *others) for others in combinations(range(1, len(groups)), count - 1)])
    if count > 1:
        left, right = np.triu_indices(count, k=1)
        similarity = (feeds @ feeds.T).round(9)
        score = similarity[choices[:, left], choices[:, right]].max(axis=1)
        directions = choices[np.argmin(score)]
    else:
        directions = choices[0]

    openings = np.stack([pose.rotation_world_from_tcp @ opening_tcp for pose in candidates])
    selected = [groups[directions[0]][0]]
    for direction in directions[1:]:
        rolls = groups[direction]
        # Opposite opening vectors represent the same closing line.
        score = np.abs(openings[rolls] @ openings[selected].T).max(axis=1).round(9)
        selected.append(rolls[int(np.argmin(score))])
    return tuple(selected)


class GraspCandidateView:
    def __init__(self, config=CollisionConfig(), debug=False, *, valid_only=False, stabilize=False,
                 trace=False, best_only=False, reduced=False, motion_model=None, prefer_wrist=True):
        self.keys = SimpleQueue()
        self.selected = 0
        self.mode = ('STABLE' if stabilize else 'VALID') if valid_only else 'FIVE'
        if best_only:
            self.mode = 'BEST'
        self.best_entry = None
        self.reduced = reduced
        self.motion_model = motion_model
        self.shared_status = None
        self.prefer_wrist = prefer_wrist
        self.hidden = False
        self.generation = None
        self.boxes = ()
        self.opening_tcp = None
        self.verdicts = ()
        self.diverse_indices = ()
        self.config = config
        self.debug = debug
        self.snapshot = None
        self.last_status = None
        self.last_hud = None
        self.stable_entry = None
        self.trace = trace
        self.detector = None
        self.collision_backend = None
        self._evaluated_obstacles = None

    def on_key(self, keycode):
        if keycode in map(ord, 'FSAVCPUNBHDR'):
            self.keys.put(chr(keycode))

    def _eligible(self):
        if self.generation is None:
            return ()
        if self.mode == 'BEST':
            return () if self.best_entry is None else (self.best_entry,)
        if self.mode == 'FIVE':
            return tuple((self.generation.candidates[index], self.verdicts[index]) for index in self.diverse_indices)
        category = MODES.get(self.mode)
        return tuple((pose, verdict) for pose, verdict in zip(self.generation.candidates, self.verdicts)
                     if category is None or collision_class(verdict) == category)

    def update_from_cache(self, model, data, status):
        """Draw the same screened winner used by the planning clients."""
        self.shared_status = status
        previous = self.best_entry
        self.best_entry = None
        self.generation = None
        self.verdicts = ()
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                break
            if key == 'H':
                self.hidden = not self.hidden
            if key == 'D':
                self.debug = not self.debug
        if not status.get('preview_pose'):
            return False
        fields = dict(status['preview_pose'])
        for key in ('tcp_world_m', 'quaternion_wxyz', 'rotation_world_from_tcp',
                    'approach_direction_world', 'feed_direction_world', 'face_centers_world_m',
                    'midpoint_world_m', 'fingertip_centers_world_m', 'fingertip_midpoint_world_m'):
            fields[key] = np.asarray(fields[key], dtype=float)
        pose = GraspPose(**fields)
        verdict = Verdict(**status['preview_verdict'])
        if pose.id != status.get('best') or verdict.candidate_id != pose.id or verdict.status != 'VALID':
            return False
        self.best_entry = pose, verdict
        self.verdicts = (verdict,)
        self.generation = SimpleNamespace(
            apple_center_world_m=np.asarray(status['apple']['center_m']),
            apple_radius_m=status['apple']['radius_m'])
        if previous is None or not self.boxes:
            geometry = read_gripper_geometry(model, data)
            self.opening_tcp = geometry.opening_tcp
            self.boxes = read_collision_boxes(model, data, geometry)
        return True

    def ranked_goals(self, data):
        if self.generation is None:
            return []
        candidates = self.generation.candidates
        goals = rank_valid_grasps(candidates, self.verdicts, data.site(TCP).xpos)
        if self.motion_model is None or not goals:
            return goals
        by_id = {pose.id: pose for pose in candidates}
        start = [data.joint(name).qpos[0] for name in ARM_JOINTS]
        targets = []
        for goal in goals:
            pose = by_id[goal['candidate_id']]
            pregrasp = pose.tcp_world_m - self.config.approach_m * pose.feed_direction_world
            goal['pregrasp_position_m'] = pregrasp.tolist()
            targets.append((goal, pregrasp, pose.tcp_world_m))
        return rank_by_joint_travel(self.motion_model, start, targets, prefer_wrist=self.prefer_wrist)

    def selected_entry(self):
        eligible = self._eligible()
        return eligible[self.selected % len(eligible)] if eligible else None

    def _shown(self):
        eligible = self._eligible()
        if self.hidden or not eligible:
            return ()
        index = self.selected % len(eligible)
        if self.mode == 'STABLE':
            entry = eligible[index]
            if self.stable_entry is not None and self.stable_entry[0].id == entry[0].id:
                entry = self.stable_entry
            return (entry,)
        # Draw the selection first so it remains visible even at scene capacity.
        return (eligible[index],) if self.mode == 'SINGLE' else eligible[index:] + eligible[:index]

    def displayed_poses(self):
        return tuple(pose for pose, _ in self._shown())

    def _set_mode(self, mode):
        entry = self.selected_entry()
        self.mode = mode
        self.hidden = False
        self.selected = next((i for i, (pose, _) in enumerate(self._eligible())
                              if entry is not None and pose.id == entry[0].id), 0)

    def update(self, model, data, scene, *, collision_observer=None, versioned=False):
        regenerate = False
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                break
            if self.mode == 'BEST' and key not in 'HDR':
                continue
            if key == 'H':
                self.hidden = not self.hidden
            elif key == 'A':
                self._set_mode('SINGLE' if self.mode == 'ALL' else 'ALL')
            elif key == 'F':
                self._set_mode('FIVE')
            elif key in MODE_KEYS:
                self._set_mode(MODE_KEYS[key])
            elif key == 'R':
                regenerate = True
                self.stable_entry = None
            elif key == 'D':
                self.debug = not self.debug
            else:
                count = len(self._eligible())
                if count:
                    self.selected = (self.selected + (1 if key == 'N' else -1)) % count
                    self.hidden = False
        if not (scene.snapshot is not None and scene.error is None if versioned else scene.valid()):
            self.snapshot = self.generation = self.best_entry = None
            self.verdicts = self.boxes = ()
            self.opening_tcp = None
            self.diverse_indices = ()
            self.stable_entry = None
            self.detector = None
            self.collision_backend = None
            self._evaluated_obstacles = None
            if self.last_status != 'UNKNOWN: waiting for a valid observed scene':
                self.last_status = 'UNKNOWN: waiting for a valid observed scene'
                logging.info('[GRASP COLLISION] %s', self.last_status)
            return
        if (scene.snapshot is self.snapshot
                and (self._evaluated_obstacles is None or scene.candidate_obstacles is self._evaluated_obstacles)
                and not regenerate):
            return
        previous = self.selected_entry()
        self.snapshot = scene.snapshot
        self._evaluated_obstacles = scene.candidate_obstacles
        self.generation = self.best_entry = None
        self.verdicts = self.boxes = ()
        self.opening_tcp = None
        self.diverse_indices = ()
        detector = None
        self.detector = None
        self.collision_backend = None
        collect = scene_timing.enabled()
        tags = scene_timing.snapshot_tags(scene.snapshot) if collect else {}
        tags['component'] = 'candidate_view'
        try:
            with scene_timing.span('T7_candidate_generation', **tags) as counts:
                geometry = read_gripper_geometry(model, data)
                self.opening_tcp = geometry.opening_tcp
                self.generation = generate_grasp_poses(
                    scene.sphere_center, scene.target, scene.sphere_radius, geometry,
                    camera_origin=scene.snapshot.get('sensor_origin_base'), reduced=self.reduced)
                if collect:
                    counts.update(input_points=len(scene.target),candidate_count=len(self.generation.candidates))
            # Read current model geoms even if the point cloud or TF fails.
            self.boxes = read_collision_boxes(model, data, geometry)
            apple, _ = observed_clouds(scene.snapshot, data)
            if len(scene.reassigned_apple_points):
                apple = np.concatenate((apple, scene.reassigned_apple_points))
            build_start = time.perf_counter_ns() if collision_observer is not None else None
            with scene_timing.span('T8_occupancy_build', **tags):
                detector = GraspCloudCollision(apple, scene.candidate_obstacles, scene.sphere_center,
                                               scene.sphere_radius, self.boxes, self.config, snapshot=scene.snapshot,
                                               backend='A' if collision_observer is not None else None)
                self.collision_backend = detector.map.backend
            build_ns = time.perf_counter_ns() - build_start if build_start is not None else None
            with scene_timing.span('T8_candidate_collision', **tags) as details:
                if collision_observer is not None:
                    self.verdicts, phases = collision_observer(
                        detector, self.generation.candidates, build_ns, scene.candidate_obstacles)
                elif collect:
                    results, phases = [], []
                    for pose in self.generation.candidates:
                        phases_one = dict(candidate_id=pose.id,start_ns=time.perf_counter_ns())
                        record = detector.evaluate(pose,phase_timing=phases_one)
                        phases_one.update(end_ns=time.perf_counter_ns(),status=record.status,
                                          endpoint_environment=record.final_environment,
                                          approach_environment=record.approach_environment)
                        phases.append(phases_one)
                        results.append(record)
                    self.verdicts = tuple(results)
                else:
                    self.verdicts = tuple(detector.evaluate(pose) for pose in self.generation.candidates)
                if collect:
                    details.update(candidate_count=len(self.verdicts),input_points=len(scene.candidate_obstacles),
                                   output_count=sum(r.status=='VALID' for r in self.verdicts),per_candidate=phases,
                                   query_backend=self.collision_backend,
                                   spatial_hash_scene_key=getattr(detector.map, 'index_key', None))
            if self.trace:
                self.detector = detector
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            if self.generation is not None:
                self.verdicts = tuple(Verdict(pose.id, 'UNKNOWN', reason=str(exc))
                                      for pose in self.generation.candidates)
            status = f'UNKNOWN: {exc}'
        else:
            counts = Counter(collision_class(result) for result in self.verdicts)
            status = (f'backend={self.collision_backend} {counts.get("VALID", 0)}/{len(self.verdicts)} valid; '
                      f'{dict(sorted(counts.items()))}')
            reason = self.generation.fallback_reason
            if reason:
                status += f'; camera direction fallback: {reason}'
        if self.generation is not None and self.mode == 'BEST':
            candidates = self.generation.candidates
            ranked = self.ranked_goals(data)
            if ranked:
                best_id = ranked[0]['candidate_id']
                self.best_entry = next((pose, verdict) for pose, verdict in zip(candidates, self.verdicts)
                                       if pose.id == best_id)
        elif self.generation is not None and not versioned:
            with scene_timing.span('viewer_diversity_selection', **tags):
                self.diverse_indices = diverse_pose_indices(self.generation.candidates, self.opening_tcp)
        self.selected = next((i for i, (pose, _) in enumerate(self._eligible())
                              if previous is not None and pose.id == previous[0].id), 0)
        self._stabilize_selection(detector)
        if regenerate or status != self.last_status:
            logging.info('[GRASP COLLISION] %s', status)
            self.last_status = status

    def _stabilize_selection(self, detector):
        previous = self.stable_entry
        self.stable_entry = None
        if self.mode != 'STABLE' or detector is None:
            return
        entry = self.selected_entry()
        if entry is None:
            return
        self.stable_entry = entry
        pose, _ = entry
        if previous is None or previous[0].id != pose.id:
            return
        held = previous[0]
        center = self.generation.apple_center_world_m
        delta = held.fingertip_midpoint_world_m - center
        alignment = float(np.linalg.norm(delta))
        rotation_match = abs(float(held.quaternion_wxyz @ pose.quaternion_wxyz))
        if alignment >= .002 or rotation_match < np.cos(np.radians(3.) / 2):
            return
        # Keep the precise previously displayed geometry only when it passes
        # the very same collision checks on the newest observed cloud.
        verdict = detector.evaluate(held)
        if verdict.status == 'VALID':
            held = replace(held, fingertip_alignment_error_m=alignment,
                           midpoint_error_m=float(np.linalg.norm(held.midpoint_world_m - center)),
                           fingertip_depth_m=self.generation.apple_radius_m + float(delta @ held.feed_direction_world))
            self.stable_entry = held, verdict

    def summary(self):
        totals = Counter(collision_class(verdict) for verdict in self.verdicts)
        selected = self.selected_entry()
        shared = self.shared_status or {}
        if shared.get('state') in ('READY', 'PROCESSING'):
            totals['VALID'] = shared.get('valid_candidates', totals['VALID'])
        return dict(total_candidates=shared.get('candidate_grid') or len(self.verdicts),
                    counts={label: totals[label] for label in COLORS},
                    filter_status_counts=dict(Counter(v.status for v in self.verdicts)),
                    collision_query_backend=self.collision_backend,
                    mode=self.mode, displayed_candidates=len(self._shown()),
                    selected_candidate_id=None if self.hidden or selected is None else selected[0].id,
                    source_stamps=None if self.snapshot is None else self.snapshot.get('source_stamps'),
                    collision_config=asdict(self.config))

    def diagnostic_rows(self):
        if self.generation is None:
            return []
        shown = {pose.id for pose, _ in self._shown()}
        selected = self.summary()['selected_candidate_id']
        return [dict(candidate_id=pose.id, pose=asdict(pose), collision=asdict(verdict),
                     status=collision_class(verdict),
                     endpoint_collision=phase_collision(verdict.final_environment, verdict.final_apple),
                     approach_collision=phase_collision(verdict.approach_environment, verdict.approach_apple),
                     endpoint_min_distance_mm=millimeters(verdict.minimum_final_obstacle_distance_m),
                     approach_min_distance_mm=millimeters(verdict.minimum_sampled_approach_obstacle_distance_m),
                     approach_hit_distance_mm=millimeters(verdict.hit.obstacle_distance_m)
                     if verdict.hit is not None and verdict.hit.retreat_m > 0 else None,
                     failure_reason=verdict.reason or (verdict.hit.reason if verdict.hit is not None else None),
                     is_displayed=pose.id in shown, is_selected=pose.id == selected)
                for pose, verdict in zip(self.generation.candidates, self.verdicts)]

    def draw_hud(self, viewer, scene_valid, *, apple_held=False, playback_text=None, preview_text=None):
        summary = self.summary()
        lines = [f'Grasp candidates: {self.mode}' + (' (hidden)' if self.hidden else '')]
        if preview_text:
            lines.append(preview_text)
        if not scene_valid:
            if not preview_text:
                lines.append('Waiting for a valid observed scene')
            if apple_held:
                lines.append('APPLE_DISPLAY: LAST_VALID_SNAPSHOT')
        else:
            lines.append(f"Shown {summary['displayed_candidates']}/{summary['total_candidates']}    "
                         f"Selected #{summary['selected_candidate_id'] if summary['selected_candidate_id'] is not None else '--'}")
            if self.generation is not None:
                lines.append(f'Fitted apple diameter {self.generation.apple_radius_m * 2000:.1f} mm')
            if self.mode == 'BEST' and self.shared_status:
                lines.append(f"Passed gripper screen: {summary['counts']['VALID']}/{summary['total_candidates']}")
            else:
                labels = ('Valid', 'End', 'Approach', 'Unknown', 'Other')
                lines.append('  '.join(f'{label} {n}' for label, n in zip(labels, summary['counts'].values())))
            if self.mode == 'FIVE' and not self.hidden and self.diverse_indices:
                lines.append('  '.join(f'#{pose.id}' for pose in self.displayed_poses()))
            if not self.hidden and not summary['displayed_candidates']:
                lines.append('No valid grasp candidates' if self.mode in ('VALID', 'STABLE', 'BEST')
                             else 'No candidates in this mode')
            shown = self._shown()
            if not self.debug and any(verdict.status != 'VALID' for _, verdict in shown):
                lines.append('D: show rejected collision boxes')
            selected = shown[0] if shown else None
            if not self.hidden and selected is not None:
                pose, _ = selected
                lines.append(f'Tip depth {pose.fingertip_depth_m * 1000:.1f} mm  '
                             f'Tip alignment error {pose.fingertip_alignment_error_m * 1000:.2f} mm')
            if self.debug and not self.hidden and selected is not None:
                _, verdict = selected
                lines.extend((f'Endpoint env/apple: {verdict.final_environment}/{verdict.final_apple}',
                              f'Approach env/apple: {verdict.approach_environment}/{verdict.approach_apple}'))
                if verdict.hit is not None:
                    lines.append(f'{verdict.hit.geom}: {verdict.hit.reason}')
                    lines.append(f'Retreat {verdict.hit.retreat_m * 1000:.1f} mm, '
                                 f'hit gap {format_gap(verdict.hit.obstacle_distance_m)} mm')
                elif verdict.reason:
                    lines.append(verdict.reason)
        text = '\n'.join(lines)
        if (text, playback_text) != self.last_hud:
            overlays = [(mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, text, None)]
            if playback_text:
                overlays.append((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                 playback_text, None))
            viewer.set_texts(overlays if playback_text else overlays[0])
            self.last_hud = text, playback_text

    @staticmethod
    def _geom(scene, geom_type, size, position, matrix, color):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, geom_type, size, position, matrix.ravel(),
                           np.asarray(color, dtype=np.float32))
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1
        return geom

    def draw(self, scene, *, draw_apple_center=True):
        shown = self._shown()
        if not shown or scene.ngeom == scene.maxgeom:
            return
        identity = np.eye(3)
        if draw_apple_center:
            self._geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .004),
                       self.generation.apple_center_world_m, identity, [1., .78, .1, .45])
        for index, (pose, verdict) in enumerate(shown):
            style = collision_class(verdict)
            approach_line = style == 'APPROACH_COLLISION'
            boxes = self.boxes if style == 'VALID' or self.debug else ()
            if scene.maxgeom - scene.ngeom < len(boxes) + 3 + int(verdict.hit is not None) + approach_line:
                return
            active = index == 0
            rgb = COLORS[style]
            background_alpha = .36 if self.mode == 'FIVE' else .19
            color = [*rgb, .72 if active else background_alpha]
            for box in boxes:
                center, axes = box.world(pose)
                self._geom(scene, mujoco.mjtGeom.mjGEOM_BOX, box.half_size_m, center, axes, color)
            self._geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .0028 if active else .0015),
                       pose.fingertip_midpoint_world_m, identity, color)

            feed = pose.feed_direction_world
            end = pose.fingertip_midpoint_world_m - .008 * feed
            start = end - .06 * feed
            arrow = self._geom(scene, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), start, identity, color)
            mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, .002 if active else .0012, start, end)
            anchor = start - .01 * feed
            if self.opening_tcp is not None:
                # Fan out labels for the eight rolls sharing the same approach.
                anchor += .021 * (pose.rotation_world_from_tcp @ self.opening_tcp)
            label = self._geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .0015),
                               anchor, identity, color)
            label.label = (f'#{pose.id} {pose.tilt_deg:g}/{pose.azimuth_deg}/{pose.roll_deg} {style}'
                           f' E:{format_gap(verdict.minimum_final_obstacle_distance_m)}'
                           f' A:{format_gap(verdict.minimum_sampled_approach_obstacle_distance_m)}mm')
            if approach_line:
                pre = pose.fingertip_midpoint_world_m - self.config.approach_m * feed
                line = self._geom(scene, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), pre, identity, color)
                mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, 2. if active else 1.,
                                     pre, pose.fingertip_midpoint_world_m)
                if active:
                    line.label = 'approach path'
            if verdict.hit is not None:
                hit = self._geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .003 if active else .0015),
                                 np.asarray(verdict.hit.position_world_m), identity, color)
                if self.debug and active:
                    hit.label = verdict.hit.geom
