#!/usr/bin/env python3
from collections import defaultdict
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import sys

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM / 'moveit')]
import time

import scene_timing
from moveit.prepare_grasp_request import prepare
from resident_perception import Resident
from scene_versions import read_ready

stages = defaultdict(list)
original_span = scene_timing.span

@contextmanager
def measured(name, **tags):
    begin = time.perf_counter()
    with original_span(name, **tags) as row:
        yield row
    stages[name].append((time.perf_counter()-begin)*1000)

scene_timing.span = measured
paths = [Path(name) for name in sys.argv[1:3]]
rows = []
def phase(label, routine):
    stages.clear()
    begin = time.perf_counter()
    result = routine()
    rows.append((label,'total', (time.perf_counter()-begin)*1000))
    rows.extend((label,name,sum(values)) for name, values in stages.items())
    return result

old = phase('archive_click_rebuild', lambda: prepare(*paths, replay=True))
resident = phase('resident_model_initialization', lambda: Resident(replay=True))
resident.reset(1, 'replay')
scene, joints = [json.loads(path.read_text()) for path in paths]
phase('resident_background_update', lambda: resident.update(scene, joints))
cache = phase('gui_cache_read', lambda: read_ready(1, allow_replay=True))
assert old['candidate_grid_size'] == cache['candidate_grid_size'] == 136
assert {g['candidate_id'] for g in old['goals']} == {g['candidate_id'] for g in cache['goals']}
assert old['validation_input']['collision_scene_sha256'] == cache['validation_input']['collision_scene_sha256']
new_stamp = scene['source_stamps'][0] + 1
static = dict(scene, source_stamps=[new_stamp, new_stamp], source_transforms={
    name: dict(tf, stamp=new_stamp) for name, tf in scene['source_transforms'].items()})
phase('resident_same_geometry', lambda: resident.update(static, joints))
assert resident.cache['scene_version'] == cache['scene_version'] and len(resident.window) == 2
resident.reset(2, 'new-id')
assert len(resident.window) == 0 and resident.cache is None
try:
    read_ready(2, allow_replay=True)
except ValueError:
    pass
else:
    raise AssertionError('A previous apple leaked into a new selection')
# Preserve the valid archived cache for the explicit replay integration mode.
resident.reset(1, 'replay')
resident.update(scene, joints)
with Path(sys.argv[3]).open('w', newline='') as f:
    writer=csv.writer(f)
    writer.writerow(('source','phase','ms'))
    writer.writerows(rows)
for row in rows:
    print(*row)
