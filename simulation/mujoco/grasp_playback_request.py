"""Local file handoff for a GUI-authorized simulation session."""

import json
import os
from pathlib import Path
import tempfile

RUNTIME = Path(os.environ.get('ORCHARD_SCENE_RUNTIME',
                              Path(__file__).resolve().parent / 'runtime' / 'versioned')).resolve()
GUI_PLAN = RUNTIME / 'mujoco_gui_plan.json'
REQUEST = RUNTIME / 'gui_grasp_playback_request.json'
STATUS = RUNTIME / 'gui_grasp_playback_status.json'
ACCEPT_TIMEOUT_S = 30
PLAYBACK_TIMEOUT_S = 300


def read_message(path):
    try:
        message = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return message if isinstance(message, dict) else {}


def write_message(path, message):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(message, stream, allow_nan=False)
            stream.flush()
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
