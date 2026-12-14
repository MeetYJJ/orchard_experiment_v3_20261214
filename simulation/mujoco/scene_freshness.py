"""Same-host scene age; ROS timestamps remain diagnostic."""
import time


class SceneError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code=code


def scene_age(scene, now_monotonic=None, now_wall=None):
    if 'received_monotonic' in scene:
        now=time.monotonic() if now_monotonic is None else now_monotonic
        return now-float(scene['received_monotonic'])
    # Compatibility for old snapshots and offline fixtures.
    now=time.time() if now_wall is None else now_wall
    return now-float(scene['received_wall'])
