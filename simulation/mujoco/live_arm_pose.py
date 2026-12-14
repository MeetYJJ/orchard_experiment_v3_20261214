"""Read the bridge’s latest measured arm pose without a ROS dependency."""
import json
import time

import numpy as np

from scene_versions import ARM


class LiveArmPose:
    def __init__(self, model, data, path=None):
        self.data = data
        self.path = path if path is not None else ARM
        self.names = ['joint{}'.format(index) for index in range(1, 7)]
        joints = [model.joint(name).id for name in self.names]
        self.qpos_addresses = model.jnt_qposadr[joints]
        self.qvel_addresses = model.jnt_dofadr[joints]
        self.next_poll = 0.
        self.receiving = None
        self.positions = None

    def poll(self, *, apply=True, slew_rad=None):
        now = time.monotonic()
        if now >= self.next_poll:
            self.next_poll = now + .1
            self.positions = None
            try:
                state = json.loads(self.path.read_text())
                age = now - float(state['received_monotonic'])
                candidate = np.asarray(state['positions_rad'], dtype=float)
                if (0 <= age <= 1.0 and state['joint_names'] == self.names
                        and candidate.shape == (6,) and np.isfinite(candidate).all()):
                    self.positions = candidate
            except (OSError, KeyError, ValueError, TypeError):
                pass
            receiving = self.positions is not None
            if receiving != self.receiving:
                status = '收到实机关节反馈' if receiving else '暂无有效实机关节状态，保持当前姿态'
                print('[LIVE ARM] ' + status, flush=True)
            self.receiving = receiving
        if apply and self.receiving:
            if slew_rad is None:
                self.data.qpos[self.qpos_addresses] = self.positions
            else:
                delta = self.positions - self.data.qpos[self.qpos_addresses]
                self.data.qpos[self.qpos_addresses] += np.clip(delta, -slew_rad, slew_rad)
            self.data.qvel[self.qvel_addresses] = 0.
        return self.receiving is True
