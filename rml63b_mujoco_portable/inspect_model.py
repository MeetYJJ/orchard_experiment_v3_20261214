"""Headless contract check for the bundled RML63-B MuJoCo model."""
from pathlib import Path

import mujoco


MODEL = Path(__file__).resolve().parent / "rml63b.xml"
EXPECTED_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
EXPECTED_ACTUATORS = tuple(f"position_joint{i}" for i in range(1, 7))


def names(model, object_type, count):
    return tuple(mujoco.mj_id2name(model, object_type, i) for i in range(count))


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    joints = names(model, mujoco.mjtObj.mjOBJ_JOINT, model.njnt)
    actuators = names(model, mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "robot_end")
    if joints != EXPECTED_JOINTS:
        raise RuntimeError(f"unexpected joints: {joints}")
    if actuators != EXPECTED_ACTUATORS:
        raise RuntimeError(f"unexpected actuators: {actuators}")
    if tcp_id < 0:
        raise RuntimeError("robot_end site is missing")
    print(f"loaded: {MODEL}")
    print("model: RealMan RML63-B")
    print(f"joints: {joints}")
    print(f"actuators: {actuators}")
    print(f"robot_end site id: {tcp_id}")
    print(f"timestep: {model.opt.timestep} s")


if __name__ == "__main__":
    main()
