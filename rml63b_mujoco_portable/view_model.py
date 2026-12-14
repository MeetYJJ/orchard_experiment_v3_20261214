"""Open the bundled RML63-B model in the interactive MuJoCo viewer."""
from pathlib import Path

import mujoco
import mujoco.viewer


MODEL = Path(__file__).resolve().parent / "rml63b.xml"


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
