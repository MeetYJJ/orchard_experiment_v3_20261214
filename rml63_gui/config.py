from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_SCRIPT = PROJECT_ROOT / "setup_env.sh"
VISION_SCRIPT = PROJECT_ROOT / "run_vision.sh"
ARM_SCRIPT = PROJECT_ROOT / "run_arm_stack.sh"

ARM_CONFIG = Path(
    str(PROJECT_ROOT / "orchard_picker/config/picker_params.yaml")
)
VISION_CONFIG = Path(
    str(PROJECT_ROOT / "apple_vision/config/apple_detector.yaml")
)
URDF_PATH = (
    PROJECT_ROOT
    / "rm_63_b_description"
    / "urdf"
    / "rm_63_b_description.urdf"
)

CAMERA_SERIAL = "908212070350"
ROBOT_HOST = "192.168.1.18"
ROBOT_PORT = 8080

ROBOT_STATE_SERVICE = "/rm_json_bridge/get_arm_state"
ROBOT_CONNECTED_TOPIC = "/rm_json_bridge/connected"
PICK_STATE_TOPIC = "/pick_task_manager/state"
PICK_ACTIVE_TOPIC = "/pick_task_manager/active"
PICK_TARGET_BASE_TOPIC = "/pick_task_manager/target_base"
ANNOTATED_IMAGE_TOPIC = "/apple/annotated_image"
TARGET_INFO_TOPIC = "/apple/target_info"
APPLE_POSITIONS_TOPIC = "/apple_positions"
SELECT_TARGET_ID_TOPIC = "/apple/select_target_id"

PICK_SERVICE = "/pick_task_manager/run_once"
AUTO_PICK_SERVICE = "/pick_task_manager/auto_pick"
SELECTED_PICK_SERVICE = "/pick_task_manager/pick_apple"
HOME_SERVICE = "/pick_task_manager/home"
STOP_SERVICE = "/pick_task_manager/abort"
