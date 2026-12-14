from datetime import datetime


LEVEL_COLORS = {
    "INFO": "#304050",
    "WARNING": "#c26b00",
    "ERROR": "#c62828",
    "SUCCESS": "#16833b",
    "ROBOT": "#1565c0",
    "VISION": "#6a4fb3",
    "GRASP": "#00796b",
}

LEVEL_NAMES = {
    "INFO": "信息",
    "WARNING": "警告",
    "ERROR": "错误",
    "SUCCESS": "成功",
    "ROBOT": "机械臂",
    "VISION": "视觉",
    "GRASP": "抓取",
}


def format_log_html(level, message):
    level = str(level).upper()
    timestamp = datetime.now().strftime("%H:%M:%S")
    color = LEVEL_COLORS.get(level, LEVEL_COLORS["INFO"])
    escaped = (
        str(message)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    display_level = LEVEL_NAMES.get(level, level)
    return (
        '<span style="color:#66707a">[{0}]</span> '
        '<span style="color:{1};font-weight:600">[{2}]</span> {3}'
    ).format(timestamp, color, display_level, escaped)
