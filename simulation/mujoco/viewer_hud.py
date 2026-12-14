"""Translate messages at the native MuJoCo font boundary."""
from functools import lru_cache
import logging
import re


TRANSLATIONS = {
    '后台进程已退出': 'CANDIDATE_PRODUCER_STOPPED',
    '正在加载碰撞模型': 'LOADING_COLLISION_MODEL',
    '请选择苹果': 'SELECT_AN_APPLE',
    '等待确认目标后的点云': 'WAITING_FOR_POST_CONFIRMATION_CLOUD',
    '等待选中苹果的同帧观测': 'WAITING_FOR_SYNCHRONIZED_TARGET_OBSERVATION',
    '等待已确认苹果的新场景': 'WAITING_FOR_CONFIRMED_TARGET_SCENE',
    '等待本次确认的已验证候选': 'WAITING_FOR_VALID_SNAPSHOT',
    '等待当前目标的已验证观测': 'WAITING_FOR_VERIFIED_OBSERVATION',
    '视觉观测流已中断': 'OBSERVATION_STREAM_INTERRUPTED',
    '已验证候选快照已过期': 'SNAPSHOT_EXPIRED',
    '所选快照已过期或已清理': 'SNAPSHOT_EXPIRED_OR_REMOVED',
    '检查新场景和抓取候选': 'CHECKING_NEW_SCENE_AND_CANDIDATES',
    '场景与已确认苹果 ID 不同': 'CONFIRMED_TARGET_MISMATCH',
    '候选与当前确认请求或苹果 ID 不匹配': 'REQUEST_OR_TARGET_MISMATCH',
    '候选与当前感知进程或确认目标不一致': 'PRODUCER_OR_TARGET_MISMATCH',
    '等待新的六轴反馈': 'WAITING_FOR_JOINT_FEEDBACK',
    '六轴反馈无效': 'INVALID_JOINT_FEEDBACK',
    '目标和环境点云没有同帧对齐': 'CLOUD_TIMESTAMP_MISMATCH',
    '点云与六轴反馈未同步': 'CLOUD_JOINT_TIMESTAMP_MISMATCH',
    '缺少对应时刻的有效 TF': 'TRANSFORM_MISSING_AT_CAPTURE',
    '场景桥接缺少该帧的 camera_link → base_link 变换，等待新场景': 'WAITING_FOR_CAMERA_TO_BASE_TRANSFORM',
    '场景桥接正在等待同帧苹果和环境点云': 'WAITING_FOR_MATCHED_TARGET_AND_OBSTACLE_CLOUDS',
    '约束球体后的观测残差超过 5 mm，未接受几何补全': 'APPLE_FIT_RESIDUAL_EXCEEDS_5_MM',
    '观测地面坐标系/法向无效': 'INVALID_GROUND_FRAME_OR_NORMAL',
    '新观测证实苹果已改变或丢失': 'TARGET_CHANGED_OR_MISSING',
    '已选候选未通过新场景的碰撞复核': 'CANDIDATE_FAILED_NEW_SCENE_COLLISION_CHECK',
}


@lru_cache(maxsize=128)
def ascii_hud(text):
    if text is None:
        return None
    for source, label in TRANSLATIONS.items():
        text = text.replace(source, label)
    if re.search(r'[^\x20-\x7e\n]', text):
        logging.info('[VIEWER DETAIL] %s', text.replace('\n', ' | '))
        text = re.sub(r'[^\x20-\x7e\n]+', '[see log]', text)
    return text


class AsciiHud:
    def __init__(self, viewer):
        self.viewer = viewer

    def set_texts(self, texts):
        def convert(overlay):
            font, corner, first, second = overlay
            return font, corner, ascii_hud(first), ascii_hud(second)

        self.viewer.set_texts([convert(row) for row in texts] if isinstance(texts, list) else convert(texts))
