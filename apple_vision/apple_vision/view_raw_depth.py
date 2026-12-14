"""Preview the D435i's unaligned Z16 depth stream."""
import argparse

import cv2
import numpy as np
import pyrealsense2 as rs


def depth_preview(raw, scale, near, far):
    normalized = np.clip((raw.astype(np.float32) * scale - near) / (far - near), 0, 1)
    preview = cv2.applyColorMap(np.rint(normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    preview[raw == 0] = 0
    return preview


def show_depth(read_frame, scale, near, far):
    window = 'RealSense raw depth (Z16)'
    while True:
        raw = read_frame()
        if raw is None:
            continue
        cv2.imshow(window, depth_preview(raw, scale, near, far))
        if (cv2.waitKey(1) & 0xff) in (27, ord('q')):
            break
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break


def v4l2_preview(path):
    width, height = 640, 480
    capture = cv2.VideoCapture(path, cv2.CAP_V4L2)
    try:
        if not capture.isOpened():
            raise RuntimeError('无法打开 {}，请检查设备权限及占用情况'.format(path))
        z16 = cv2.VideoWriter_fourcc('Z', '1', '6', ' ')
        capture.set(cv2.CAP_PROP_FOURCC, z16)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, 30)
        capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        actual_format = (int(capture.get(cv2.CAP_PROP_FOURCC)),
                         int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if actual_format != (z16, width, height):
            raise RuntimeError('{} 未提供 640x480 Z16 深度模式'.format(path))

        def read_frame():
            ok, raw = capture.read()
            if not ok:
                raise RuntimeError('{} 无法读取 Z16 帧'.format(path))
            if raw.dtype == np.uint16 and raw.shape == (height, width):
                return raw
            if raw.dtype == np.uint8 and raw.shape in ((1, width * height * 2),
                                                        (height, width * 2), (height, width, 2)):
                return np.ascontiguousarray(raw).view('<u2').reshape(height, width)
            raise RuntimeError('视频节点返回的深度布局异常：{} {}'.format(raw.dtype, raw.shape))

        print('V4L2 Z16 640x480, {}. 伪彩色范围 150–1200 原始单位，黑色表示无效。Q/Esc 退出。'.format(path),
              flush=True)
        show_depth(read_frame, 1., 150., 1200.)
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--serial', help='RealSense camera serial number')
    source.add_argument('--video', help='Read Z16 directly from a V4L2 node, e.g. /dev/video22')
    parser.add_argument('--near', type=float, default=0.15, help='SDK preview near range (m)')
    parser.add_argument('--far', type=float, default=1.20, help='SDK preview far range (m)')
    args = parser.parse_args()
    if args.video:
        v4l2_preview(args.video)
        return
    if not np.isfinite([args.near, args.far]).all() or not 0 <= args.near < args.far:
        parser.error('display range must satisfy 0 <= near < far')

    context = rs.context()
    devices = context.query_devices()
    serials = [device.get_info(rs.camera_info.serial_number) for device in devices]
    if not serials:
        raise RuntimeError('RealSense SDK 未枚举到可访问设备；可用 --video 检查 V4L2 深度节点')
    if args.serial and args.serial not in serials:
        raise RuntimeError('SDK 未枚举序列号 {}，当前设备：{}'.format(args.serial, ', '.join(serials)))
    pipeline = rs.pipeline(context)
    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    try:
        device = profile.get_device()
        scale = device.first_depth_sensor().get_depth_scale()
        print('Z16 640x480 @30 FPS, serial={}, scale={:.6g} m/unit, display {:.2f}-{:.2f} m. Q/Esc quits.'
              .format(device.get_info(rs.camera_info.serial_number), scale, args.near, args.far), flush=True)
        def read_frame():
            frame = pipeline.wait_for_frames(3000).get_depth_frame()
            return np.asanyarray(frame.get_data()) if frame else None

        show_depth(read_frame, scale, args.near, args.far)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, cv2.error) as exc:
        raise SystemExit('RealSense depth preview: {}'.format(exc)) from exc
