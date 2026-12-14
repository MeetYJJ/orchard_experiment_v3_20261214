"""RealSense D400 temporal filtering for the environment cloud."""
import pyrealsense2 as rs


class TemporalDepth:
    def __init__(self):
        self.to_disparity = rs.disparity_transform(True)
        self.temporal = rs.temporal_filter()
        self.temporal.set_option(rs.option.filter_smooth_alpha, .4)
        self.temporal.set_option(rs.option.filter_smooth_delta, 20)
        self.temporal.set_option(rs.option.holes_fill, 3)
        self.to_depth = rs.disparity_transform(False)

    def process(self, aligned_depth):
        disparity = self.to_disparity.process(aligned_depth)
        if disparity.profile.format() != rs.format.disparity32:
            raise RuntimeError('RealSense did not produce DISPARITY32 from aligned depth')
        depth = self.to_depth.process(self.temporal.process(disparity)).as_depth_frame()
        if (not depth or depth.profile.format() != rs.format.z16
                or depth.get_units() != aligned_depth.get_units()
                or depth.get_width() != aligned_depth.get_width()
                or depth.get_height() != aligned_depth.get_height()):
            raise RuntimeError('Temporal filter did not preserve the aligned Z16 depth geometry')
        return depth
