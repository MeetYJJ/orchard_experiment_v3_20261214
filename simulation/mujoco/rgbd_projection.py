"""Batch RealSense deprojection; no camera device is opened by this module."""
import numpy as np


class AlignedDepthProjector:
    def __init__(self, sdk):
        self.sdk=sdk
        self.pointcloud=sdk.pointcloud()
        self.key=None
        self.rays=None
        self.grid=None
        self.mode='uninitialized'
        self.error=''

    @staticmethod
    def calibration(intrinsics):
        return (intrinsics.width,intrinsics.height,intrinsics.fx,intrinsics.fy,
                intrinsics.ppx,intrinsics.ppy,str(intrinsics.model),tuple(intrinsics.coeffs))

    def begin(self, depth_frame, intrinsics, shape):
        self.grid=None;self.error=''
        key=self.calibration(intrinsics)
        if key!=self.key:
            self.key=key
            self.rays=np.full(tuple(shape)+(3,),np.nan,np.float32)
        try:
            actual=depth_frame.profile.as_video_stream_profile().intrinsics
            if self.calibration(actual)!=key:
                raise ValueError('Aligned depth/color intrinsics differ; using supplied color-intrinsic rays')
            # SDK performs calibrated distortion correction and metric depth
            # scaling in C++, once for the complete aligned depth frame.
            points=self.pointcloud.calculate(depth_frame)
            grid=np.asanyarray(points.get_vertices()).view(np.float32).reshape(tuple(shape)+(3,))
            self.grid=grid.copy()
            self.mode='sdk_batch'
        except (RuntimeError,ValueError,AttributeError) as exc:
            self.mode='cached_sdk_rays';self.error=str(exc)

    def selected(self, rows, columns, depth_m, intrinsics):
        if self.grid is not None:return self.grid[rows,columns].copy()
        # For an unusual profile mismatch, preserve the original calibration
        # exactly. Each pixel's unit-depth SDK ray is calculated only once.
        missing=~np.isfinite(self.rays[rows,columns,0])
        for row,column in zip(rows[missing],columns[missing]):
            self.rays[row,column]=self.sdk.rs2_deproject_pixel_to_point(
                intrinsics,[int(column),int(row)],1.)
        return self.rays[rows,columns]*depth_m[:,None]
