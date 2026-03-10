from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from sim_control_algorithms.context import GuidanceContext
from sim_core.math_utils import clamp
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)

@dataclass
class OlegParams:
	pitch_deg: float = 35.0
	command_smoothing: float = 0.05  # 0=no smoothing, 1=only previous command (EMA weight for new value)

class OlegController:
	def __init__(self, params: OlegParams | None = None, *, context: GuidanceContext | None = None):
		self.params = params or OlegParams()
		self.context = context
        if context:
            context.apply_guidance_overrides_to(self.params)
            cam = context.config.camera
            self._half_width = float(cam.resolution[0]) / 2.0
            self._half_height = float(cam.resolution[1]) / 2.0
            self._tan_hfov = math.tan(math.radians(cam.fov_h_deg) / 2.0)
            self._tan_vfov = math.tan(math.radians(cam.fov_v_deg) / 2.0)
        else:
            self._half_width = self._half_height = 1.0
            self._tan_hfov = self._tan_vfov = 1.0

        self.init_pid()

    def init_pid(self):
        self.prev_horizontal_angle = None
        self.prev_vertical_angle_world = None
        self.prev_los = None
        self.prev_los_rate = None
        self.los_rate_integral = 0
        self.vertical_angle_integral = 0

	def compute_command(
        self,
        camera_measurement: CameraMeasurement,
        compass_measurement: CompassMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> InterceptorCommand:
        _ = (compass_measurement, attitude_measurement, target_state, dt)
    	if not camera_measurement.valid or not camera_measurement.in_frame:
    		hover = self._hover_command()
            self._prev_command = hover
            self._prev_radius = None
            self._ambush_mode = False
            return hover

        horizontal_angle = (camera_measurement.horizontal_angle)
        vertical_angle_world = (camera_measurement.vertical_angle + interceptor_state.pitch - self._camera_pitch_rad)

        prev_horizontal = self.prev_horizontal_angle
        prev_vertical_world = self.prev_vertical_angle_world


        # LOS with respect to velocity, which is backwards
        prev_los = self.prev_los or 0.0
        prev_los_rate = self.prev_los_rate or 0.0
        
        los = math.pi - horizontal_angle
        los_rate = (los - prev_los) / dt if self.prev_los is not None else 0.0
        los_rate_dot = (los_rate - prev_los_rate) / dt if self.prev_los_rate is not None else 0.0   # very noisy!
        self.los_rate_integral += los_rate * dt   # unnecessary? Just LOS actually.
        
        vertical_error = vertical_angle_world / math.radians(19)     # normalize by FOV to [-1, 1] (approximately)
        self.vertical_angle_integral += vertical_error * dt

        if prev_horizontal is not None and prev_vertical_world is not None:




        self.prev_horizontal_angle = horizontal_angle
        self.prev_vertical_angle_world = vertical_angle_world
        self.prev_los = los
        self.prev_los_rate = los_rate

        return InterceptorCommand(
            pitch=self._pitch_bias,
            roll=0.0,
            yaw_rate=yaw_rate_cmd,
            throttle=self.params.hover_throttle,
        )


    def _hover_command(self) -> InterceptorCommand:
        return InterceptorCommand(
            pitch=self._pitch_bias,
            roll=0.0,
            yaw_rate=0.0,
            throttle=self.params.hover_throttle,
        )
