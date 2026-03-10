from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import math

from sim_core.config import ScenarioConfig, _update_dataclass
from sim_control_algorithms.context import GuidanceContext
from sim_control_algorithms.error_scaler import TimeWeightedErrorScaler
from sim_core.math_utils import clamp, quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)


@dataclass
class VisualYawParams:
    """"""

    # LOS PID coefficients
    los_kp: float = 50.0
    los_ki: float = 0.0 
    los_kd: float = 0.0 

    # Throttle PID coefficients
    throttle_kp: float = 5.0
    throttle_ki: float = 0.0
    throttle_kd: float = 0.0


    pitch_deg: float = 35.0
    roll_deg: float = 0.0
    max_yaw_rate_deg: float = 10.0
    hover_throttle: float = 0.0
    contact_horizon_s: float = 25.0
    contact_scale_max: float = 1.5

class VisualYawController:
    """
    Hold constant pitch while aligning yaw using camera angles.
    - Maintain visual contact
    """

    def __init__(self, params: VisualYawParams | None = None, *, context: GuidanceContext | None = None):
        self.params = params or VisualYawParams()
        self.context = context
        # Apply parameter overrides from YAML scenario config
        if context: 
            context.apply_guidance_overrides_to(self.params)

        self._camera_pitch_rad = context.camera_pitch_rad if context else 0.0
        self._pitch_cmd = math.radians(self.params.pitch_deg)
        self._roll_cmd = math.radians(self.params.roll_deg)
        # self.t_go = 15
        self._error_scaler = TimeWeightedErrorScaler(
            horizon_s=self.params.contact_horizon_s,
            max_scale=self.params.contact_scale_max,
            min_scale=1.0,
        )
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
        _ = compass_measurement
        max_yaw_rate = math.radians(self.params.max_yaw_rate_deg)

        scale = self._error_scaler.scale_factor(camera_measurement, dt)

        if not camera_measurement.in_frame or camera_measurement.horizontal_angle is None:
            self.init_pid()
            return InterceptorCommand(
                attitude=quat_from_euler(0.0, self._pitch_cmd, self._roll_cmd),
                yaw_rate=0.0,
                throttle=self.params.hover_throttle
            )

        ## Assuming no roll
        horizontal_angle = camera_measurement.horizontal_angle
        pitch_angle = attitude_measurement.pitch if attitude_measurement.valid else interceptor_state.pitch
        vertical_angle_world = (camera_measurement.vertical_angle + pitch_angle + self._camera_pitch_rad)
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
            yaw_rate = (
                self.params.los_kp * los_rate + 
                self.params.los_ki * self.los_rate_integral +
                self.params.los_kd * los_rate_dot
            )
            # print(f"(t={interceptor_state.t:.2f})LOS rate: {los_rate:.3f}. Yaw rate: {yaw_rate:.3f}. Horizontal angle: {horizontal_angle:.3f}")

            if abs(horizontal_angle) > math.radians(20):
                yaw_rate = 0
            else:
                yaw_rate = clamp(yaw_rate, -max_yaw_rate, max_yaw_rate)

            # print(f"vertical_error: {vertical_error}, vertical_angle_world: {vertical_angle_world}, camera_measurement.vertical_angle: {camera_measurement.vertical_angle}, interceptor_state.pitch: {interceptor_state.pitch}")
            throttle = self.params.hover_throttle + (
                self.params.throttle_kp * vertical_error +
                self.params.throttle_ki * self.vertical_angle_integral + 
                self.params.throttle_kd * (vertical_error - prev_vertical_world)/dt
            )
            throttle = clamp(throttle, -1.0, 1.0)
        else:
            yaw_rate = 0
            throttle = self.params.hover_throttle

        self.prev_horizontal_angle = horizontal_angle
        self.prev_vertical_angle_world = vertical_angle_world
        self.prev_los = los
        self.prev_los_rate = los_rate

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, self._pitch_cmd, self._roll_cmd),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )
