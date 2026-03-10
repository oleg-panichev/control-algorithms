from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from sim_control_algorithms.context import GuidanceContext
from sim_control_algorithms.error_scaler import TimeWeightedErrorScaler
from sim_core.math_utils import body_to_world_matrix, clamp, quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)


@dataclass
class VisualBearingParams:
    """Gains for a visual-only bearing alignment controller."""

    # Roll PID coefficients
    roll_kp: float = 10
    roll_ki: float = 0.0
    roll_kd: float = 0 #5.8

    # Yaw PID coefficients
    yaw_kp: float = -0.015 #0.45
    yaw_ki: float = 0
    yaw_kd: float = 0

    # Throttle PID coefficients
    throttle_kp: float = 1.35
    throttle_ki: float = 0.0
    throttle_kd: float = 0.2

    pitch_deg: float = 35.0
    max_yaw_rate_deg: float = 70.0
    max_roll_deg: float = 40.0
    hover_throttle: float = 0.0
    contact_horizon_s: float = 10.0
    contact_scale_max: float = 1.5


class VisualBearingController:
    """Hold constant pitch while aligning yaw/roll/throttle purely from camera angles."""

    def __init__(self, params: VisualBearingParams | None = None, *, context: GuidanceContext | None = None):
        self.params = params or VisualBearingParams()
        self.context = context
        self._camera_pitch_rad = context.camera_pitch_rad if context else 0.0
        if context:
            context.apply_guidance_overrides_to(self.params)
        self._pitch_cmd = math.radians(self.params.pitch_deg)
        # self.t_go = 15
        self._error_scaler = TimeWeightedErrorScaler(
            horizon_s=self.params.contact_horizon_s,
            max_scale=self.params.contact_scale_max,
            min_scale=1.0,
        )
        self.init_pid()

    def init_pid(self):
        self.prev_horizontal_angle = None
        self.prev_vertical_angle = None
        self.horizontal_angle_integral = 0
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
        _ = (compass_measurement, target_state)
        scale = self._error_scaler.scale_factor(camera_measurement, dt)

        if (
            not camera_measurement.in_frame
            or camera_measurement.direction is None
            or not attitude_measurement.valid
        ):
            self.init_pid()
            return InterceptorCommand(
                attitude=quat_from_euler(0.0, self._pitch_cmd, 0.0),
                yaw_rate=0.0,
                throttle=self.params.hover_throttle
            )

        # horizontal_angle, vertical_angle = self._compensated_angles(camera_measurement, interceptor_state)
        horizontal_angle, vertical_angle = self._level_direction_angles(attitude_measurement, camera_measurement.direction, self._camera_pitch_rad)
        horizontal_angle *= scale
        vertical_angle *= scale

        self.horizontal_angle_integral += horizontal_angle * dt
        self.vertical_angle_integral += vertical_angle * dt

        prev_horizontal = self.prev_horizontal_angle
        prev_vertical = self.prev_vertical_angle

        if prev_horizontal is not None and prev_vertical is not None:
            horizontal_error = horizontal_angle
            vertical_error = vertical_angle

            K = 1 #0.5
            horizontal_error = K * horizontal_angle + (1 - K) * prev_horizontal
            vertical_error = K * vertical_angle + (1 - K) * prev_vertical

            max_roll = math.radians(self.params.max_roll_deg)
            roll_cmd = (
                self.params.roll_kp * horizontal_error + 
                self.params.roll_ki * self.horizontal_angle_integral +
                self.params.roll_kd * (horizontal_error - prev_horizontal)/dt
            )
            # roll_cmd = self.t_go * self.t_go * roll_cmd
            roll_cmd = clamp(roll_cmd, -max_roll, max_roll)

            max_yaw_rate = math.radians(self.params.max_yaw_rate_deg)
            yaw_rate = (
                self.params.yaw_kp * horizontal_error + 
                self.params.yaw_ki * self.horizontal_angle_integral +
                self.params.yaw_kd * (horizontal_error - prev_horizontal)/dt
            )
            # yaw_rate = self.t_go * self.t_go * yaw_rate
            yaw_rate = clamp(yaw_rate, -max_yaw_rate, max_yaw_rate)

            throttle = self.params.hover_throttle + (
                self.params.throttle_kp * vertical_error +
                self.params.throttle_ki * self.vertical_angle_integral + 
                self.params.throttle_kd * (vertical_error - prev_vertical)/dt
            )
            # throttle = self.t_go * self.t_go * throttle
            throttle = clamp(throttle, -1.0, 1.0)
        else:
            roll_cmd = 0
            yaw_rate = 0
            throttle = self.params.hover_throttle

        self.prev_horizontal_angle = horizontal_angle
        self.prev_vertical_angle = vertical_angle

        # if self.t_go > 1:
        #     self.t_go -= dt
        # if self.t_go < 1:
        #     self.t_go = 1

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, self._pitch_cmd, roll_cmd),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )

    def _compensated_angles(
        self, camera_measurement: CameraMeasurement, attitude_measurement: ArdupilotAttitudeMeasurement, interceptor_state: KinematicState
    ) -> tuple[float, float]:
        """Undo camera pitch and the measured roll/pitch to recover Earth-frame LOS angles."""
        # TODO: Remove interceptor_state from arguments after debug and verification that everything is ok here.
        h = camera_measurement.horizontal_angle or 0.0
        v = camera_measurement.vertical_angle or 0.0

        cos_v = math.cos(v)
        cam_x = cos_v * math.cos(h)
        cam_y = cos_v * math.sin(h)
        cam_z = -math.sin(v)

        print(f"pitch real:\t{interceptor_state.pitch:.4f}, pitch measured:\t{attitude_measurement.pitch:.4f}, roll real:\t{interceptor_state.roll:.4f}, roll measured:\t{attitude_measurement.roll:.4f}")

        # print(f"{self._camera_pitch_rad=}")
        # print(f"{attitude_measurement.attitude=}")

        cos_cam_p = math.cos(self._camera_pitch_rad)
        sin_cam_p = math.sin(self._camera_pitch_rad)
        body_x = cos_cam_p * cam_x - sin_cam_p * cam_z
        body_y = cam_y
        body_z = sin_cam_p * cam_x + cos_cam_p * cam_z

        # roll = interceptor_state.roll
        roll = attitude_measurement.roll
        cos_r = math.cos(roll)
        sin_r = math.sin(roll)
        level_y = cos_r * body_y + sin_r * body_z
        level_z = -sin_r * body_y + cos_r * body_z
        level_x = body_x

        # pitch = interceptor_state.pitch
        pitch = attitude_measurement.pitch
        cos_p = math.cos(pitch)
        sin_p = math.sin(pitch)
        level_x2 = cos_p * level_x - sin_p * level_z
        level_z2 = sin_p * level_x + cos_p * level_z
        level_y2 = level_y

        horiz = math.atan2(level_y2, level_x2)
        vert = math.atan2(-level_z2, level_x2)
        return horiz, vert

    @staticmethod
    def _level_direction_angles(interceptor_attitude, camera_direction: np.ndarray, camera_pitch_rad: float) -> tuple[float, float]:
        """
        Convert camera-reported direction to horizontal/vertical angles in level (horizon) frame.
        Undo camera pitch and interceptor roll/pitch.
        Return (horizontal_angle_rad, vertical_angle_rad).
        """
        camera_to_body_mat = body_to_world_matrix(0.0, camera_pitch_rad, 0.0)
        body_to_level_mat = body_to_world_matrix(interceptor_attitude.roll, interceptor_attitude.pitch, 0.0)
        level_direction = body_to_level_mat @ camera_to_body_mat @ camera_direction
        horizontal_angle = math.atan2(level_direction[1], level_direction[0])
        vertical_angle = math.atan2(-level_direction[2], level_direction[0])
        return horizontal_angle, vertical_angle
