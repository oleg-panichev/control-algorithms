from __future__ import annotations

from dataclasses import dataclass
import math

from sim_core.math_utils import clamp, quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)
from sim_control_algorithms.context import GuidanceContext
from sim_control_algorithms.error_scaler import TimeWeightedErrorScaler


@dataclass
class VisualPursuitParams:
    """Tunables for the vision-based pursuit law."""

    forward_pitch_deg: float = -12.0  # nose-down to drive forward
    roll_kp: float = 1.2              # convert camera angle to roll setpoint
    yaw_kp: float = 0.35
    throttle_kp: float = 0.35
    max_tilt_deg: float = 25.0
    max_yaw_rate_deg: float = 60 #45.0
    camera_pitch_override_deg: float | None = None
    contact_horizon_s: float = 10.0
    contact_scale_max: float = 1.2


class VisualPursuitController:
    """Lean-and-steer pursuit that keeps the target centered in the camera."""

    def __init__(self, params: VisualPursuitParams | None = None, *, context: GuidanceContext | None = None):
        """Build the controller with optional scenario context.

        Parameters
        ----------
        params:
            Gain/limit settings. Defaults keep the quad leaning forward and
            using raw camera angles as proportional errors.
        context:
            Gives access to scenario-dependent settings such as the actual
            camera mounting pitch so throttle biases can respect hardware.
        """
        self.params = params or VisualPursuitParams()
        self.context = context
        self._camera_pitch_rad = self._resolve_camera_pitch()
        self.time = 0
        self._error_scaler = TimeWeightedErrorScaler(
            horizon_s=self.params.contact_horizon_s,
            max_scale=self.params.contact_scale_max,
            min_scale=1.0,
        )

    def compute_command(
        self,
        camera_measurement: CameraMeasurement,
        compass_measurement: CompassMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> InterceptorCommand:
        """Map camera angles to pitch/roll/yaw/throttle commands.

        The camera horizontal angle is treated as a yaw-line-of-sight error.
        Rolling in the opposite direction slews the camera toward the target
        while yaw-rate commands keep the nose pointed at it. The vertical angle
        is compared against the mount pitch to bias throttle: looking above the
        boresight means climb, below means descend.
        """
        _ = (compass_measurement, attitude_measurement, interceptor_state, target_state, dt)
        self.time += dt
        scale = self._error_scaler.scale_factor(camera_measurement, dt)
        if not camera_measurement.in_frame or camera_measurement.horizontal_angle is None:
            return InterceptorCommand(attitude=quat_from_euler(0.0, 0.0, 0.0), yaw_rate=0.0, throttle=0.5)

        max_tilt = math.radians(self.params.max_tilt_deg)

        # print(self.time, camera_measurement.horizontal_angle, camera_measurement.vertical_angle)
        pitch_cmd = math.radians(self.params.forward_pitch_deg)
        horizontal_error = camera_measurement.horizontal_angle * scale
        roll_cmd = clamp(self.params.roll_kp * horizontal_error, -max_tilt, max_tilt)
        yaw_rate = clamp(
            self.params.yaw_kp * horizontal_error,
            -math.radians(self.params.max_yaw_rate_deg),
            math.radians(self.params.max_yaw_rate_deg),
        )

        throttle = 0.5
        if camera_measurement.vertical_angle is not None:
            # Positive vertical error means the target is above the optical axis,
            # so we increase throttle to climb. Subtract the camera mount angle to
            # convert to an error around the boresight rather than true pitch.
            throttle_error = (camera_measurement.vertical_angle - self._camera_pitch_rad) * scale
            throttle = clamp(self.params.throttle_kp * throttle_error, -1.0, 1.0)

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch_cmd, roll_cmd),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )

    def _resolve_camera_pitch(self) -> float:
        """Determine the reference pitch angle used to bias throttle."""
        if self.params.camera_pitch_override_deg is not None:
            return math.radians(self.params.camera_pitch_override_deg)
        if self.context is not None:
            return self.context.camera_pitch_rad
        return 0.0
