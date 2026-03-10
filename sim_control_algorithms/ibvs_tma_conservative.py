from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from sim_control_algorithms.context import GuidanceContext
from sim_core.math_utils import clamp, body_to_world_matrix, quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)


@dataclass
class IBVSTMAConservativeParams:
    """Very conservative two-phase IBVS ambush controller.

    Phase 1 (RETREAT):
        - Keep the target near the image center using gentle yaw-only alignment.
        - Apply a small nose-up pitch bias to avoid closing too fast.
        - Strong FOV guard: do not issue commands that can push the target toward image edges.

    Phase 2 (PURSUIT):
        - After a fixed retreat duration, switch to a mild IBVS pursuit.
        - Still apply FOV guard and limited gains to reduce risk of losing the target.
    """

    retreat_duration_s: float = 5.0
    retreat_pitch_deg: float = 6.0
    pursuit_pitch_deg: float = -8.0
    yaw_kp_retreat: float = 0.8
    yaw_kp_pursuit: float = 1.2
    roll_kp_pursuit: float = 1.5
    throttle_kp: float = 0.8
    max_fov_norm: float = 0.8  # normalised pixel radius where we start clamping


class IBVSTMAConservativeController:
    """Conservative IBVS ambush: retreat for a fixed time, then pursue."""

    def __init__(self, params: IBVSTMAConservativeParams | None = None, *, context: GuidanceContext | None = None):
        self.params = params or IBVSTMAConservativeParams()
        self.context = context
        cfg = context.config if context is not None else None
        if cfg is not None:
            cam = cfg.camera
            self._camera_pitch_rad = math.radians(cam.pitch_deg)
            self._half_width = float(cam.resolution[0]) / 2.0
            self._half_height = float(cam.resolution[1]) / 2.0
            interceptor_cfg = cfg.interceptor
            self._max_speed_xy = interceptor_cfg.max_speed_xy
            self._max_climb = interceptor_cfg.max_climb_rate
            self._max_descent = interceptor_cfg.max_descent_rate
            self._max_pitch = math.radians(interceptor_cfg.max_pitch_deg)
            self._max_roll = math.radians(interceptor_cfg.max_roll_deg)
            self._max_yaw_rate = math.radians(interceptor_cfg.max_yaw_rate_deg)
        else:
            self._camera_pitch_rad = 0.0
            self._half_width = self._half_height = 1.0
            self._max_speed_xy = 30.0
            self._max_climb = 3.0
            self._max_descent = 3.0
            self._max_pitch = math.radians(30.0)
            self._max_roll = math.radians(30.0)
            self._max_yaw_rate = math.radians(60.0)

        self._retreat_pitch = math.radians(self.params.retreat_pitch_deg)
        self._pursuit_pitch = math.radians(self.params.pursuit_pitch_deg)
        self._elapsed: float = 0.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def compute_command(
        self,
        camera_measurement: CameraMeasurement,
        compass_measurement: CompassMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> InterceptorCommand:
        _ = (compass_measurement, attitude_measurement, target_state)

        self._elapsed += dt

        if not camera_measurement.valid or not camera_measurement.in_frame:
            # Target lost: hold hover-ish state.
            return InterceptorCommand(
                attitude=quat_from_euler(0.0, 0.0, 0.0),
                yaw_rate=0.0,
                throttle=0.5,
            )

        alpha = camera_measurement.horizontal_angle or 0.0
        beta = camera_measurement.vertical_angle or 0.0

        if self._elapsed < self.params.retreat_duration_s:
            cmd = self._retreat_command(alpha, beta)
        else:
            cmd = self._pursuit_command(alpha, beta, interceptor_state)

        return self._apply_fov_guard(camera_measurement, cmd)

    # ------------------------------------------------------------------
    # RETREAT phase
    # ------------------------------------------------------------------

    def _retreat_command(self, alpha: float, beta: float) -> InterceptorCommand:
        # Keep horizontal error small using yaw-only, no roll.
        yaw_rate = clamp(-self.params.yaw_kp_retreat * alpha, -self._max_yaw_rate, self._max_yaw_rate)

        # Maintain a small vertical image offset above boresight.
        beta_ref = self._camera_pitch_rad + math.radians(5.0)
        e_beta = beta - beta_ref
        throttle = clamp(
            0.5 - self.params.throttle_kp * e_beta,
            0.0,
            1.0,
        )

        pitch = clamp(self._retreat_pitch, -self._max_pitch, self._max_pitch)

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch, 0.0),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )

    # ------------------------------------------------------------------
    # PURSUIT phase (mild IBVS)
    # ------------------------------------------------------------------

    def _pursuit_command(self, alpha: float, beta: float, interceptor_state: KinematicState) -> InterceptorCommand:
        # Horizontal: roll + yaw toward the target.
        e_alpha = alpha
        yaw_rate = clamp(-self.params.yaw_kp_pursuit * e_alpha, -self._max_yaw_rate, self._max_yaw_rate)
        roll = clamp(-self.params.roll_kp_pursuit * e_alpha, -self._max_roll, self._max_roll)

        # Vertical: keep target near boresight.
        beta_ref = self._camera_pitch_rad
        e_beta = beta - beta_ref
        throttle = clamp(
            0.5 - self.params.throttle_kp * e_beta,
            0.0,
            1.0,
        )

        # Pitch: simple nose-down bias plus gentle speed control.
        vx = interceptor_state.vx
        vy = interceptor_state.vy
        speed_xy = math.hypot(vx, vy)
        desired_speed = 0.6 * self._max_speed_xy
        speed_err = desired_speed - speed_xy

        pitch = clamp(
            self._pursuit_pitch - 0.01 * speed_err,
            -self._max_pitch,
            self._max_pitch,
        )

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch, roll),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )

    # ------------------------------------------------------------------
    # FOV guard
    # ------------------------------------------------------------------

    def _apply_fov_guard(self, measurement: CameraMeasurement, cmd: InterceptorCommand) -> InterceptorCommand:
        """Clamp commands so they do not push the target toward FOV edges."""
        if measurement.pixel_x is None or measurement.pixel_y is None:
            return cmd

        x = measurement.pixel_x / self._half_width
        y = measurement.pixel_y / self._half_height
        yaw_rate = cmd.yaw_rate or 0.0
        roll = cmd.roll
        pitch = cmd.pitch
        throttle = cmd.throttle

        r = math.hypot(x, y)
        max_r = self.params.max_fov_norm

        if r > max_r:
            # Scale down all angular commands as we approach the edge.
            scale = max(0.0, (1.0 - r) / (1.0 - max_r))
            yaw_rate *= scale
            roll *= scale
            pitch *= 0.5  # extra conservative on pitch near edges

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch, roll),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )
