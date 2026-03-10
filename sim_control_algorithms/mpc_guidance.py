from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from sim_control_algorithms.context import GuidanceContext
from sim_control_algorithms.error_scaler import TimeWeightedErrorScaler
from sim_core.math_utils import clamp, wrap_angle, quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)


@dataclass
class MPCGuidanceParams:
    """Tunable parameters for the vision-driven MPC guidance law."""

    pitch_deg: float = 35.0
    hover_throttle: float = 0.5
    horizon_steps: int = 10
    horizontal_damping: float = 1.6
    vertical_damping: float = 1.0
    roll_gain: float = 6.5
    yaw_gain: float = 1.2
    throttle_gain: float = 4.0
    yaw_compensation: float = 1.0
    max_roll_deg: float = 30.0
    max_yaw_rate_deg: float = 70.0
    throttle_min: float = 0.0
    throttle_max: float = 1.0
    q_horizontal_angle: float = 16.0
    q_horizontal_rate: float = 10.5
    q_vertical_angle: float = 5.0
    q_vertical_rate: float = 1.0
    r_roll: float = 4  # 0.4
    r_yaw_rate: float = 2.5  # 0.25
    r_throttle: float = 0.6  # 0.6
    max_state_rate: float = 4.0
    contact_horizon_s: float = 10.0
    contact_scale_max: float = 1.5


class MPCGuidanceController:
    """Model predictive controller driven by camera bearing angles only."""

    def __init__(self, params: MPCGuidanceParams | None = None, *, context: GuidanceContext | None = None):
        self.params = params or MPCGuidanceParams()
        self.context = context
        self._pitch_cmd = math.radians(self.params.pitch_deg)
        self._hover_throttle = self.params.hover_throttle
        self._state = np.zeros(4, dtype=float)
        self._prev_horizontal: Optional[float] = None
        self._prev_vertical: Optional[float] = None
        self._prev_yaw: Optional[float] = None
        self._dt_cached: Optional[float] = None
        self._K0: Optional[np.ndarray] = None
        self._A: Optional[np.ndarray] = None
        self._B: Optional[np.ndarray] = None
        self._Q: Optional[np.ndarray] = None
        self._R: Optional[np.ndarray] = None
        self._error_scaler = TimeWeightedErrorScaler(
            horizon_s=self.params.contact_horizon_s,
            max_scale=self.params.contact_scale_max,
            min_scale=1.0,
        )

    def reset(self) -> None:
        self._state[:] = 0.0
        self._prev_horizontal = None
        self._prev_vertical = None
        self._prev_yaw = None
        self._error_scaler.reset()

    def compute_command(
        self,
        camera_measurement: CameraMeasurement,
        compass_measurement: CompassMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> InterceptorCommand:
        _ = (interceptor_state, target_state)

        scale = self._error_scaler.scale_factor(camera_measurement, dt)

        if not self._update_state_estimate(
            camera_measurement, compass_measurement, attitude_measurement, dt, scale
        ):
            return InterceptorCommand(
                attitude=quat_from_euler(0.0, self._pitch_cmd, 0.0),
                yaw_rate=0.0,
                throttle=self._hover_throttle,
            )

        self._ensure_prediction_matrices(dt)
        assert self._K0 is not None

        control = -self._K0 @ self._state
        roll_cmd = clamp(control[0], -math.radians(self.params.max_roll_deg), math.radians(self.params.max_roll_deg))
        yaw_rate_cmd = clamp(
            control[1],
            -math.radians(self.params.max_yaw_rate_deg),
            math.radians(self.params.max_yaw_rate_deg),
        )
        throttle_cmd = clamp(
            self._hover_throttle + control[2],
            self.params.throttle_min,
            self.params.throttle_max,
        )

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, self._pitch_cmd, float(roll_cmd)),
            yaw_rate=float(yaw_rate_cmd),
            throttle=float(throttle_cmd),
        )

    def _update_state_estimate(
        self,
        camera: CameraMeasurement,
        compass: CompassMeasurement,
        attitude: ArdupilotAttitudeMeasurement,
        dt: float,
        scale: float,
    ) -> bool:
        _ = attitude
        if not camera.in_frame or camera.horizontal_angle is None:
            self.reset()
            return False

        horizontal = camera.horizontal_angle * scale
        vertical_raw = camera.vertical_angle if camera.vertical_angle is not None else 0.0
        vertical = vertical_raw * scale

        if self._prev_horizontal is None:
            horizontal_rate = 0.0
        else:
            delta = horizontal - self._prev_horizontal
            raw_rate = delta / max(dt, 1e-6)
            yaw_rate = 0.0
            if compass.valid and self._prev_yaw is not None:
                yaw_delta = wrap_angle(compass.yaw - self._prev_yaw)
                yaw_rate = yaw_delta / max(dt, 1e-6)
            horizontal_rate = raw_rate - self.params.yaw_compensation * yaw_rate

        if self._prev_vertical is None:
            vertical_rate = 0.0
        else:
            delta = vertical - self._prev_vertical
            vertical_rate = delta / max(dt, 1e-6)

        rate_limit = self.params.max_state_rate
        horizontal_rate = clamp(horizontal_rate, -rate_limit, rate_limit)
        vertical_rate = clamp(vertical_rate, -rate_limit, rate_limit)

        self._state[:] = [horizontal, horizontal_rate, vertical, vertical_rate]
        self._prev_horizontal = horizontal
        self._prev_vertical = vertical
        self._prev_yaw = compass.yaw if compass.valid else None
        return True

    def _ensure_prediction_matrices(self, dt: float) -> None:
        if self._dt_cached is not None and abs(self._dt_cached - dt) < 1e-6:
            return

        self._A = np.array(
            [
                [1.0, dt, 0.0, 0.0],
                [0.0, 1.0 - dt * self.params.horizontal_damping, 0.0, 0.0],
                [0.0, 0.0, 1.0, dt],
                [0.0, 0.0, 0.0, 1.0 - dt * self.params.vertical_damping],
            ],
            dtype=float,
        )
        self._B = np.array(
            [
                [0.0, 0.0, 0.0],
                [dt * self.params.roll_gain, dt * self.params.yaw_gain, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, dt * self.params.throttle_gain],
            ],
            dtype=float,
        )
        self._Q = np.diag([
            self.params.q_horizontal_angle,
            self.params.q_horizontal_rate,
            self.params.q_vertical_angle,
            self.params.q_vertical_rate,
        ])
        self._R = np.diag([self.params.r_roll, self.params.r_yaw_rate, self.params.r_throttle])
        self._K0 = self._solve_riccati()
        self._dt_cached = dt

    def _solve_riccati(self) -> np.ndarray:
        assert self._A is not None and self._B is not None and self._Q is not None and self._R is not None
        horizon = max(1, self.params.horizon_steps)
        P = self._Q.copy()
        K_list = [np.zeros((self._B.shape[1], self._A.shape[0])) for _ in range(horizon)]
        for k in range(horizon - 1, -1, -1):
            BT_P = self._B.T @ P
            G = self._R + BT_P @ self._B
            K = np.linalg.solve(G, BT_P @ self._A)
            K_list[k] = K
            P = self._Q + self._A.T @ P @ self._A - self._A.T @ P @ self._B @ K
        return K_list[0]
