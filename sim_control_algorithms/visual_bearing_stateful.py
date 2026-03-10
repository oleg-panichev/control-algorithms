from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import enum
import math

from sim_control_algorithms.context import GuidanceContext
from sim_control_algorithms.error_scaler import TimeWeightedErrorScaler
from sim_control_algorithms.target_loss import (
    ContinueTurnLossHandler,
    HoverLossHandler,
    TargetLossHandler,
)
from sim_core.math_utils import clamp, wrap_angle, quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)


class _BearingState(enum.Enum):
    MEASURE = enum.auto()
    ALIGN = enum.auto()


@dataclass
class VisualBearingStatefulParams:
    """State-machine controller that alternates yaw slews and roll centering."""

    pitch_deg: float = 35.0
    hover_throttle: float = 0.0
    measurement_window: int = 3
    yaw_update_threshold_deg: float = 5.0
    recenter_tolerance_deg: float = 0.4
    max_roll_deg: float = 30.0
    roll_kp: float = 1.1
    roll_ki: float = 0.02
    roll_kd: float = 0.01
    throttle_kp: float = 0.95
    throttle_ki: float = 0.0
    throttle_kd: float = 0.0
    contact_horizon_s: float = 10.0
    contact_scale_max: float = 1.5
    target_loss_behavior: str = "hover"  # or "continue_turn"
    loss_continue_yaw_rate_deg: float = 25.0


class VisualBearingStateMachineController:
    """Measure horizontal motion before issuing yaw commands, then recenter with roll."""

    def __init__(self, params: VisualBearingStatefulParams | None = None, *, context: GuidanceContext | None = None):
        self.params = params or VisualBearingStatefulParams()
        if self.params.measurement_window < 2:
            raise ValueError("measurement_window must be >= 2")
        self.context = context
        self._pitch_cmd = math.radians(self.params.pitch_deg)
        self._state = _BearingState.MEASURE
        self._measurement: deque[float] = deque(maxlen=self.params.measurement_window)
        self._reference_angle: float | None = None
        self._active_yaw_cmd: float | None = None
        self._last_direction: float = 0.0
        self._horizontal_integral: float = 0.0
        self._prev_horizontal_error: float | None = None
        self._vertical_integral: float = 0.0
        self._prev_vertical_error: float | None = None
        self._yaw_threshold = math.radians(self.params.yaw_update_threshold_deg)
        self._center_tolerance = math.radians(self.params.recenter_tolerance_deg)
        self._loss_handler: TargetLossHandler = self._build_loss_handler(self.params.target_loss_behavior)
        self._error_scaler = TimeWeightedErrorScaler(
            horizon_s=self.params.contact_horizon_s,
            max_scale=self.params.contact_scale_max,
            min_scale=1.0,
        )

    def reset(self) -> None:
        self._state = _BearingState.MEASURE
        self._measurement.clear()
        self._reference_angle = None
        self._prev_horizontal_error = None
        self._prev_vertical_error = None
        self._horizontal_integral = 0.0
        self._vertical_integral = 0.0

    def compute_command(
        self,
        camera_measurement: CameraMeasurement,
        compass_measurement: CompassMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> InterceptorCommand:
        _ = (target_state, attitude_measurement)
        scale = self._error_scaler.scale_factor(camera_measurement, dt)
        heading = self._resolve_heading(compass_measurement, interceptor_state)

        if not camera_measurement.in_frame or camera_measurement.horizontal_angle is None:
            self.reset()
            return self._loss_handler.command(
                pitch_cmd=self._pitch_cmd,
                hover_throttle=self.params.hover_throttle,
                last_yaw_cmd=self._active_yaw_cmd,
                last_direction=self._last_direction,
            )

        horizontal = camera_measurement.horizontal_angle * scale
        # print("horizontal", horizontal)
        vertical = (camera_measurement.vertical_angle or 0.0) * scale
        throttle = self._compute_throttle(vertical, dt)

        # print(self._state)
        if self._state == _BearingState.MEASURE:
            roll_cmd = 0.0
            self._process_measurement(horizontal, heading)
        else:
            roll_cmd = self._compute_roll(horizontal, dt)
            if abs(horizontal) <= self._center_tolerance:
                self._reference_angle = horizontal
            drift = horizontal - (self._reference_angle or 0.0)
            # print("drift", math.degrees(drift))
            # if abs(drift) >= self._yaw_threshold:
                # self._start_measurement(horizontal)
                # roll_cmd = 0.0

        return self._current_command(roll_cmd, throttle)

    def _compute_throttle(self, vertical_angle: float, dt: float) -> float:
        vertical_error = vertical_angle / 19.0
        self._vertical_integral += vertical_error * dt
        derivative = 0.0
        if self._prev_vertical_error is not None:
            derivative = (vertical_error - self._prev_vertical_error) / dt
        self._prev_vertical_error = vertical_error
        throttle = self.params.hover_throttle + (
            self.params.throttle_kp * vertical_error
            + self.params.throttle_ki * self._vertical_integral
            + self.params.throttle_kd * derivative
        )
        return clamp(throttle, -1.0, 1.0)

    def _compute_roll(self, horizontal_angle: float, dt: float) -> float:
        self._horizontal_integral += horizontal_angle * dt
        derivative = 0.0
        if self._prev_horizontal_error is not None:
            derivative = (horizontal_angle - self._prev_horizontal_error) / dt
        self._prev_horizontal_error = horizontal_angle
        roll_cmd = (
            self.params.roll_kp * horizontal_angle
            + self.params.roll_ki * self._horizontal_integral
            + self.params.roll_kd * derivative
        )
        max_roll = math.radians(self.params.max_roll_deg)
        return clamp(roll_cmd, -max_roll, max_roll)

    def _process_measurement(self, horizontal_angle: float, heading: float) -> None:
        if len(self._measurement) == 0:
            self._prev_horizontal_error = None
            self._horizontal_integral = 0.0
        self._measurement.append(horizontal_angle)
        if len(self._measurement) < self.params.measurement_window:
            return
        delta = self._measurement[-1] - self._measurement[0]

        # print(delta)
        # if abs(delta) >= self._yaw_threshold:
        yaw_adjust = delta #-delta
        if yaw_adjust != 0.0:
            self._last_direction = math.copysign(1.0, yaw_adjust)
        self._active_yaw_cmd = wrap_angle(heading + yaw_adjust)
        self._reference_angle = horizontal_angle
        self._measurement.clear()
        self._state = _BearingState.ALIGN
        # else:
        #     self._measurement.popleft()

    def _start_measurement(self, initial_angle: float) -> None:
        self._state = _BearingState.MEASURE
        self._measurement.clear()
        self._measurement.append(initial_angle)
        self._reference_angle = None
        self._prev_horizontal_error = None
        self._horizontal_integral = 0.0

    def _current_command(self, roll_cmd: float, throttle: float) -> InterceptorCommand:
        if self._active_yaw_cmd is not None:
            return InterceptorCommand(
                attitude=quat_from_euler(self._active_yaw_cmd, self._pitch_cmd, roll_cmd),
                throttle=throttle,
            )
        return InterceptorCommand(
            attitude=quat_from_euler(0.0, self._pitch_cmd, roll_cmd),
            yaw_rate=0.0,
            throttle=throttle,
        )

    def _build_loss_handler(self, behavior: str) -> TargetLossHandler:
        behavior = behavior.lower()
        if behavior == "hover":
            return HoverLossHandler()
        if behavior == "continue_turn":
            return ContinueTurnLossHandler(yaw_rate_deg=self.params.loss_continue_yaw_rate_deg)
        raise ValueError(f"Unknown target loss behavior '{behavior}'")

    @staticmethod
    def _resolve_heading(compass: CompassMeasurement, interceptor_state: KinematicState) -> float:
        if compass is not None and compass.valid:
            return compass.yaw
        return interceptor_state.yaw
