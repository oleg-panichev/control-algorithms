from __future__ import annotations

from dataclasses import dataclass
import math

from sim_core.math_utils import clamp, wrap_angle, quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)
from sim_control_algorithms.context import GuidanceContext


@dataclass
class ParallelNavParams:
    """Parameters driving the projected-lookahead / carrot-chasing logic."""

    heading_kp: float = 1.2
    damping_kd: float = 0.6
    base_lookahead_m: float = 80.0
    cross_track_gain: float = 0.8
    behind_gain: float = 1.2
    ahead_gain: float = 3.5
    lookahead_max_m: float = 400.0
    lookahead_min_m: float = -20.0
    carrot_alpha: float = 0.2
    max_turn_rate_deg_s: float = 25.0
    max_tilt_deg: float = 35.0
    along_kp: float = 0.8
    cross_kp: float = 0.02
    cross_kd: float = 0.5
    max_path_accel: float = 8.0
    horizontal_accel_constant: float = 9.81
    desired_speed_mps: float = 35.0
    pitch_speed_kp: float = 0.12
    altitude_kp: float = 0.003
    altitude_kd: float = 0.08


class ParallelNavigationController:
    """Projected-lookahead constant-bearing guidance derived from notebooks/simulation.py."""

    def __init__(self, params: ParallelNavParams | None = None, *, context: GuidanceContext | None = None):
        """Create the guidance law with configurable gains and optional context."""
        self.params = params or ParallelNavParams()
        self.context = context
        self._carrot_x: float | None = None
        self._carrot_y: float | None = None

    def reset(self) -> None:
        """Forget the filtered carrot so a new engagement starts fresh."""
        self._carrot_x = None
        self._carrot_y = None

    def compute_command(
        self,
        camera_measurement: CameraMeasurement,
        compass_measurement: CompassMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> InterceptorCommand:
        """Drive toward a moving lookahead point that stays offset from the target."""
        _ = (camera_measurement, attitude_measurement, dt)
        hx_t = math.cos(target_state.yaw)
        hy_t = math.sin(target_state.yaw)
        rx = interceptor_state.x - target_state.x
        ry = interceptor_state.y - target_state.y
        # Decompose relative position into components aligned with the target
        # heading (along) and perpendicular (cross). Positive cross means the
        # interceptor sits to the target's left-hand side.
        along = rx * hx_t + ry * hy_t
        cross = hx_t * ry - hy_t * rx

        lookahead = self._lookahead_distance(along, cross)

        # Desired carrot point sits along the target track ahead/behind it per
        # the lookahead distance. The exponential smoothing prevents abrupt
        # direction flips when the guidance toggles from ahead to behind.
        x_c_des = target_state.x + (along + lookahead) * hx_t
        y_c_des = target_state.y + (along + lookahead) * hy_t
        if self._carrot_x is None or self._carrot_y is None:
            self._carrot_x = x_c_des
            self._carrot_y = y_c_des
        else:
            self._carrot_x += self.params.carrot_alpha * (x_c_des - self._carrot_x)
            self._carrot_y += self.params.carrot_alpha * (y_c_des - self._carrot_y)

        dx = self._carrot_x - interceptor_state.x
        dy = self._carrot_y - interceptor_state.y

        current_yaw = self._resolve_heading(compass_measurement, interceptor_state)
        yaw_rate = self._compute_yaw_rate(dx, dy, interceptor_state, target_state, hx_t, hy_t, current_yaw)
        roll_cmd = self._compute_roll_command(
            along, cross, interceptor_state, target_state, hx_t, hy_t, lookahead, current_yaw
        )
        pitch_cmd = self._compute_pitch_command(interceptor_state, current_yaw)

        throttle_cmd = self._compute_throttle(interceptor_state, target_state)

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch_cmd, roll_cmd),
            yaw_rate=yaw_rate,
            throttle=throttle_cmd,
        )

    def _lookahead_distance(self, along: float, cross: float) -> float:
        """Compute where the carrot should sit relative to the target.

        Targets behind us (negative along) push the lookahead further out to
        encourage pursuit; targets far ahead pull it back so we cut the corner.
        Cross-track error inflates the lookahead so the quad moves laterally
        before trying to reduce along-track separation.
        """
        lookahead = self.params.base_lookahead_m
        lookahead += self.params.cross_track_gain * abs(cross)
        lookahead += self.params.behind_gain * max(0.0, -along)
        lookahead -= self.params.ahead_gain * max(0.0, along)
        lookahead = min(lookahead, self.params.lookahead_max_m)
        lookahead = max(lookahead, self.params.lookahead_min_m)
        return lookahead

    def _compute_yaw_rate(
        self,
        dx: float,
        dy: float,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        hx_t: float,
        hy_t: float,
        current_yaw: float,
    ) -> float:
        """Proportional-damped heading controller toward the carrot."""
        psi_cmd = math.atan2(dy, dx)
        heading_error = wrap_angle(psi_cmd - current_yaw)

        target_speed = math.hypot(target_state.vx, target_state.vy)
        if target_speed < 1e-3:
            target_speed = max(target_speed, 1.0)
        vcx = target_speed * hx_t
        vcy = target_speed * hy_t

        interceptor_speed = math.hypot(interceptor_state.vx, interceptor_state.vy)
        vrel_x = vcx - interceptor_speed * math.cos(current_yaw)
        vrel_y = vcy - interceptor_speed * math.sin(current_yaw)
        r2 = dx * dx + dy * dy + 1e-6
        # Line-of-sight rotational rate raises damping as the carrot sweeps
        # around the interceptor.
        los_rate = (dx * vrel_y - dy * vrel_x) / r2

        omega_cmd = self.params.heading_kp * heading_error - self.params.damping_kd * los_rate
        max_turn = math.radians(self.params.max_turn_rate_deg_s)
        return clamp(omega_cmd, -max_turn, max_turn)

    def _compute_roll_command(
        self,
        along: float,
        cross: float,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        hx_t: float,
        hy_t: float,
        lookahead: float,
        current_yaw: float,
    ) -> float:
        """Project desired accelerations and convert them to a roll command."""
        cross_rate = hx_t * (interceptor_state.vy - target_state.vy) - hy_t * (interceptor_state.vx - target_state.vx)
        a_cross = -self.params.cross_kp * cross - self.params.cross_kd * cross_rate
        desired_separation = lookahead
        a_along = self.params.along_kp * (desired_separation - along)

        a_along = clamp(a_along, -self.params.max_path_accel, self.params.max_path_accel)
        a_cross = clamp(a_cross, -self.params.max_path_accel, self.params.max_path_accel)

        # Convert desired accelerations from the target-aligned frame back into
        # world axes so they can be rotated into the interceptor body frame.
        ax_world = a_along * hx_t - a_cross * hy_t
        ay_world = a_along * hy_t + a_cross * hx_t

        cos_yaw = math.cos(current_yaw)
        sin_yaw = math.sin(current_yaw)
        ax_body = ax_world * cos_yaw + ay_world * sin_yaw
        ay_body = -ax_world * sin_yaw + ay_world * cos_yaw

        g = self.params.horizontal_accel_constant
        # Lateral acceleration ay_body requires a roll of atan(-ay/g).
        roll_cmd = math.atan2(-ay_body, g)

        max_tilt = math.radians(self.params.max_tilt_deg)
        return clamp(roll_cmd, -max_tilt, max_tilt)

    def _compute_pitch_command(self, interceptor_state: KinematicState, current_yaw: float) -> float:
        """Hold a forward speed by tilting down whenever we fall behind."""
        forward_speed = self._forward_speed(interceptor_state, current_yaw)
        speed_error = self.params.desired_speed_mps - forward_speed
        pitch_cmd = -self.params.pitch_speed_kp * speed_error
        max_tilt = math.radians(self.params.max_tilt_deg)
        return clamp(pitch_cmd, -max_tilt, max_tilt)

    @staticmethod
    def _forward_speed(state: KinematicState, yaw: float) -> float:
        """Resolve velocity along the nose direction."""
        return math.cos(yaw) * state.vx + math.sin(yaw) * state.vy

    @staticmethod
    def _resolve_heading(compass: CompassMeasurement, interceptor_state: KinematicState) -> float:
        """Prefer the compass estimate but fall back to the simulated state when invalid."""
        if compass is not None and compass.valid:
            return compass.yaw
        return interceptor_state.yaw

    def _compute_throttle(
        self,
        interceptor_state: KinematicState,
        target_state: KinematicState,
    ) -> float:
        """PD altitude loop around the target's current height."""
        alt_error = target_state.z - interceptor_state.z
        vel_error = target_state.vz - interceptor_state.vz
        throttle = 0.5 + self.params.altitude_kp * alt_error + self.params.altitude_kd * vel_error
        return clamp(throttle, 0.0, 1.0)
