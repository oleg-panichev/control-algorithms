from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from sim_control_algorithms.context import GuidanceContext
from sim_core.math_utils import clamp, quat_from_euler, euler_from_quat
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)


@dataclass
class IBVSAmbushParams:
    """Image-based visual servoing controller tuned for camera-only interception.

    Parameters
    ----------
    servo_gain:
        Scalar applied to the pseudo-inverse camera twist solution; larger closes image error faster.
    assumed_depth_m:
        Nominal range used in the interaction matrix; lowering this yields stronger commands for a given pixel error.
    min_depth_m:
        Floor on depth to avoid extreme outputs when the target is very close.
    pitch_feedforward_deg:
        Constant nose-down bias to keep forward motion even with zero image error.
    pitch_gain:
        Scales the IBVS forward (camera z) component into pitch commands.
    roll_gain:
        Scales the IBVS right (camera x) component into roll commands.
    throttle_gain:
        Scales the IBVS up (camera y) component into throttle corrections.
    yaw_gain:
        Scales horizontal image error into yaw-rate commands.
    max_pitch_deg:
        Limit on commanded pitch magnitude.
    max_roll_deg:
        Limit on commanded roll magnitude.
    max_yaw_rate_deg:
        Limit on commanded yaw-rate magnitude.
    hover_throttle:
        Neutral throttle when no climb/descent is needed or when the target is lost.
    fov_safety_margin:
        Fraction of the half-frame kept as a buffer near the top/bottom to temper pitch when the target nears the edge.
    yaw_align_threshold:
        When horizontal error exceeds this normalised magnitude, prioritise yaw alignment (no roll) before full IBVS.
    command_smoothing:
        Exponential moving-average weight for the new command; 0 = none, 1 = only previous command.
    movement_sign:
        +1 to move toward the target (default IBVS), -1 to bias motion away while keeping it in view.
    recede_rate_threshold:
        Negative d/dt of image radius (norm of x/y) that flags the target receding enough to enter ambush.
    approach_rate_exit:
        Positive d/dt of image radius required to leave ambush when the target starts growing again.
    ambush_pitch_deg:
        Pitch command used while waiting for overtake; closer to zero to hold position while keeping the target in view.
    retreat_image_offset_x / retreat_image_offset_y:
        Desired normalised image location used only when movement_sign < 0 to let the target drift in-frame instead of
        holding dead-centre while backing away.
    """

    servo_gain: float = 4.2
    assumed_depth_m: float = 50.0
    min_depth_m: float = 15.0
    pitch_feedforward_deg: float = 8.0
    pitch_gain: float = 0.45
    roll_gain: float = 24.9
    throttle_gain: float = 3.2
    yaw_gain: float = 0.6
    max_pitch_deg: float = 28.0
    max_roll_deg: float = 30.0
    max_yaw_rate_deg: float = 60.0
    hover_throttle: float = 0.5
    fov_safety_margin: float = 0.1  # fraction of half-frame kept clear to avoid pitching target out of view
    yaw_align_threshold: float = 0.15 # 0.45
    command_smoothing: float = 0.05  # 0=no smoothing, 1=only previous command (EMA weight for new value)
    movement_sign: float = -1.0
    recede_rate_threshold: float = -0.02
    approach_rate_exit: float = 0.015
    ambush_pitch_deg: float = -2.0
    retreat_image_offset_x: float = 0.0
    retreat_image_offset_y: float = 0.55


class IBVSAmbushController:
    """Compute camera-frame twists from pixel error and map them to quadrotor commands."""

    def __init__(self, params: IBVSAmbushParams | None = None, *, context: GuidanceContext | None = None):
        self.params = params or IBVSAmbushParams()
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

        self._direction_sign = 1.0 if self.params.movement_sign >= 0 else -1.0
        self._pitch_bias = self._direction_sign * math.radians(self.params.pitch_feedforward_deg)
        self._max_pitch = math.radians(self.params.max_pitch_deg)
        self._max_roll = math.radians(self.params.max_roll_deg)
        self._max_yaw_rate = math.radians(self.params.max_yaw_rate_deg)
        self._prev_command: InterceptorCommand | None = None
        self._prev_radius: float | None = None
        self._ambush_mode: bool = False
        self._ambush_pitch = self._direction_sign * math.radians(self.params.ambush_pitch_deg)

    def compute_command(
        self,
        camera_measurement: CameraMeasurement,
        compass_measurement: CompassMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> InterceptorCommand:
        _ = (compass_measurement, attitude_measurement, interceptor_state, target_state, dt)

        if not camera_measurement.valid or not camera_measurement.in_frame:
            hover = self._hover_command()
            self._prev_command = hover
            self._prev_radius = None
            self._ambush_mode = False
            return hover

        x_norm, y_norm = self._normalized_image_coords(camera_measurement)
        x_err, y_err = self._image_error(x_norm, y_norm)
        radius, dr_dt = self._radius_and_rate(x_norm, y_norm, dt)
        self._update_mode(dr_dt)

        if self._ambush_mode:
            yaw_rate = clamp(self.params.yaw_gain * x_err, -self._max_yaw_rate, self._max_yaw_rate)
            throttle = clamp(
                self.params.hover_throttle + self.params.throttle_gain * y_err,
                0.0,
                1.0,
            )
            raw_cmd = InterceptorCommand(
                attitude=quat_from_euler(0.0, self._ambush_pitch, 0.0),
                yaw_rate=yaw_rate,
                throttle=throttle,
            )
            smoothed = self._smooth_command(raw_cmd)
            self._prev_command = smoothed
            return smoothed
        # If the target is far off to the side, prioritise yaw centering before full IBVS.
        if abs(x_err) > self.params.yaw_align_threshold:
            yaw_rate = clamp(self.params.yaw_gain * x_err, -self._max_yaw_rate, self._max_yaw_rate)
            # print(f"ALLIGN {yaw_rate}")
            throttle = clamp(
                self.params.hover_throttle + self.params.throttle_gain * y_err,
                0.0,
                1.0,
            )
            raw_cmd = InterceptorCommand(
                attitude=quat_from_euler(0.0, self._pitch_bias, 0.0),
                yaw_rate=yaw_rate,
                throttle=throttle,
            )
            smoothed = self._smooth_command(raw_cmd)
            self._prev_command = smoothed
            return smoothed

        twist = self._direction_sign * self._translation_twist(x_err, y_err)
        vx_right, vy_up, vz_forward = twist

        roll_cmd = clamp(self.params.roll_gain * vx_right, -self._max_roll, self._max_roll)
        pitch_scale = self._pitch_scale_for_fov(y_norm)
        # Forward (negative vz_forward in this camera frame) should drive more nose-down.
        pitch_cmd = clamp(
            self._pitch_bias + pitch_scale * self.params.pitch_gain * vz_forward,
            -self._max_pitch,
            self._max_pitch,
        )
        throttle = clamp(
            self.params.hover_throttle + self.params.throttle_gain * vy_up,
            0.0,
            1.0,
        )
        yaw_rate = clamp(self.params.yaw_gain * x_norm, -self._max_yaw_rate, self._max_yaw_rate)

        raw_cmd = InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch_cmd, roll_cmd),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )
        cmd = self._smooth_command(raw_cmd)
        self._prev_command = cmd
        return cmd

    def _normalized_image_coords(self, measurement: CameraMeasurement) -> tuple[float, float]:
        """Return normalised pixel coordinates in [-1, 1] using pixels or angles as fallback."""
        if measurement.pixel_x is not None and measurement.pixel_y is not None:
            return (
                measurement.pixel_x / self._half_width,
                measurement.pixel_y / self._half_height,
            )
        if measurement.horizontal_angle is not None and measurement.vertical_angle is not None:
            x = math.tan(measurement.horizontal_angle) / self._tan_hfov
            y = math.tan(measurement.vertical_angle) / self._tan_vfov
            return x, y
        return 0.0, 0.0

    def _translation_twist(self, x_norm: float, y_norm: float) -> np.ndarray:
        """Solve a minimal-norm camera translation that drives the feature to image centre."""
        depth = max(self.params.assumed_depth_m, self.params.min_depth_m)
        # Interaction matrix for a single point using translation-only IBVS (camera optical axis forward).
        interaction = np.array(
            [
                [-1.0 / depth, 0.0, x_norm],
                [0.0, -1.0 / depth, y_norm],
            ],
            dtype=float,
        )
        error = np.array([x_norm, y_norm], dtype=float)
        return -self.params.servo_gain * (np.linalg.pinv(interaction) @ error)

    def _radius_and_rate(self, x_norm: float, y_norm: float, dt: float) -> tuple[float, float | None]:
        """Return image-plane radius and its time derivative."""
        radius = math.hypot(x_norm, y_norm)
        dr_dt = None
        if self._prev_radius is not None and dt > 1e-6:
            dr_dt = (radius - self._prev_radius) / dt
        self._prev_radius = radius
        return radius, dr_dt

    def _image_error(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        """Apply offset when backing away so the target is allowed to drift in-frame."""
        if self._direction_sign >= 0:
            return x_norm, y_norm
        x_ref = clamp(self.params.retreat_image_offset_x, -0.9, 0.9)
        y_ref = clamp(self.params.retreat_image_offset_y, -0.9, 0.9)
        return x_norm - x_ref, y_norm - y_ref

    def _update_mode(self, dr_dt: float | None) -> None:
        """Toggle ambush mode based on whether the target appears to recede or approach."""
        if dr_dt is None:
            return
        if not self._ambush_mode and dr_dt <= self.params.recede_rate_threshold:
            self._ambush_mode = True
        elif self._ambush_mode and dr_dt >= self.params.approach_rate_exit:
            self._ambush_mode = False

    def _pitch_scale_for_fov(self, y_norm: float) -> float:
        """Reduce pitch correction as the target approaches the vertical FOV edge."""
        margin = clamp(self.params.fov_safety_margin, 0.0, 0.4)
        y_clamped = clamp(y_norm, -1.0, 1.0)
        allowed = 1.0 - margin
        factor = (allowed - abs(y_clamped)) / allowed
        return clamp(factor, 0.0, 1.0)

    def _hover_command(self) -> InterceptorCommand:
        return InterceptorCommand(
            attitude=quat_from_euler(0.0, self._pitch_bias, 0.0),
            yaw_rate=0.0,
            throttle=self.params.hover_throttle,
        )

    def _smooth_command(self, current: InterceptorCommand) -> InterceptorCommand:
        """Blend with previous output to tame sawtooth oscillations."""
        alpha = clamp(self.params.command_smoothing, 0.0, 1.0)
        prev = self._prev_command
        if prev is None or alpha <= 0.0:
            return current
        beta = 1.0 - alpha
        throttle = beta * prev.throttle + alpha * current.throttle
        throttle = max(self.params.hover_throttle, throttle)
        
        # Extract Euler angles from quaternions
        prev_yaw, prev_pitch, prev_roll = euler_from_quat(prev.attitude)
        curr_yaw, curr_pitch, curr_roll = euler_from_quat(current.attitude)
        
        return InterceptorCommand(
            attitude=quat_from_euler(
                beta * prev_yaw + alpha * curr_yaw,
                beta * prev_pitch + alpha * curr_pitch,
                beta * prev_roll + alpha * curr_roll
            ),
            yaw_rate=beta * (prev.yaw_rate or 0.0) + alpha * (current.yaw_rate or 0.0),
            throttle=throttle,
        )
