from __future__ import annotations

from dataclasses import dataclass
from collections import deque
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
class IBVSTMAParams:
    """Params for IBVS-TMA ambush guidance.

    This controller has two modes:
    - RETREAT: move away/sideways while keeping the target in view and estimating its motion from LOS rays.
    - INTERCEPT: switch to a pursuit-like IBVS once a feasible intercept is detected.

    Parameters
    ----------
    retreat_pitch_deg:
        Nose-up bias during retreat; positive values reduce forward closure.
    pursuit_pitch_deg:
        Nose-down bias during intercept; negative values drive forward motion.
    alpha_ref_retreat:
        Desired horizontal angle (rad) in retreat mode (≈0 keeps target near center).
    beta_ref_retreat:
        Desired vertical angle (rad) in retreat mode; >0 keeps target slightly above the optical axis.
    yaw_kp:
        Proportional gain from horizontal angle error to yaw-rate command.
    roll_kp:
        Proportional gain from horizontal angle error to roll command.
    throttle_kp:
        Proportional gain from vertical angle error to throttle correction.
    yaw_align_threshold_retreat:
        Horizontal angle magnitude (rad) beyond which retreat mode uses yaw-only alignment (no roll) to avoid
        slewing the camera off-target.
    contact_beta_ref:
        Vertical angle reference in intercept mode (relative to camera pitch).
    los_buffer_size:
        Number of recent LOS rays to keep for two-ray TMA.
    min_tma_baseline_s:
        Minimum time separation between rays used for TMA (sec).
    max_tma_baseline_s:
        Maximum time separation between rays used for TMA (sec).
    intercept_speed_margin:
        Fraction of interceptor max_speed_xy allowed for the planned intercept; <1 keeps margin.
    """

    retreat_pitch_deg: float = 6.0
    pursuit_pitch_deg: float = -10.0
    alpha_ref_retreat: float = 0.0
    beta_ref_retreat: float = 0.1
    yaw_kp: float = 1.2
    roll_kp: float = 2.0
    throttle_kp: float = 0.8
    yaw_align_threshold_retreat: float = math.radians(8.0)
    contact_beta_ref: float = 0.0
    los_buffer_size: int = 8
    min_tma_baseline_s: float = 3.0
    max_tma_baseline_s: float = 20.0
    intercept_speed_margin: float = 0.8


class IBVSTMAController:
    """Two-phase IBVS + bearings-only TMA ambush guidance."""

    def __init__(self, params: IBVSTMAParams | None = None, *, context: GuidanceContext | None = None):
        self.params = params or IBVSTMAParams()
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

        # Mode: True = intercept, False = retreat/TMA
        self._intercept_mode: bool = False

        # LOS ray buffer: (t, p_i_world (3,), u_world (3,))
        self._los_buffer: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=self.params.los_buffer_size)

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
        _ = (compass_measurement, attitude_measurement, target_state, dt)

        if not camera_measurement.valid or not camera_measurement.in_frame:
            # Target lost: hold modest pitch and hover throttle.
            return InterceptorCommand(
                attitude=quat_from_euler(0.0, self._retreat_pitch if not self._intercept_mode else 0.0, 0.0),
                yaw_rate=0.0,
                throttle=0.5,
            )

        # Normalised image coordinates in [-1,1]
        x_norm, y_norm = self._normalized_image_coords(camera_measurement)

        # Reconstruct LOS in world frame and feed TMA estimator
        u_world = self._los_world(camera_measurement, interceptor_state)
        self._update_los_buffer(interceptor_state, u_world)

        if not self._intercept_mode:
            # Try to see if intercept is feasible; if yes, switch mode.
            if self._check_intercept_feasible():
                self._intercept_mode = True

        if not self._intercept_mode:
            cmd = self._retreat_command(camera_measurement, x_norm, y_norm)
            return self._apply_fov_guard(camera_measurement, cmd)

        cmd = self._pursuit_command(camera_measurement, interceptor_state, x_norm, y_norm)
        return self._apply_fov_guard(camera_measurement, cmd)

    # ------------------------------------------------------------------
    # RETREAT/TMA mode
    # ------------------------------------------------------------------

    def _retreat_command(
        self,
        camera_measurement: CameraMeasurement,
        x_norm: float,
        y_norm: float,
    ) -> InterceptorCommand:
        # Use camera angles directly for error.
        alpha = camera_measurement.horizontal_angle or 0.0
        beta = camera_measurement.vertical_angle or 0.0

        e_alpha = alpha - self.params.alpha_ref_retreat
        e_beta = beta - self.params.beta_ref_retreat

        # For large horizontal errors, prioritise yaw alignment and avoid large roll to keep target in FOV.
        if abs(alpha) > self.params.yaw_align_threshold_retreat:
            yaw_rate = clamp(-0.5 * self.params.yaw_kp * e_alpha, -self._max_yaw_rate, self._max_yaw_rate)
            roll = 0.0
        else:
            yaw_rate = clamp(-self.params.yaw_kp * e_alpha, -self._max_yaw_rate, self._max_yaw_rate)
            roll = clamp(-self.params.roll_kp * e_alpha, -self._max_roll, self._max_roll)

        throttle = clamp(
            0.5 - self.params.throttle_kp * e_beta,
            0.0,
            1.0,
        )

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, clamp(self._retreat_pitch, -self._max_pitch, self._max_pitch), roll),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )

    # ------------------------------------------------------------------
    # INTERCEPT mode (pursuit-like IBVS)
    # ------------------------------------------------------------------

    def _pursuit_command(
        self,
        camera_measurement: CameraMeasurement,
        interceptor_state: KinematicState,
        x_norm: float,
        y_norm: float,
    ) -> InterceptorCommand:
        alpha = camera_measurement.horizontal_angle or 0.0
        beta = camera_measurement.vertical_angle or 0.0

        # Horizontal IBVS: roll and yaw toward the target.
        e_alpha = alpha  # target at optical axis horizontally
        roll = clamp(-self.params.roll_kp * e_alpha, -self._max_roll, self._max_roll)
        yaw_rate = clamp(-self.params.yaw_kp * e_alpha, -self._max_yaw_rate, self._max_yaw_rate)

        # Vertical IBVS: throttle to keep target near camera boresight.
        beta_ref = self._camera_pitch_rad + self.params.contact_beta_ref
        e_beta = beta - beta_ref
        throttle = clamp(
            0.5 - self.params.throttle_kp * e_beta,
            0.0,
            1.0,
        )

        # Simple forward pitch bias for intercept; optionally modulate by horizontal speed error.
        vx = interceptor_state.vx
        vy = interceptor_state.vy
        speed_xy = math.hypot(vx, vy)
        desired_speed = 0.7 * self._max_speed_xy
        speed_err = desired_speed - speed_xy
        pitch = clamp(
            self._pursuit_pitch - 0.02 * speed_err,
            -self._max_pitch,
            self._max_pitch,
        )

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch, roll),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )

    # ------------------------------------------------------------------
    # LOS utilities and TMA
    # ------------------------------------------------------------------

    def _normalized_image_coords(self, measurement: CameraMeasurement) -> tuple[float, float]:
        if measurement.pixel_x is not None and measurement.pixel_y is not None:
            return (
                measurement.pixel_x / self._half_width,
                measurement.pixel_y / self._half_height,
            )
        # Fallback: approximate using tangents of angles (clamped)
        if measurement.horizontal_angle is not None and measurement.vertical_angle is not None:
            # Use a simple tan-to-normalised mapping; FOV bounds are already known in CameraModel.
            # Here we just ensure [-1,1] bounds.
            x = math.tan(measurement.horizontal_angle)
            y = math.tan(measurement.vertical_angle)
            return clamp(x, -1.0, 1.0), clamp(y, -1.0, 1.0)
        return 0.0, 0.0

    def _los_world(self, measurement: CameraMeasurement, state: KinematicState) -> np.ndarray:
        """Reconstruct LOS unit vector in world frame from camera angles and attitude."""
        alpha = measurement.horizontal_angle or 0.0
        beta = measurement.vertical_angle or 0.0

        # Camera-frame unit vector
        tan_h = math.tan(alpha)
        tan_v = math.tan(beta)
        denom = math.sqrt(1.0 + tan_h * tan_h + tan_v * tan_v)
        f = 1.0 / denom
        r = f * tan_h
        d = -f * tan_v
        v_cam = np.array([f, r, d], dtype=float)

        # Undo camera pitch (rotation about body Y)
        cp = math.cos(self._camera_pitch_rad)
        sp = math.sin(self._camera_pitch_rad)
        # R_y(-theta) = [[cp, 0, -sp],[0,1,0],[sp,0,cp]]
        ry_inv = np.array(
            [
                [cp, 0.0, -sp],
                [0.0, 1.0, 0.0],
                [sp, 0.0, cp],
            ],
            dtype=float,
        )
        v_body = ry_inv @ v_cam

        # Body to world
        r_bw = np.array(body_to_world_matrix(state.roll, state.pitch, state.yaw), dtype=float)
        v_world = r_bw @ v_body
        norm = np.linalg.norm(v_world)
        if norm <= 1e-6:
            return np.array([0.0, 0.0, -1.0], dtype=float)
        return v_world / norm

    def _update_los_buffer(self, interceptor_state: KinematicState, u_world: np.ndarray) -> None:
        p_i = np.array([interceptor_state.x, interceptor_state.y, interceptor_state.z], dtype=float)
        self._los_buffer.append((interceptor_state.t, p_i, u_world))

    def _check_intercept_feasible(self) -> bool:
        """Use two-ray TMA to check if a feasible intercept exists within speed/vertical limits."""
        if len(self._los_buffer) < 3:
            return False

        t0, p0, u0 = self._los_buffer[0]
        tn, pn, un = self._los_buffer[-1]
        baseline = tn - t0
        if baseline < self.params.min_tma_baseline_s or baseline > self.params.max_tma_baseline_s:
            return False

        # Two-ray closest points
        a = float(u0 @ un)
        w0 = p0 - pn
        b = float(u0 @ w0)
        c = float(un @ w0)
        denom = 1.0 - a * a
        if abs(denom) < 1e-4:
            return False

        s1 = (a * c - b) / denom
        s2 = (c - a * b) / denom
        if s1 < 0.0 or s2 < 0.0:
            # Intersection behind one of the sensors; not useful
            return False

        pt1 = p0 + s1 * u0
        pt2 = pn + s2 * un
        dt = tn - t0
        if dt <= 1e-3:
            return False

        v_t_est = (pt2 - pt1) / dt

        # Current relative vector estimate at tn
        r_est = pt2 - pn

        # Check if there exists a tau with admissible interceptor velocity
        v_i_feasible = self._intercept_speed_feasible(r_est, v_t_est)
        return v_i_feasible

    def _intercept_speed_feasible(self, r0: np.ndarray, v_t: np.ndarray) -> bool:
        """Check if there exists tau with ||v_i|| and vertical component within limits.

        v_i(tau) = v_t + r0 / tau
        """
        tau_min = self.params.min_tma_baseline_s
        tau_max = self.params.max_tma_baseline_s
        max_speed = self.params.intercept_speed_margin * self._max_speed_xy

        found = False
        for tau in np.linspace(tau_min, tau_max, 40):
            v_i = v_t + r0 / tau
            vx, vy, vz = float(v_i[0]), float(v_i[1]), float(v_i[2])
            speed_xy = math.hypot(vx, vy)
            if speed_xy > max_speed:
                continue
            if vz > self._max_climb or vz < -self._max_descent:
                continue
            found = True
            break
        return found

    # ------------------------------------------------------------------
    # FOV protection
    # ------------------------------------------------------------------

    def _apply_fov_guard(self, measurement: CameraMeasurement, cmd: InterceptorCommand) -> InterceptorCommand:
        """Limit commands so we do not push the target out of the image.

        Simple heuristic:
        - When the target is near horizontal edges, forbid yaw that would move it further out and soften roll.
        - When near vertical edges, soften pitch.
        """
        if measurement.pixel_x is None or measurement.pixel_y is None:
            return cmd

        x = measurement.pixel_x / self._half_width
        y = measurement.pixel_y / self._half_height
        yaw_rate = cmd.yaw_rate or 0.0
        roll = cmd.roll
        pitch = cmd.pitch
        throttle = cmd.throttle

        edge_h = 0.8
        edge_v = 0.8

        # Horizontal guard: do not yaw further outward; reduce roll near edges.
        if abs(x) > edge_h:
            if x > 0.0 and yaw_rate > 0.0:
                yaw_rate = 0.0
            if x < 0.0 and yaw_rate < 0.0:
                yaw_rate = 0.0
            roll *= 0.5

        # Vertical guard: soften pitch near top/bottom of frame.
        if abs(y) > edge_v:
            pitch *= 0.5

        return InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch, roll),
            yaw_rate=yaw_rate,
            throttle=throttle,
        )
