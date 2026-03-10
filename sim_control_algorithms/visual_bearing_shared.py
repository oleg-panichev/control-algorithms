from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from sim_control_algorithms.context import GuidanceContext
from sim_core.math_utils import body_to_world_matrix, clamp, quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)


@dataclass
class SharedVisualBearingParams:
    roll_kp: float = 2.0
    roll_ki: float = 0.0
    roll_kd: float = 0.0
    yaw_kp: float = 0.0
    yaw_ki: float = 0.0
    yaw_kd: float = 0.0
    throttle_kp: float = 6.0
    throttle_ki: float = 0.0
    throttle_kd: float = 0.0
    max_yaw_rate_deg: float = 70.0
    max_roll_deg: float = 20.0
    max_roll_chg_deg: float = 1.0
    hover_throttle: float = 0.5
    contact_horizon_s: float = 10.0
    contact_scale_max: float = 1.5
    contact_scale_min: float = 1.0
    lost_delay_s: float = 0.5
    intercept_pitch_deg: float = 10.0
    camera_pitch_deg: float | None = None


class SharedVisualBearingController:
    """Simulation adapter that runs AVES shared visual-bearing algorithm."""

    def __init__(self, params: SharedVisualBearingParams | None = None, *, context: GuidanceContext | None = None):
        self.params = params or SharedVisualBearingParams()
        self.context = context
        if context:
            context.apply_guidance_overrides_to(self.params)

        (
            self._GuidanceAlgorithmInput,
            self._Vector3,
            self._VisualBearingAlgorithm,
            self._VisualBearingConfig,
        ) = _import_aves_visual_bearing_types()

        camera_pitch_deg = self.params.camera_pitch_deg
        if camera_pitch_deg is None:
            camera_pitch_deg = math.degrees(context.camera_pitch_rad) if context is not None else 0.0
        self._camera_pitch_rad = math.radians(float(camera_pitch_deg))
        self._hold_pitch_rad = math.radians(self.params.intercept_pitch_deg)
        self._hover_throttle_sim = self._to_sim_throttle(self.params.hover_throttle)

        config = self._VisualBearingConfig(
            roll_kp=self.params.roll_kp,
            roll_ki=self.params.roll_ki,
            roll_kd=self.params.roll_kd,
            yaw_kp=self.params.yaw_kp,
            yaw_ki=self.params.yaw_ki,
            yaw_kd=self.params.yaw_kd,
            throttle_kp=self.params.throttle_kp,
            throttle_ki=self.params.throttle_ki,
            throttle_kd=self.params.throttle_kd,
            max_yaw_rate_deg_s=self.params.max_yaw_rate_deg,
            max_roll_deg=self.params.max_roll_deg,
            max_roll_chg_deg=self.params.max_roll_chg_deg,
            hover_throttle=self.params.hover_throttle,
            contact_horizon_s=self.params.contact_horizon_s,
            contact_scale_max=self.params.contact_scale_max,
            contact_scale_min=self.params.contact_scale_min,
            lost_delay_s=self.params.lost_delay_s,
            intercept_pitch_deg=self.params.intercept_pitch_deg,
        )
        self._algorithm = self._VisualBearingAlgorithm(config)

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
        algorithm_input = self._prepare_algorithm_input(
            camera_measurement=camera_measurement,
            attitude_measurement=attitude_measurement,
            interceptor_state=interceptor_state,
            target_state=target_state,
            dt=dt,
        )
        output = self._algorithm.step(algorithm_input)
        if (
            output.command_type != "manual_attitude"
            or output.roll_deg is None
            or output.pitch_deg is None
            or output.yaw_rate_deg_s is None
            or output.throttle is None
        ):
            return InterceptorCommand(
                attitude=quat_from_euler(0.0, self._hold_pitch_rad, 0.0),
                yaw_rate=0.0,
                throttle=self._hover_throttle_sim,
            )

        return InterceptorCommand(
            attitude=quat_from_euler(
                0.0,
                math.radians(output.pitch_deg),
                math.radians(output.roll_deg),
            ),
            yaw_rate=math.radians(output.yaw_rate_deg_s),
            throttle=self._to_sim_throttle(output.throttle),
        )

    def _prepare_algorithm_input(
        self,
        *,
        camera_measurement: CameraMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> Any:
        horizontal_angle, vertical_angle = _extract_camera_angles(camera_measurement)
        tracker_valid = bool(
            camera_measurement.valid
            and camera_measurement.in_frame
            and horizontal_angle is not None
            and vertical_angle is not None
        )
        if tracker_valid and attitude_measurement.valid:
            assert horizontal_angle is not None and vertical_angle is not None
            horizontal_angle, vertical_angle = _level_direction_angles(
                horizontal_angle_rad=horizontal_angle,
                vertical_angle_rad=vertical_angle,
                roll_rad=attitude_measurement.roll,
                pitch_rad=attitude_measurement.pitch,
                camera_pitch_rad=self._camera_pitch_rad,
            )

        safe_dt = max(float(dt), 1e-6)
        return self._GuidanceAlgorithmInput(
            ts_s=float(interceptor_state.t),
            dt_s=safe_dt,
            local_position_m=self._Vector3(
                float(interceptor_state.x),
                float(interceptor_state.y),
                float(interceptor_state.z),
            ),
            local_velocity_m_s=self._Vector3(
                float(interceptor_state.vx),
                float(interceptor_state.vy),
                float(interceptor_state.vz),
            ),
            target_position_m=self._Vector3(
                float(target_state.x),
                float(target_state.y),
                float(target_state.z),
            ),
            target_velocity_m_s=self._Vector3(
                float(target_state.vx),
                float(target_state.vy),
                float(target_state.vz),
            ),
            los_azimuth_rad=horizontal_angle,
            los_elevation_rad=vertical_angle,
            tracker_valid=tracker_valid,
        )

    @staticmethod
    def _to_sim_throttle(value_01: float) -> float:
        return float(clamp((float(value_01) - 0.5) * 2.0, -1.0, 1.0))


def _extract_camera_angles(camera_measurement: CameraMeasurement) -> tuple[float | None, float | None]:
    if camera_measurement.horizontal_angle is not None and camera_measurement.vertical_angle is not None:
        return float(camera_measurement.horizontal_angle), float(camera_measurement.vertical_angle)

    direction = camera_measurement.direction
    if direction is None or len(direction) < 3:
        return None, None
    x = float(direction[0])
    y = float(direction[1])
    z = float(direction[2])
    horizontal_angle = math.atan2(y, x)
    vertical_angle = math.atan2(-z, x)
    return horizontal_angle, vertical_angle


def _level_direction_angles(
    *,
    horizontal_angle_rad: float,
    vertical_angle_rad: float,
    roll_rad: float,
    pitch_rad: float,
    camera_pitch_rad: float,
) -> tuple[float, float]:
    cos_vertical = math.cos(vertical_angle_rad)
    camera_direction = np.array(
        [
            cos_vertical * math.cos(horizontal_angle_rad),
            cos_vertical * math.sin(horizontal_angle_rad),
            -math.sin(vertical_angle_rad),
        ],
        dtype=float,
    )
    camera_to_body = body_to_world_matrix(0.0, camera_pitch_rad, 0.0)
    body_to_level = body_to_world_matrix(roll_rad, pitch_rad, 0.0)
    level_direction = body_to_level @ camera_to_body @ camera_direction
    horizontal = math.atan2(float(level_direction[1]), float(level_direction[0]))
    vertical = math.atan2(float(-level_direction[2]), float(level_direction[0]))
    return horizontal, vertical


def _import_aves_visual_bearing_types() -> tuple[type[Any], type[Any], type[Any], type[Any]]:
    try:
        from aves_control.algorithms import GuidanceAlgorithmInput, Vector3, VisualBearingAlgorithm, VisualBearingConfig
    except ModuleNotFoundError:
        candidate = Path(__file__).resolve().parents[2] / "aves-control" / "src"
        if candidate.is_dir():
            sys.path.insert(0, str(candidate))
            from aves_control.algorithms import GuidanceAlgorithmInput, Vector3, VisualBearingAlgorithm, VisualBearingConfig
        else:
            raise RuntimeError(
                "Shared visual_bearing adapter requires `aves-control`. "
                "Install it (e.g. `pip install -e ../aves-control`) or place it as sibling repo."
            )
    return GuidanceAlgorithmInput, Vector3, VisualBearingAlgorithm, VisualBearingConfig
