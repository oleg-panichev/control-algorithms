from __future__ import annotations

from dataclasses import dataclass

from sim_core.math_utils import quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)


@dataclass
class ScriptedCommand:
    pitch: float
    roll: float
    throttle: float
    yaw_rate: float | None = None
    yaw: float | None = None


class ScriptedCommandController:
    """Returns a preconfigured command regardless of measurements."""

    def __init__(self, command: ScriptedCommand|None):
        self._command = command

    def compute_command(
        self,
        camera_measurement: CameraMeasurement,
        compass_measurement: CompassMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> InterceptorCommand:
        _ = (camera_measurement, compass_measurement, attitude_measurement, interceptor_state, target_state, dt)
        if self._command is None:
            return None
        assert not (self._command.yaw_rate is None and self._command.yaw is None), "ScriptedCommandController: Either yaw or yaw_rate must be provided"
        yaw = self._command.yaw if self._command.yaw is not None else 0.0
        return InterceptorCommand(
            attitude=quat_from_euler(yaw, self._command.pitch, self._command.roll),
            throttle=self._command.throttle,
            yaw_rate=self._command.yaw_rate,
        )

class ScriptedCommandSequenceController:
    """Returns commands from a preconfigured sequence based on time."""

    def __init__(self, command_sequence: list[tuple[float, ScriptedCommand|None]]):
        """
        command_sequence: List of (time, ScriptedCommand) tuples sorted by time.
        """
        self._command_sequence = command_sequence

    def compute_command(
        self,
        camera_measurement: CameraMeasurement,
        compass_measurement: CompassMeasurement,
        attitude_measurement: ArdupilotAttitudeMeasurement,
        interceptor_state: KinematicState,
        target_state: KinematicState,
        dt: float,
    ) -> InterceptorCommand:
        _ = (camera_measurement, compass_measurement, attitude_measurement, interceptor_state, target_state, dt)
        current_time = interceptor_state.t
        # Find the latest command whose time is less than or equal to current_time
        command = next(
            (cmd for t, cmd in reversed(self._command_sequence) if t <= current_time),
            self._command_sequence[0][1]  # Default to first command if none found
        )
        if command is None:
            return None
        assert not (command.yaw_rate is None and command.yaw is None), "ScriptedCommandSequenceController: Either yaw or yaw_rate must be provided"
        yaw = command.yaw if command.yaw is not None else 0.0
        return InterceptorCommand(
            attitude=quat_from_euler(yaw, command.pitch, command.roll),
            throttle=command.throttle,
            yaw_rate=command.yaw_rate,
        )
