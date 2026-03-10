from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

from sim_core.math_utils import quat_from_euler
from sim_core.state_types import InterceptorCommand, ThrottleSetting


class TargetLossHandler(Protocol):
    """Strategy for commanding the interceptor when the target is not visible."""

    def command(
        self,
        *,
        pitch_cmd: float,
        hover_throttle: ThrottleSetting,
        last_yaw_cmd: float | None,
        last_direction: float,
    ) -> InterceptorCommand:
        ...


@dataclass
class HoverLossHandler:
    """Hold pitch and hover throttle while freezing yaw when the target is lost."""

    def command(
        self,
        *,
        pitch_cmd: float,
        hover_throttle: ThrottleSetting,
        last_yaw_cmd: float | None,
        last_direction: float,
    ) -> InterceptorCommand:
        _ = last_direction
        yaw = last_yaw_cmd if last_yaw_cmd is not None else 0.0
        if last_yaw_cmd is not None:
            return InterceptorCommand(
                attitude=quat_from_euler(yaw, pitch_cmd, 0.0),
                throttle=hover_throttle,
            )
        return InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch_cmd, 0.0),
            yaw_rate=0.0,
            throttle=hover_throttle,
        )


@dataclass
class ContinueTurnLossHandler:
    """Continue turning in the last commanded yaw direction when the target disappears."""

    yaw_rate_deg: float = 25.0

    def command(
        self,
        *,
        pitch_cmd: float,
        hover_throttle: ThrottleSetting,
        last_yaw_cmd: float | None,
        last_direction: float,
    ) -> InterceptorCommand:
        yaw = last_yaw_cmd if last_yaw_cmd is not None else 0.0
        if last_direction == 0.0 and last_yaw_cmd is not None:
            return InterceptorCommand(
                attitude=quat_from_euler(yaw, pitch_cmd, 0.0),
                throttle=hover_throttle,
            )
        yaw_rate = math.radians(self.yaw_rate_deg) * (last_direction or 0.0)
        return InterceptorCommand(
            attitude=quat_from_euler(0.0, pitch_cmd, 0.0),
            yaw_rate=yaw_rate,
            throttle=hover_throttle,
        )
