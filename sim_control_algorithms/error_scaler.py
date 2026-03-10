from __future__ import annotations

from dataclasses import dataclass

from sim_core.state_types import CameraMeasurement


@dataclass
class TimeWeightedErrorScaler:
    """Scale camera-derived errors based on time since the first visual contact."""

    horizon_s: float = 10.0
    max_scale: float = 3.0
    min_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.max_scale < self.min_scale:
            self.max_scale = self.min_scale
        self._time_since_first_contact: float | None = None

    def reset(self) -> None:
        self._time_since_first_contact = None

    def scale_factor(self, measurement: CameraMeasurement, dt: float) -> float:
        if self._time_since_first_contact is not None:
            self._time_since_first_contact += dt

        has_contact = measurement.in_frame and measurement.horizontal_angle is not None
        if has_contact and self._time_since_first_contact is None:
            self._time_since_first_contact = 0.0

        if self._time_since_first_contact is None or self.horizon_s <= 1e-3:
            return self.min_scale

        progress = min(1.0, max(0.0, self._time_since_first_contact / self.horizon_s))
        scale = self.max_scale - (self.max_scale - self.min_scale) * progress
        return max(self.min_scale, scale)
