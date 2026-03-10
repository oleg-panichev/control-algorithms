from __future__ import annotations

from dataclasses import dataclass, is_dataclass
from typing import Any
import math

from sim_core.config import ScenarioConfig, _update_dataclass


@dataclass(frozen=True)
class GuidanceContext:
    """Container for scenario-level settings shared with guidance laws."""

    config: ScenarioConfig

    @property
    def camera_pitch_rad(self) -> float:
        """Camera mount pitch in radians for convenience."""
        return math.radians(self.config.camera.pitch_deg)

    def apply_guidance_overrides_to(self, guidance_params: Any) -> None:
        """Update guidance config object using guidance dict from config."""
        if not is_dataclass(guidance_params):
            raise TypeError("Can only apply guidance overrides to dataclass instances")
        _update_dataclass(guidance_params, self.config.guidance_params)
