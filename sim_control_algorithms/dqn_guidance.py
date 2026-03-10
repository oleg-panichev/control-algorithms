from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, List, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from torch import Tensor as TorchTensor
else:
    TorchTensor = Any

from sim_control_algorithms.context import GuidanceContext
from sim_core.math_utils import quat_from_euler
from sim_core.state_types import (
    ArdupilotAttitudeMeasurement,
    CameraMeasurement,
    CompassMeasurement,
    InterceptorCommand,
    KinematicState,
)


def _require_torch() -> ModuleType:
    if torch is None:
        raise ModuleNotFoundError(
            "PyTorch is required for the DQN guidance controller but is not installed. "
            "Install torch or use a different controller."
        )
    return torch


if torch is not None:

    class DQNPolicy(nn.Module):
        """Simple MLP used by both the trainer and runtime controller."""

        def __init__(self, input_dim: int, hidden_sizes: Sequence[int], num_actions: int) -> None:
            super().__init__()
            layers: List[nn.Module] = []
            prev_dim = input_dim
            for hidden in hidden_sizes:
                layers.append(nn.Linear(prev_dim, hidden))
                layers.append(nn.ReLU())
                prev_dim = hidden
            layers.append(nn.Linear(prev_dim, num_actions))
            self.network = nn.Sequential(*layers)

        def forward(self, x: TorchTensor) -> TorchTensor:  # type: ignore[override]
            return self.network(x)

else:

    class DQNPolicy:
        """Placeholder used when torch is not installed."""

        def __init__(self, *args, **kwargs):
            _require_torch()


@dataclass
class DQNGuidanceParams:
    """Configuration for the DQN guidance controller."""

    model_path: Path = Path("models/dqn_guidance.pt")
    pitch_deg: float = 0.0
    hover_throttle: float = 0.5
    roll_levels_deg: Tuple[float, ...] = (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)
    # yaw_rate_levels_deg: Tuple[float, ...] = (-60.0, -30.0, 0.0, 30.0, 60.0)
    yaw_rate_levels_deg: Tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)
    throttle_levels: Tuple[float, ...] = (0.35, 0.45, 0.50, 0.55, 0.65)
    eval_epsilon: float = 0.0
    input_dim: int = 5
    hidden_sizes: Tuple[int, ...] = (128, 128)

    def action_table(self) -> List[Tuple[float, float, float]]:
        """Return the discrete action set shared with the trainer."""
        rolls = [math.radians(value) for value in self.roll_levels_deg]
        yaw_rates = [math.radians(value) for value in self.yaw_rate_levels_deg]
        actions: List[Tuple[float, float, float]] = []
        for roll in rolls:
            for yaw_rate in yaw_rates:
                for throttle in self.throttle_levels:
                    throttle_clamped = min(max(throttle, 0.0), 1.0)
                    actions.append((roll, yaw_rate, throttle_clamped))
        return actions


class DQNGuidanceController:
    """Guidance controller that queries a trained DQN model for roll/yaw/throttle commands."""

    def __init__(self, params: DQNGuidanceParams | None = None, *, context: GuidanceContext | None = None):
        self._torch = _require_torch()
        self.params = params or DQNGuidanceParams()
        self.context = context
        self.pitch_cmd = math.radians(self.params.pitch_deg)
        self.device = self._torch.device("cpu")
        self.actions = self.params.action_table()
        self._reset_history()
        self.model = self._load_model(self.params.model_path)
        self.model.eval()

    def _load_model(self, path: Path) -> DQNPolicy:
        checkpoint = self._torch.load(path, map_location=self.device, weights_only=True)
        input_dim = int(checkpoint.get("input_dim", self.params.input_dim))
        hidden_sizes = tuple(checkpoint.get("hidden_sizes", self.params.hidden_sizes))
        num_actions = len(self.actions)
        model = DQNPolicy(input_dim, hidden_sizes, num_actions)
        model.load_state_dict(checkpoint["model_state"])
        return model

    def _reset_history(self) -> None:
        self.prev_horizontal = 0.0
        self.prev_vertical = 0.0

    def _observation_from_measurement(self, camera_measurement: CameraMeasurement) -> TorchTensor:
        horizontal = camera_measurement.horizontal_angle or 0.0
        vertical = camera_measurement.vertical_angle or 0.0
        in_frame = 1.0 if camera_measurement.in_frame else 0.0
        obs = self._torch.tensor(
            [
                horizontal,
                vertical,
                in_frame,
                self.prev_horizontal,
                self.prev_vertical
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.prev_horizontal = horizontal
        self.prev_vertical = vertical
        return obs.unsqueeze(0)

    def _fallback_command(self) -> InterceptorCommand:
        self._reset_history()
        return InterceptorCommand(
            attitude=quat_from_euler(0.0, self.pitch_cmd, 0.0),
            yaw_rate=0.0,
            throttle=self.params.hover_throttle,
        )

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
        if not camera_measurement.in_frame or camera_measurement.horizontal_angle is None:
            return self._fallback_command()

        obs = self._observation_from_measurement(camera_measurement)
        with self._torch.no_grad():
            q_values = self.model(obs)

        if self.params.eval_epsilon > 0.0 and random.random() < self.params.eval_epsilon:
            action_idx = random.randrange(len(self.actions))
        else:
            # print("AKSLDFJ")
            action_idx = int(self._torch.argmax(q_values, dim=1).item())
        roll_cmd, yaw_rate_cmd, throttle_cmd = self.actions[action_idx]
        print(f"roll_cmd: {roll_cmd}, yaw_rate_cmd: {yaw_rate_cmd}, throttle_cmd: {throttle_cmd}")
        
        return InterceptorCommand(
            attitude=quat_from_euler(0.0, self.pitch_cmd, roll_cmd),
            yaw_rate=yaw_rate_cmd,
            throttle=throttle_cmd,
        )
