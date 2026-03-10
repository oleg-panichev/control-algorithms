from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from sim_control_algorithms.context import GuidanceContext
from sim_control_algorithms.visual_bearing_shared import SharedVisualBearingController, SharedVisualBearingParams
from sim_core.config import ScenarioConfig
from sim_core.math_utils import euler_from_quat
from sim_core.state_types import ArdupilotAttitudeMeasurement, CameraMeasurement, CompassMeasurement, KinematicState


class SharedVisualBearingConformanceTest(unittest.TestCase):
    def test_conformance_vectors(self):
        vectors = _load_vectors()
        for vector in vectors:
            with self.subTest(vector=vector["name"]):
                self._run_vector(vector)

    def _run_vector(self, vector: dict):
        params = SharedVisualBearingParams(**vector["params"])
        context = GuidanceContext(config=ScenarioConfig())
        algorithm_consumer = SharedVisualBearingController(params, context=context)
        simulation_consumer = SharedVisualBearingController(params, context=context)
        tolerance = float(vector.get("tolerance", 1e-6))

        for step in vector["steps"]:
            camera = _camera_from_step(step["camera"], ts=float(step["ts"]))
            attitude = _attitude_from_step(step["attitude"], ts=float(step["ts"]))
            interceptor = _kinematic_state(ts=float(step["ts"]))
            target = _kinematic_state(ts=float(step["ts"]))
            compass = CompassMeasurement(
                timestamp=float(step["ts"]),
                roll=attitude.roll,
                pitch=attitude.pitch,
                yaw=attitude.yaw,
                valid=attitude.valid,
            )

            algorithm_input = algorithm_consumer._prepare_algorithm_input(
                camera_measurement=camera,
                attitude_measurement=attitude,
                interceptor_state=interceptor,
                target_state=target,
                dt=float(step["dt"]),
            )
            algorithm_output = algorithm_consumer._algorithm.step(algorithm_input)
            expected_algorithm = step["expected_algorithm"]
            self.assertEqual(algorithm_output.command_type, expected_algorithm["command_type"])
            self.assertEqual(algorithm_output.quality, expected_algorithm["quality"])
            if "reason" in expected_algorithm:
                self.assertEqual(algorithm_output.reason, expected_algorithm["reason"])
            if "roll_deg" in expected_algorithm:
                assert algorithm_output.roll_deg is not None
                self.assertAlmostEqual(float(algorithm_output.roll_deg), float(expected_algorithm["roll_deg"]), delta=tolerance)
            if "pitch_deg" in expected_algorithm:
                assert algorithm_output.pitch_deg is not None
                self.assertAlmostEqual(float(algorithm_output.pitch_deg), float(expected_algorithm["pitch_deg"]), delta=tolerance)
            if "yaw_rate_deg_s" in expected_algorithm:
                assert algorithm_output.yaw_rate_deg_s is not None
                self.assertAlmostEqual(
                    float(algorithm_output.yaw_rate_deg_s),
                    float(expected_algorithm["yaw_rate_deg_s"]),
                    delta=tolerance,
                )
            if "throttle_01" in expected_algorithm:
                assert algorithm_output.throttle is not None
                self.assertAlmostEqual(float(algorithm_output.throttle), float(expected_algorithm["throttle_01"]), delta=tolerance)

            sim_command = simulation_consumer.compute_command(
                camera_measurement=camera,
                compass_measurement=compass,
                attitude_measurement=attitude,
                interceptor_state=interceptor,
                target_state=target,
                dt=float(step["dt"]),
            )
            sim_yaw, sim_pitch, sim_roll = euler_from_quat(sim_command.attitude)
            sim_yaw_rate_deg_s = 0.0 if sim_command.yaw_rate is None else math.degrees(float(sim_command.yaw_rate))

            expected_sim = step["expected_sim"]
            self.assertAlmostEqual(math.degrees(sim_roll), float(expected_sim["roll_deg"]), delta=tolerance)
            self.assertAlmostEqual(math.degrees(sim_pitch), float(expected_sim["pitch_deg"]), delta=tolerance)
            self.assertAlmostEqual(sim_yaw_rate_deg_s, float(expected_sim["yaw_rate_deg_s"]), delta=tolerance)
            self.assertAlmostEqual(float(sim_command.throttle), float(expected_sim["throttle"]), delta=tolerance)
            self.assertAlmostEqual(sim_yaw, 0.0, delta=1e-6)


def _load_vectors() -> list[dict]:
    path = Path(__file__).resolve().parent / "conformance_vectors" / "visual_bearing_shared.json"
    loaded = json.loads(path.read_text(encoding="utf-8"))
    vectors = loaded.get("vectors")
    if not isinstance(vectors, list):
        raise ValueError("invalid conformance vectors file: expected top-level 'vectors' list")
    return vectors


def _camera_from_step(step: dict, *, ts: float) -> CameraMeasurement:
    horizontal_angle = step.get("horizontal_angle_rad")
    vertical_angle = step.get("vertical_angle_rad")
    direction = None
    if horizontal_angle is not None and vertical_angle is not None:
        horizontal = float(horizontal_angle)
        vertical = float(vertical_angle)
        cos_vertical = math.cos(vertical)
        direction = (
            cos_vertical * math.cos(horizontal),
            cos_vertical * math.sin(horizontal),
            -math.sin(vertical),
        )
    return CameraMeasurement(
        timestamp=ts,
        horizontal_angle=None if horizontal_angle is None else float(horizontal_angle),
        vertical_angle=None if vertical_angle is None else float(vertical_angle),
        pixel_x=None,
        pixel_y=None,
        direction=direction,
        in_frame=bool(step.get("in_frame", False)),
        valid=bool(step.get("valid", False)),
    )


def _attitude_from_step(step: dict, *, ts: float) -> ArdupilotAttitudeMeasurement:
    return ArdupilotAttitudeMeasurement(
        timestamp=ts,
        roll=float(step.get("roll_rad", 0.0)),
        pitch=float(step.get("pitch_rad", 0.0)),
        yaw=float(step.get("yaw_rad", 0.0)),
        roll_rate=float(step.get("roll_rate_rad_s", 0.0)),
        pitch_rate=float(step.get("pitch_rate_rad_s", 0.0)),
        yaw_rate=float(step.get("yaw_rate_rad_s", 0.0)),
        valid=bool(step.get("valid", True)),
    )


def _kinematic_state(*, ts: float) -> KinematicState:
    return KinematicState(
        x=0.0,
        y=0.0,
        z=0.0,
        vx=0.0,
        vy=0.0,
        vz=0.0,
        roll=0.0,
        pitch=0.0,
        yaw=0.0,
        t=ts,
    )


if __name__ == "__main__":
    unittest.main()
