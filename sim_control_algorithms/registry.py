from __future__ import annotations

from collections.abc import Callable
import importlib.util

from sim_core.config import ScenarioConfig

try:
    from sim_control_algorithms.context import GuidanceContext
    from sim_control_algorithms.ibvs import IBVSController, IBVSParams
    from sim_control_algorithms.ibvs_ambush import IBVSAmbushController, IBVSAmbushParams
    from sim_control_algorithms.ibvs_tma import IBVSTMAController, IBVSTMAParams
    from sim_control_algorithms.ibvs_tma_conservative import IBVSTMAConservativeController, IBVSTMAConservativeParams
    from sim_control_algorithms.visual_pursuit import VisualPursuitController, VisualPursuitParams
    from sim_control_algorithms.parallel_nav import ParallelNavigationController, ParallelNavParams
    from sim_control_algorithms.visual_bearing import VisualBearingController, VisualBearingParams
    from sim_control_algorithms.visual_bearing_shared import SharedVisualBearingController, SharedVisualBearingParams
    from sim_control_algorithms.visual_bearing_stateful import VisualBearingStateMachineController, VisualBearingStatefulParams
    from sim_control_algorithms.mpc_guidance import MPCGuidanceController, MPCGuidanceParams
    from sim_control_algorithms.visual_yaw import VisualYawController, VisualYawParams
    from sim_control_algorithms.scripted import ScriptedCommand, ScriptedCommandController, ScriptedCommandSequenceController
    HAS_GUIDANCE = True
except (ImportError, OSError):
    GuidanceContext = None  # type: ignore[assignment]
    HAS_GUIDANCE = False

GuidanceFactory = Callable[[GuidanceContext], object]


def build_guidance_registry() -> dict[str, GuidanceFactory]:
    if not HAS_GUIDANCE:
        return {}
    registry: dict[str, GuidanceFactory] = {
        "visual_pursuit": lambda ctx: VisualPursuitController(VisualPursuitParams(), context=ctx),
        "parallel_nav": lambda ctx: ParallelNavigationController(ParallelNavParams(), context=ctx),
        "visual_bearing": lambda ctx: VisualBearingController(VisualBearingParams(), context=ctx),
        "visual_bearing_shared": lambda ctx: SharedVisualBearingController(SharedVisualBearingParams(), context=ctx),
        "visual_bearing_stateful": lambda ctx: VisualBearingStateMachineController(
            VisualBearingStatefulParams(), context=ctx
        ),
        "mpc_guidance": lambda ctx: MPCGuidanceController(MPCGuidanceParams(), context=ctx),
        "mpc": lambda ctx: MPCGuidanceController(MPCGuidanceParams(), context=ctx),
        "visual_yaw": lambda ctx: VisualYawController(VisualYawParams(), context=ctx),
        "ibvs": lambda ctx: IBVSController(IBVSParams(), context=ctx),
        "ibvs_ambush": lambda ctx: IBVSAmbushController(IBVSAmbushParams(), context=ctx),
        "ibvs_tma": lambda ctx: IBVSTMAController(IBVSTMAParams(), context=ctx),
        "ibvs_tma_conservative": lambda ctx: IBVSTMAConservativeController(
            IBVSTMAConservativeParams(), context=ctx
        ),
        "scripted": lambda ctx: ScriptedCommandController(
            ScriptedCommand(**ctx.config.guidance_params.get("command", {}))
        ),
        "scripted_sequence": lambda ctx: ScriptedCommandSequenceController(
            [ScriptedCommand(**cmd) for cmd in ctx.config.guidance_params.get("command_sequence", [])]
        ),
    }
    if importlib.util.find_spec("torch") and importlib.util.find_spec("sim_control_algorithms.dqn_guidance"):
        def _dqn_factory(ctx: GuidanceContext) -> object:
            from sim_control_algorithms.dqn_guidance import DQNGuidanceController, DQNGuidanceParams

            return DQNGuidanceController(DQNGuidanceParams(), context=ctx)

        registry["dqn_guidance"] = _dqn_factory
    return registry


GUIDANCE_REGISTRY = build_guidance_registry()


def tune_config_for_guidance(cfg: ScenarioConfig, guidance: str) -> None:
    """Adjust camera/dynamics parameters to suit the guidance flavor."""
    guidance = guidance.lower()
    if guidance in ("visual_pursuit"):
        cfg.camera.pitch_deg = 0.0
    elif guidance in ("visual_yaw"):
        cfg.camera.pitch_deg = 35.0
    elif guidance in ("dqn_guidance"):
        cfg.camera.pitch_deg = 0.0
    elif guidance == "ibvs":
        cfg.camera.pitch_deg = -12.0
    elif guidance == "ibvs_ambush":
        cfg.camera.pitch_deg = 12.0
    elif guidance == "ibvs_tma":
        cfg.camera.pitch_deg = 10.0
    elif guidance == "ibvs_tma_conservative":
        cfg.camera.pitch_deg = 10.0
    elif guidance in ("visual_bearing", "visual_bearing_shared", "visual_bearing_stateful", "mpc", "mpc_guidance"):
        cfg.camera.pitch_deg = 35.0
    else:
        cfg.camera.pitch_deg = -20.0
        cfg.timing.duration = 160.0
