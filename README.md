# sim_control_algorithms

Private guidance controllers for internal use.

This repo implements multiple guidance “controllers” that can drive `sim_core` via the `sim_apps` CLI.
It is kept separate so `sim_core` (and potentially `sim_apps`) can be shared publicly without disclosing internal algorithms.

## What’s here
- Controller implementations (IBVS variants, MPC, visual pursuit/bearing/yaw, scripted controllers, etc.)
- `sim_control_algorithms.context.GuidanceContext` — shared context passed to controllers
- `sim_control_algorithms.registry.GUIDANCE_REGISTRY` — name → controller factory mapping used by `sim_apps`
- `visual_bearing_shared` — adapter that runs shared `aves-control` visual-bearing algorithm in simulation
- Conformance vectors for shared visual-bearing adapter under `tests/conformance_vectors/`

## Install (local multi-repo checkout)
Recommended folder layout:

```
code/
  sim_core/
  sim_apps/
  sim_control_algorithms/
```

Then:

```bash
python -m pip install -e ../sim_core
python -m pip install -e ../aves-control
python -m pip install -e .
```

## Shared visual-bearing (flight/sim common core)
Use guidance name `visual_bearing_shared` in `sim_apps` to run the adapter backed by `aves-control` algorithm core.

Conformance regression:

```bash
cd ../control-algorithms
PYTHONPATH=. python -m unittest discover -s tests -p 'test_visual_bearing_shared_conformance.py' -v
```

## Use via sim_apps
With this repo installed, `sim_apps.main` exposes `--guidance` choices from `GUIDANCE_REGISTRY`:

```bash
python -m sim_apps.main --guidance visual_pursuit
python -m sim_apps.main --guidance visual_yaw --scenario visual_yaw
```

If this repo is not installed, you can still run `sim_apps.main` using `--controller package.module:ControllerClass`.

## Heavy dependencies (DQN / torch)
Some controllers may rely on heavy or optional dependencies (e.g. torch). Keep those imports **lazy**:
- `sim_control_algorithms.registry` must be cheap to import.
- Optional controllers should import their heavy dependencies only inside the factory (i.e. only when selected).
