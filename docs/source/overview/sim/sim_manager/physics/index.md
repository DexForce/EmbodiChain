# Physics

```{currentmodule} embodichain.lab.sim
```

## Backend selection

For new scenes, choose **Newton** with **DexUni**. Newton is the backend
and DexUni is its default solver. You can use one configuration for a
rigid robot and later add supported deformables on CUDA.

```python
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg

cfg = SimulationManagerCfg(physics_cfg=NewtonPhysicsCfg(device="cpu"))
```

In a Gym environment file, set `physics: newton`. The Python constructor
`SimulationManagerCfg()` without a physics configuration retains the
Default backend. Choose a backend explicitly to make the intended physics
clear.

| Backend | Python configuration | When to choose it |
| --- | --- | --- |
| {doc}`Newton <newton>` | `NewtonPhysicsCfg` | Start with {doc}`DexUni <newton/dexuni>` for rigid bodies, articulated robots and coupled deformables. |
| {doc}`Default <default>` | `DefaultPhysicsCfg` | Reproduce a Constraint Dynamics baseline or use Default-only features such as generic USD constraints. |

Rendering is configured separately through `render_cfg`. A headless run can
still render offscreen camera images.

## Supported capabilities

This table describes the current EmbodiChain integration. A feature in an
upstream solver does not imply that every asset or operation exposes it here.

| Capability | Newton | Default |
| :--- | :--- | :--- |
| Rigid objects and articulations | Supported | Supported |
| Cloth and soft bodies | Supported on GPU | Unsupported |
| Material-point volumes | {doc}`Supported on CUDA with DexUni <newton/material_points>` | Unsupported |
| Manager rigid constraints | {doc}`Fixed welds </tutorial/rigid_constraint>` within composed DexUni's dynamic MuJoCo partition | Native fixed joints |
| Camera and stereo camera | Supported | Supported |
| `ContactSensor` | Solver/device dependent | Supported on CPU and GPU |
| Differentiable simulation | Owned Newton FK (`kinematics`, any non-CHA solver), CUDA DexUni `pure_mujoco` adjoint (`dynamics`), or functional `ndm` providers | Unsupported |

See {doc}`../../sensors/backend_support` for sensor-specific solver, device,
and SDK requirements.

After `prepare()`, check `sim.physics.solver_type` and the capabilities
of your sensors. The {doc}`Newton runtime matrix <newton/runtime_qualification>`
covers the solver, device and scene combinations. Validate trajectories and
contact responses again when changing physics backends.

## Common configuration and devices

All backends inherit these parameters from {class}`~cfg.PhysicsBackendCfg`:

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `physics_dt` | `0.01` | Duration of one EmbodiChain physics step, in seconds. |
| `device` | `"cuda:0"` for Newton, `"cpu"` for Default | Compute device for physics and environment tensors. Solver/device restrictions still apply. |
| `gravity` | `[0.0, 0.0, -9.81]` | World-frame acceleration in m/s². |

`physics_cfg.device` owns the backend default. An explicit
`SimulationManagerCfg(device=...)` overrides it; the legacy `sim_device`
argument is an alias. `gpu_id` selects the rendering GPU and supplies the index
for an unindexed `"cuda"` device. Keep explicit compute and render GPU indices
consistent with the intended deployment. Omitting Gym's `--device` preserves
the configured value or backend default; an explicit `--device cpu` also applies
to Newton, subject to the selected solver and asset restrictions.

Python chooses a backend through `physics_cfg`. Gym files declare `physics`
and a matching `physics_config`; an environment component owns both fields and
its deployment cannot override either. Use `--physics newton` to select the Newton variant of a deployment
that declares both backends. For a single environment file, the flag can only
confirm its own choice. See {doc}`/guides/configuration` for paired examples.

## Physics, control, and solver time

| Interval | Definition | Example |
| :--- | :--- | :--- |
| Physics step | `physics_dt` | `0.01 s` (100 Hz) |
| Gym control step | `physics_dt * sim_steps_per_control` | `0.01 * 4 = 0.04 s` (25 Hz) |
| Newton solver substep | `physics_dt / num_substeps` | `0.01 / 10 = 0.001 s` (1 kHz) |

In this example, one control action spans four physics steps and forty Newton
solver substeps. Increasing Newton's `num_substeps` refines integration without
changing the control period. Reducing `physics_dt` also changes the control
period unless `sim_steps_per_control` is adjusted. Rendering and visualization
publication have their own cadence and do not define the control frequency.

```{toctree}
:maxdepth: 1

newton
default
```
