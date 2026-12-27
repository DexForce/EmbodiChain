# Newton Physics Backend

```{currentmodule} embodichain.lab.sim
```

Start with **DexUni** for new robot simulations. Use `NewtonPhysicsCfg`
in Python or `physics: newton` in a Gym environment file. The configuration
selects the Newton backend with DexUni as its default solver. Choose
`device="cpu"` for a simple rigid scene or `device="cuda:0"` for GPU batches
and supported deformables.

## DexUni kernels

DexUni is the default Newton solver configuration. It supports rigid scenes
and scenes that combine articulated robots with cloth, tetrahedral soft bodies,
or material points.
Leave `solver_cfg` unset for the scene-selected `composed` kernel. Select
{ref}`DexUniCHA <dexunicha>` with `solver_type="dexuni"` and `kernel="cha"`
for sewn cloth with explicit panel materials. Both use the Newton backend.
The following example selects the composed kernel.

```python
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg

sim_config = SimulationManagerCfg(
    physics_cfg=NewtonPhysicsCfg(
        device="cuda:0",
        physics_dt=0.01,
        num_substeps=10,
        solver_cfg={"solver_type": "dexuni"},
        collision_cfg=None,
    )
)
```

(dexuni-automatic-dispatch)=
## Configure a composed DexUni scene

Declare every initial robot and object before {meth}`SimulationManager.prepare`.
DexUni resolves body ownership and contact handling from the complete scene
during preparation. Leave ownership selectors unset to use the scene defaults.

For rigid, cloth, and tetrahedral soft-body scenes, use `contact_mode="auto"`
for automatic contact selection. For cloth and tetrahedral soft bodies,
`vbd_options.iterations` controls the iteration count. To simulate granular or
other particle-based materials, declare a volume with `model.kind: material_point`
and configure `particle_options`. See {doc}`newton/material_points` for the
material and grid settings.

Call `sim.spawn_result.get_solver_diagnostics()` after preparation to inspect
the resolved settings. See {doc}`newton/dexuni` for supported scene combinations.

## Explicit solver selection

Choose a concrete solver when an algorithm or solver-specific parameter must be
fixed. EmbodiChain mapping configs recognize `dexuni`, `mujoco_warp`
(or `mjwarp`), `xpbd`, `semi_implicit`, `featherstone`, and `vbd`. A DexSim
`NewtonSolverCfg` object can also be assigned directly.

Setting `requires_grad=True` enables Newton gradient mode across three
differentiable paths: owned Newton FK (`mode: kinematics`) or legacy Warp
callbacks with the default or any non-CHA Newton solver (without stepping
dynamics), CUDA DexUni's `composed` kernel with an enabled
`solver_cfg.adjoint` ({ref}`DexUni MuJoCo adjoint <dexuni-mujoco-adjoint>`) for
rigid-body `mode: dynamics`, or a gradient-capable functional dynamics provider
(such as NeRD) for `mode: ndm`. `DexUniCHA` rejects `requires_grad=True`. See
{doc}`newton/runtime_qualification` before treating a successfully decoded
configuration as a supported runtime path.

## Configuration reference

Scene parameters belong to `NewtonPhysicsCfg`; per-object collision, material,
and joint properties belong to asset configurations. Default-backend fields
such as `gpu_memory`, `bounce_threshold`, and `enable_ccd` do not belong here.

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `physics_dt` | `0.01` | One EmbodiChain physics step in seconds. |
| `device` | `"cuda:0"` | Compute device; explicit CPU execution remains solver/asset dependent. |
| `gravity` | `[0.0, 0.0, -9.81]` | World-frame acceleration in m/s². |
| `num_substeps` | `10` | Solver substeps per physics step; interval is `physics_dt / num_substeps`. |
| `solver_cfg` | `None` | Preserve native DexUni defaults; mappings or native configs select a solver family and its options. |
| `collision_cfg` | `NewtonCollisionPipelineCfg()` | External Newton collision pipeline. Keep it for DexUniCHA. Composed DexUni manages its own contacts and can use `None`. |
| `requires_grad` | `False` | Enable differentiable execution for owned Newton FK / legacy Warp callbacks (default or any non-CHA solver), CUDA DexUni with `solver_cfg.adjoint` enabled (`dynamics`), or a gradient-capable provider (`ndm`). Rejected by `DexUniCHA`. Disables Newton step CUDA Graph capture (the MuJoCo adjoint manages its own forward graph). |
| `use_cuda_graph` | `True` | Request graph capture when supported; unavailable on CPU and disabled in gradient mode. |
| `sync_to_renderer` | `None` | Preserve DexSim's automatic render-sync policy; cameras still synchronize on demand. |
| `debug_mode` | `False` | Enable additional runtime diagnostics. |
| `suppress_warp_kernel_logs` | `True` | Suppress Warp startup and kernel compilation chatter, but not warnings or errors. |

The external `collision_cfg` only matters when the resolved solver consumes
that pipeline. It does not force a solver to use those contacts. Tune collision
capacity, refresh intervals, and margins only after confirming the active
collision path.

## What to read next

- {doc}`newton/dexuni` — DexUni capabilities, configuration, and current
  limitations.
- {doc}`newton/runtime_qualification` — solver/device capability matrix and
  post-`prepare()` qualification workflow.
- {doc}`../../sim_volume_deformable_object` and {doc}`../../sim_surface_deformable_object`
  cover EmbodiChain deformable configuration and runtime state.

For Newton-native solver internals and tuning, refer directly to the
[official solver documentation](https://newton-physics.github.io/newton/stable/solvers/index.html)
and [solver tuning reference](https://newton-physics.github.io/newton/stable/concepts/simulation_tuning_solvers.html).

```{toctree}
:maxdepth: 1
:caption: Newton topics

newton/dexuni
newton/runtime_qualification
```

## Mesh query acceleration

`NewtonPhysicsCfg.mesh_bvh_constructor` selects the mesh BVH constructor used
for mesh and heightfield ray queries. Its default `None` preserves the engine
configuration. Large CUDA terrain scans can select `"cubql"`. The constructor
changes the acceleration structure while preserving the mesh geometry and
physical contact parameters.
