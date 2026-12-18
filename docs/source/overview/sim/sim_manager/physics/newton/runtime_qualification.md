# Newton Runtime Qualification

```{currentmodule} embodichain.lab.sim
```

Newton runtime qualification is more specific than the backend name.
`physics: newton` selects the integration, but the resolved solver, device,
finalized scene contents, and requested operation determine what is actually
supported.

## Current solver/device matrix

This matrix describes the current EmbodiChain integration. An upstream solver
feature does not imply that every asset or operation exposes it here.

| Solver/device path | Rigid/articulation stepping | Deformables | `ContactSensor` | Qualification boundary |
| :--- | :--- | :--- | :--- | :--- |
| MuJoCo-Warp, CUDA | Supported | No | Geometry + impulse | Primary articulated-rigid path. |
| MuJoCo-Warp, CPU | Supported | No | Unsupported | CPU contact buffers are not exposed to the sensor. |
| XPBD, CUDA | Supported | Scene-dependent | Geometry-only where available | Validate the exact joints, assets, and task. |
| VBD, CUDA | Limited by scene | Volume/surface | Geometry-only where available | Deformable-focused path. |
| DexUni composed, CUDA | Supported, including interaction with deformables | Cloth, tetrahedral soft bodies, and material-point volumes | Scene-dependent | See {doc}`dexuni` for supported scene combinations and the contact requirements below. |
| {ref}`DexUniCHA <dexunicha>`, CUDA | Supported | Panel cloth and tetrahedral soft bodies | Check capabilities at runtime | Use one Arena for mixed rigid and deformable scenes. Rigid-only scenes support selected-Arena reset. |
| DexUni, CUDA, adjoint | Functional rigid dynamics (`env.differentiation.mode: dynamics`) | Unsupported | Differentiable contact forces (`DifferentiableContactView`) / `contact_impulse` (`num_substeps=1`) | CUDA dense `pure_mujoco` (`nv <= 60`, `newton` + `implicitfast` + `pyramidal`, `condim` in `{1, 3}`, 11 primitive + 6 convex mesh pairs; per-world static mocap roots and static body/geom poses require post-`0.7.0` DexSim adjoint); rejects equalities, tendons, frictionloss, springs, gravcomp, and external contacts. |
| Semi-implicit, CUDA, gradients | Owned FK (`env.differentiation.mode: kinematics`) or legacy Warp callbacks | Unsupported | Unsupported | Kinematics-only; does not advance Newton dynamics or collisions. |

The matrix is an admission guide, not a substitute for a task-level rollout.
Joint types, source assets, contact geometry, deformable topology, and runtime
controls can narrow support further.

## Resolve before qualifying

Composed DexUni resolves body ownership and contact settings from the complete scene.
Check the solver configuration and device after {meth}`SimulationManager.prepare`.

```python
sim.prepare()
print(sim.physics.solver_type)
print(sim.spawn_result.get_solver_diagnostics())
print(sim.device)
```

The startup summary also reports the resolved solver, device, substep count,
CUDA Graph state, and renderer. Record these values with test or benchmark
results. A configuration that merely decodes successfully has not yet passed
runtime qualification.

Composed DexUni reports geometry and impulses for rigid-only scenes with dynamic joints
and default ownership. Cloth and tetrahedral soft-body scenes can include both
geometry-only and impulse-bearing rows. In material-point scenes, use particle
state for task evidence. `ContactSensor` reports are unavailable in those scenes.

For tasks that use a contact sensor, check which quantities the query provides.

```python
capabilities = contact_sensor.contact_capabilities
if not capabilities.geometry:
    raise RuntimeError("This runtime does not expose contact geometry.")
```

Geometry and impulse availability are distinct. Zero-valued impulse fields on
a geometry-only path do not mean that no contact candidate exists. See
{doc}`../../../sensors/contact_sensor` for filtering, frames, batching, and
capacity behavior.

## Deformable admission checks

Tetrahedral soft bodies and surface cloth use `VolumeDeformableObjectCfg` and
`SurfaceDeformableObjectCfg`. The current integration requires:

- CUDA execution;
- `dexuni` (composed or CHA), `xpbd`, `semi_implicit`, or `vbd` as the configured solver;
- `requires_grad=False`;
- every deformable declaration before the first `prepare()`/scene finalization.

This check does not claim identical material, self-collision, articulation, or
contact behavior across the admitted solvers. Qualify the complete scene. For a
robot plus deformable, start with {doc}`dexuni` and account for its rigid-contact
boundary.

A volume with `model.kind: material_point` requires composed DexUni with a supporting
DexSim build. After `prepare()`, step the scene and verify that a manager reset
restores the selected arenas and their material history. See
{doc}`material_points` for the configuration and reset example.

## Collision and contact qualification

The selected solver determines which collision path is active:

- MuJoCo-Warp can use its internal contacts or Newton-generated rigid contacts,
  controlled by its solver configuration.
- XPBD and VBD consume solver-specific subsets of Newton collision/contact
  data; verify geometry and impulse capabilities at runtime.
- Composed DexUni owns particle-shape collision generation. An external
  `collision_cfg` does not add rigid contacts. USD deformable collision
  filters require the MJVBD point-contact path.
- DexUniCHA uses the external pipeline. Keep `collision_cfg` enabled and
  set `collision_cfg.enable_rigid_soft_full_surface_contact` to `True` to
  include face and edge contacts.

Do not tune external pipeline capacities or margins until the active solver is
known to consume that pipeline. When reducing collision refresh frequency,
measure penetration and contact continuity at the same physics/control timing.

## Differentiable route

Newton gradient mode (`requires_grad=True`, which disables Newton step CUDA
Graph capture) supports three explicit differentiable paths through
{class}`~embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv`:

1. **Functional kinematics (`env.differentiation.mode: kinematics`)** or
   **legacy Warp callbacks** (omitting `env.differentiation`, e.g.,
   `FrankaReachApgEnv`) with `solver_type: "semi_implicit"`:

   ```python
   from embodichain.lab.sim.cfg import NewtonPhysicsCfg

   physics_cfg = NewtonPhysicsCfg(
       device="cuda:0",
       solver_cfg={"solver_type": "semi_implicit"},
       requires_grad=True,
       use_cuda_graph=False,
   )
   ```

   This evaluates owned Newton FK or task-defined Warp kernels without stepping
   Newton dynamics or collision pipelines.

2. **Functional rigid dynamics (`env.differentiation.mode: dynamics`)** with
   CUDA DexUni's `composed` kernel (`pure_mujoco`) and an enabled native MuJoCo
   adjoint (`solver_cfg.adjoint` / DexSim `MuJoCoAdjointCfg`). The analytic
   adjoint manages its own forward CUDA graph, automatically aligns
   `mujoco_options["njmax"]` to a multiple of 16 across worlds, enables convex
   mesh contact differentiation by default (`mesh_contact_mode="manifold"`;
   pass `mujoco_options={"enable_multiccd": True}` for non-plane mesh pairs),
   warns on uncovered collider pairs (`unsupported_pair_policy="warn"`), and
   records per-world `adjoint_valid` / `adjoint_invalid_reason` flags on
   `FunctionalSolverState.history`. Verify locally with
   `python -m scripts.ci.check_mujoco_adjoint`. The current adjoint requires
   dense CUDA models (`nv <= 60`), native MuJoCo contacts
   (`update_data_interval=1`), `newton` + `implicitfast` + `pyramidal` cone,
   and `condim` in `{1, 3}`; per-world static mocap fixed-base roots
   (`nmocap > 0`) and per-world static body/geom poses require an updated
   DexSim adjoint build (DexSim `0.7.0` rejects `nmocap > 0`). Equalities,
   tendons, `dof_frictionloss`, passive springs, `gravcomp`, elliptic cones,
   and `condim` in `{4, 6}` remain unsupported. See
   {ref}`dexuni-mujoco-adjoint` for the full parameter table and coverage
   boundary.

3. **Functional neural dynamics (`env.differentiation.mode: ndm`)** with a
   functional effort provider such as NeRD (`num_substeps=1`,
   `collision_cfg=None`, `joint_f` inputs), supported on the pinned DexSim
   `0.7.0` build.

Managed functional training runs on headless `NoRender` isolated scenes
(`arena_collision_policy="isolated"`, `Scene.functional_step(..., publish=False)`)
without ordinary manager terms, sensors, recording, or live `sim.update()`
calls. See {doc}`/overview/rl/model_based` for configuration and BPTT
strategies and the {doc}`Grad-AdvDR guide </overview/rl/adversarial_dr>`
for training with bounded physical parameters.

## CUDA Graph and rendering status

For ordinary CUDA simulation, `use_cuda_graph=True` is a request rather than
proof that capture completed. Distinguish pending, captured, and disabled
states in the startup summary. Model changes and particle contact-material
schedules can invalidate or disable replay.

`sync_to_renderer=None` preserves DexSim's consumer-aware policy. Camera
rendering and the post-reset observation path synchronize on demand, so camera
qualification does not require forcing every-step publication. Test the first
frame after `prepare()` and immediately after reset for camera-dependent tasks.

## Minimum task-level check

For the exact solver/device pair, exercise construction, `prepare()`, one
physics step, reset, observation/state readback, and teardown. For training,
run across at least one episode boundary and check that observations, targets,
velocities, forces, and statistics restart consistently. Compare backends by
task success, penetration, settling, joint tracking, and contact continuity—not
by expecting identical trajectories.

Use the [Newton Solver Guide](https://newton-physics.github.io/newton/stable/solvers/index.html)
for native feature and joint-support tables, and the
[Solver Tuning Reference](https://newton-physics.github.io/newton/stable/concepts/simulation_tuning_solvers.html)
for upstream tuning guidance. This page remains limited to EmbodiChain's
integration qualification.
