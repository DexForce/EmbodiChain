# DexUni: Unified Physics for Embodied AI

Developed by the **DexForce Simulation Engine Team**, **DexUni** is a
GPU-accelerated physics solver for robot interaction and embodied AI. It brings
articulated robots and rigid objects into a common scene workflow with cloth,
tetrahedral soft bodies, pneumatic membranes, cables, and material-point
models. DexUni configures dynamics from the declared objects during scene
preparation.

DexUni is designed for tasks where contact changes an object's motion or shape:
folding a garment, squeezing a soft object, loading a flexible bag, or moving
granular material with a tool. DexUni is the default solver configuration for
DexSim's Newton backend in EmbodiChain.

## Choose a kernel

| Scene | `solver_cfg` | Contact configuration |
| :--- | :--- | :--- |
| Rigid bodies, ordinary cloth, soft bodies, cables or material points | Omit the field for `kernel="composed"` | The solver selects its own contact path. Use `solver_cfg.collision_options` for composed contact settings. |
| Sewn cloth with anisotropic panel materials, optionally with a robot or a soft body | `{"solver_type": "dexuni", "kernel": "cha"}` | Keep the external Newton `collision_cfg` enabled. |

(dexunicha)=
### DexUniCHA

DexUniCHA runs on Newton with CUDA and `requires_grad=False`.
Use a single Arena when combining deformables with
rigid bodies or articulations. The settings below enable face and edge
contacts between rigid and deformable objects.

```python
from embodichain.lab.sim.cfg import NewtonPhysicsCfg

physics_cfg = NewtonPhysicsCfg(
    device="cuda:0",
    solver_cfg={
        "solver_type": "dexuni",
        "kernel": "cha",
        "cha_options": {"nonlinear_iterations": 4},
    },
    collision_cfg={"enable_rigid_soft_full_surface_contact": True},
)
```

Pass `physics_cfg` to `SimulationManagerCfg`. Python callers can also supply
DexSim's `DexUniCHASolverCfg` directly as `solver_cfg`. The mapping uses
`cha_options` for CHA settings. Leave composed options such as
`vbd_options` and `mujoco_options` unset. After `sim.prepare()`,
`sim.physics.solver_type` reports `"dexunicha"` and
`sim.spawn_result.get_solver_diagnostics()["kernel"]` reports `"cha"`.

Provide {ref}`panel materials <cha-cloth-panels>` for every CHA cloth.
Use {ref}`whole-scene USD import <composite-usd-import>` for authored seams.
Rigid mounts, deformable collision filters and cables require the composed
kernel. For a runnable example with generated cloth and a tetrahedral cube,
run the following from the repository root.

```bash
embodichain run-example sim/dexunicha/cloth_and_gel --headless
```

For a browser view, replace `--headless` with `--viser` for
{doc}`Viser <../../../visualization/viser>` or `--web` for WebRTC.
Use `--steps 900` to keep the cloth scene running for 15 simulated seconds.

The [W1 gift bag example](https://github.com/DexForce/EmbodiChain/tree/main/examples/sim/dexunicha#w1-gift-bag)
also requires the V030 robot and its meshes. Use
`sim.reset_objects_state(env_ids=[0])` to restore the complete selected
Arena, including solver history, joint positions and drive commands.
Physical asset exclusions are unsupported. The physics clock and unselected
Arenas retain their state.

## Core advantages

- **Robot interaction with deformable objects.** Build manipulation scenes with
  cloth, thin membranes, and volume soft bodies. Contact, friction, and cloth
  self-collision support folding, dragging, pressing, and wrapping interactions.
- **Motion control suited to the task.** Use prescribed robot trajectories for
  replay, or dynamic joint control with optional contact feedback when the
  environment should affect robot motion.
- **Configurable physical behavior.** Set elastic, bending, friction, and damping
  properties for the supported objects. Pneumatic surfaces add pressure and
  volume controls for sealed, inflatable structures.
- **GPU execution for repeated interaction.** Combine CUDA simulation, batched
  environments, and CUDA Graph execution for compatible scenes to support
  repeated rollouts and data collection.
- **Integration with the task workflow.** Use EmbodiChain's Python APIs for scene
  creation, robot control, batched state access, and reset. Connect these scenes
  to the platform's rendering, sensors, task execution, and recording tools.

## Composed kernel capabilities

The matrix describes the default composed kernel in EmbodiChain. Supported
scene combinations are summarized at the end of this page.

| Capability | Support | What it enables |
| :--- | :--- | :--- |
| Articulated robots | Supported | Joint-driven robot motion and prescribed trajectory replay |
| Rigid objects | Supported | Dynamic objects, collision, and interaction with deformables |
| {doc}`Fixed constraints </tutorial/rigid_constraint>` | Dynamic MuJoCo partition, gradients off | Attach two rigid objects or a link and a rigid object. Activate, release and reset selected environments independently. |
| Cloth and thin membranes | Supported | Stretching, shearing, bending, and cloth self-collision |
| Tetrahedral soft bodies | Supported | Elastic deformation and contact with robots and rigid objects |
| Material-point volumes | Supported on CUDA | Granular, deformable, and liquid materials that interact with rigid tools and articulated robots. See {doc}`material_points`. |
| Pneumatic surfaces | Supported | Closed-cavity pressure response, pressure/volume controls, and state readback |
| Cables | Supported | Stretching, shearing, bending, twisting, and fixed endpoint attachments |
| DFSPH liquids | Prototype | One-way rigid-to-liquid interaction and robot-driven pouring with a {doc}`FluidObject <../../../sim_fluid_object>` |
| Robot contact feedback | Configurable | One-way interaction or two-way feedback for compatible dynamic-joint scenes |
| Object material settings | Supported | Object-specific elasticity, friction, and damping |
| GPU execution and CUDA Graphs | Supported | CUDA simulation and repeated execution for compatible scenes |
| Batched environments | Supported | Independent environments, batched state access, and selected-environment reset |
| Differentiable rigid dynamics (MuJoCo adjoint) | Supported on CUDA | Analytic backward gradients through rigid controls, contacts, convex meshes, and 8 named physics parameter groups via `solver_cfg.adjoint` and `requires_grad=True`; see {ref}`dexuni-mujoco-adjoint`, {doc}`runtime_qualification`, and {doc}`/overview/rl/model_based` |

## Typical applications

| Application | Simulation focus | Starting point |
| :--- | :--- | :--- |
| Garment and cloth manipulation | Grasping, lifting, dragging, folding, and self-contact | [Cloth pickup](https://github.com/DexForce/EmbodiChain/blob/main/examples/sim/demo/pick_up_cloth.py), [T-shirt folding](https://github.com/DexForce/EmbodiChain/blob/main/examples/sim/demo/fold_tshirt.py) |
| Soft-object interaction | Pressing, deformation, and recovery after release | [Soft-body pressing](https://github.com/DexForce/EmbodiChain/blob/main/examples/sim/demo/press_softbody.py) |
| Flexible packaging and inflatable structures | Bag deformation, object loading, and sealed-cavity pressure response | [Surface and cloth configuration](../../../sim_surface_deformable_object.md) |
| Cable interaction | Bending, pulling, external loads, and fixed endpoint motion | [Cable creation](https://github.com/DexForce/EmbodiChain/blob/main/scripts/tutorials/sim/create_cable.py) |
| Robot pouring with DFSPH | Moving containers and transferring liquid | [Franka pouring demo](https://github.com/DexForce/EmbodiChain/blob/main/examples/sim/demo/franka_dexuni_pour_demo.py) |
| Material-point manipulation | Pouring rice, cutting bread, scooping sand, and rolling dough with the Dexforce W1 | {doc}`material_points` |

These scenes can be used for manipulation development, repeated policy
evaluation, demonstration replay, and simulation data generation through
EmbodiChain's task and recording tools.

## Configure the composed kernel

`NewtonPhysicsCfg()` selects the composed kernel by default. The following
configuration also disables the unused external pipeline.

```python
from embodichain.lab.sim.cfg import NewtonPhysicsCfg

physics_cfg = NewtonPhysicsCfg(
    device="cuda:0",
    solver_cfg={"solver_type": "dexuni"},
    collision_cfg=None,
)
```

Pass this configuration to `SimulationManagerCfg.physics_cfg`. Declare scene
objects and register any prescribed trajectories before `sim.prepare()`, then
advance the simulation and read object states through `SimulationManager`.
The composed kernel uses its own contact handling even when an external
pipeline is configured.

For asset setup and state access, see [volume soft bodies](../../../sim_volume_deformable_object.md)
and [surface cloth](../../../sim_surface_deformable_object.md). Use
`VolumeDeformableObjectCfg` with `MaterialPointModelCfg` to declare a
material-point volume. See {doc}`material_points` for setup and reset. For
Newton's native solver options, consult the
[Newton Solver Guide](https://newton-physics.github.io/newton/stable/solvers/index.html).

## Composed kernel parameters

Set timing and execution parameters on `NewtonPhysicsCfg`. DexUni's interaction
parameters belong inside `solver_cfg`.

| Parameter | Purpose | Selection guidance |
| :--- | :--- | :--- |
| `physics_dt` | Duration of one physics step, in seconds | Choose it with the task's control timing; changing it can also change the control period. |
| `num_substeps` | Number of solver substeps per physics step | The solver interval is `physics_dt / num_substeps`. More substeps increase computation; assess stability and contact quality for the scene. |
| `use_cuda_graph` | Request CUDA Graph execution | Enable it for compatible CUDA scenes; check runtime status to confirm capture. |
| `solver_cfg.joint_mode` | Robot motion mode | Use `"dynamic"` for joint-driven dynamics. Rigid, cloth, and tetrahedral soft-body scenes can use `"kinematic"` for prescribed motion. |
| `solver_cfg.coupling` | Robot/environment feedback | `"one_way"` lets the environment respond without feeding its reaction back to robot motion. Use `"two_way"` with dynamic joints for supported contact feedback. |
| `solver_cfg.contact_mode` | Contact selection | Use `"auto"` for rigid, cloth, and tetrahedral soft-body scenes. |

The following is an illustrative starting point for a dynamic robot scene,
rather than a universal tuning preset:

```python
from embodichain.lab.sim.cfg import NewtonPhysicsCfg

physics_cfg = NewtonPhysicsCfg(
    device="cuda:0",
    physics_dt=1.0 / 100.0,
    num_substeps=10,
    use_cuda_graph=True,
    solver_cfg={
        "solver_type": "dexuni",
        "joint_mode": "dynamic",
        "coupling": "one_way",
        "contact_mode": "auto",
    },
    collision_cfg=None,
)
```

This example uses a solver interval of `0.001 s`. For compatible dynamic-joint
scenes that need contact feedback, select `coupling="two_way"`.

Elasticity, friction, and damping belong to the object or articulation material
configuration. See the asset guides linked above for material settings.

(dexuni-mujoco-adjoint)=
## Differentiable rigid dynamics (MuJoCo adjoint)

DexUni's `composed` kernel provides a native C++/CUDA analytic adjoint for
rigid-only scenes that resolve to the `pure_mujoco` execution path. It
differentiates controls (`target` and/or body `wrench`), contact
forces/kinematics (including convex hulls), and named physics parameters
through `Scene.functional_step(..., publish=False)` and
`Scene.functional_dynamics` (`PureMuJoCoFunctionalDynamics`) without allocating
Warp tape `.grad` arrays on the Newton model or state.

### Enabling parameters

Enable the adjoint by pairing `NewtonPhysicsCfg(requires_grad=True)` on CUDA
with `solver_cfg={"solver_type": "dexuni", "adjoint": ...}` (a
`MuJoCoAdjointCfg` instance or its field mapping). Keep `kernel="composed"`
(default) and `collision_cfg=None`:

```python
from embodichain.lab.sim.cfg import NewtonPhysicsCfg

physics_cfg = NewtonPhysicsCfg(
    device="cuda:0",
    physics_dt=0.01,
    num_substeps=2,
    requires_grad=True,
    solver_cfg={
        "solver_type": "dexuni",
        "request_body_acceleration": False,
        "mujoco_options": {
            "enable_multiccd": True,  # Required for non-plane convex mesh manifolds.
            "njmax": 384,             # Rounded up to a multiple of 16 automatically.
        },
        "adjoint": {
            "enabled": True,
            "precision": "fp32_refined",
            "refinement_steps": 1,
            "mesh_contact_mode": "manifold",
            "unsupported_pair_policy": "warn",
            "trainable_params": ["body_mass", "dof_damping"],
            "params_batched": True,
        },
    },
    collision_cfg=None,
)
```

For YAML Gym tasks (`DifferentiableEnv`), place the same block under
`physics_config` and set `env.differentiation.mode: dynamics` (see
{ref}`rl-differentiable-scene-tasks`). For direct `NewtonBackend` scripts,
pass DexSim's `MuJoCoAdjointCfg` (with presets `for_rl`, `for_fast_rl`, and
`for_verification`) directly to `DexUniSolverCfg(adjoint=...)`.

#### `solver_cfg.adjoint` (`MuJoCoAdjointCfg`) parameters

`NewtonPhysicsCfg` forwards every field of `solver_cfg.adjoint` directly to
DexSim's `MuJoCoAdjointCfg` (whose factory presets `for_rl`, `for_fast_rl`, and
`for_verification` set the precision, refinement, residual-check, and forward
CUDA graph defaults):

| Parameter | Default (`MuJoCoAdjointCfg`) | Purpose and selection guidance |
| :--- | :--- | :--- |
| `enabled` | `True` | Enable the native C++/CUDA analytic adjoint. Requires `requires_grad=True` on CUDA and `pure_mujoco` dispatch. |
| `precision` | `"fp32_refined"` | Backward linear-solve and VJP precision: `"fp32_refined"` (FP64 Hessian + FP32 Cholesky + FP64 refinement + FP32 VJP; recommended RL default), `"fp32"` (end-to-end FP32; highest throughput), `"mixed"` (FP64 Hessian/Cholesky + FP32 VJP), or `"fp64"` (full FP64 reference accuracy). |
| `refinement_steps` | `1` | Non-negative FP64 iterative-refinement steps used by `"fp32_refined"` (`0` in `for_fast_rl` and `for_verification`). |
| `check_residual` | `False` | Check linear-solve residual during backward and flag failing worlds with `residual_check_failed` (`True` in `for_verification`). |
| `max_contacts` | `None` | Per-world differentiable contact buffer capacity (`None` follows solver capacity). Overflow marks the world invalid (`max_contacts_exceeded`). |
| `mesh_contact_mode` | `"manifold"` | Convex-hull mesh contact VJP mode: `"manifold"` (default; full closed-form vertex-face, clipped/skew edge-edge, and parallel-face VJP), `"face_following"` (lightweight supporting-face normal rotation VJP), or `"invalid"` (disable mesh VJP and mark contacting worlds invalid, zero-seed safe). |
| `hfield_contact_mode` | `"manifold"` | *(Post-`0.7.0` DexSim)* Heightfield contact VJP mode: `"manifold"` (default), `"surface"`, or `"invalid"`. |
| `deterministic` | `True` | *(Post-`0.7.0` DexSim)* Bitwise-deterministic multi-world and replay forward/backward pass (zero-atomic backward + canonical constraint ordering). Pass `False` for peak non-deterministic throughput. |
| `unsupported_pair_policy` | `"warn"` | Build-time static check on potentially colliding geom pairs outside adjoint coverage or non-plane mesh pairs missing `enable_multiccd=True`: `"warn"` (`UserWarning`), `"raise"` (`ValueError`), or `"ignore"`. |
| `trainable_params` | `()` | Sequence of whole physics parameter groups exposed as differentiable tensors. EmbodiChain `DifferentiationCfg.params` exposes 8 groups: scalar per-entity `body_mass`, `dof_damping`, `actuator_kp`, `actuator_kv`, `geom_friction`; 2-element per-entity `pair_friction`, `pair_solref`, `geom_solref`. Post-`0.7.0` DexSim `MuJoCoAdjointCfg.trainable_params` also accepts `"gravity"` (9 groups). |
| `params_batched` | `False` | Allocate `trainable_params` per world `(num_envs, ...)` when `True` or shared across worlds when `False`. |
| `use_forward_cuda_graph` | `True` | Capture the adjoint's own forward CUDA graph independently of `NewtonPhysicsCfg.use_cuda_graph` (`False` in `for_verification`). |
| `use_tiled_linalg` / `use_split_vjp` | `True` / `True` | Enable tiled CUDA linear algebra and split VJP kernels in the backward pass. |
| `allow_free_flight` / `allow_impedance_ramp` / `allow_joint_limits` / `allow_clamped_actuators` | All `True` | Regime guards. Setting any flag to `False` marks worlds entering that regime invalid with the corresponding reason bit instead of differentiating through it. |
| `normal_mode` / `normal_eps` | `"exact"` / `1e-3` | Contact normal derivative policy (`"exact"`, `"frozen"`, `"regularized"`, `"frozen_below_eps"`) and positive regularization threshold. |
| `parallel_capsule_freeze` / `parallel_eps` | `False` / `1.2e-3` | Freeze contact-normal derivatives for near-parallel capsule-capsule contacts below `parallel_eps`. |
| `clamp_kv_exact` | `True` | Exact derivative handling when actuator velocity-gain clamping is active. |

#### Related `NewtonPhysicsCfg` and `mujoco_options` settings

| Parameter | Default / requirement | Effect on the adjoint |
| :--- | :--- | :--- |
| `NewtonPhysicsCfg.requires_grad` | Must be `True` | Enables functional stepping and disables Newton's outer `use_cuda_graph`; the adjoint keeps Warp model `.grad` buffers unallocated and owns its forward graph. |
| `NewtonPhysicsCfg.dexuni_mujoco_joints_per_arena` | `None` | Optional explicit count of all joints per arena (including fixed and free joints) to force rigid ownership onto MuJoCo when automatic dispatch would split. |
| `solver_cfg.request_body_acceleration` | `True` (set `False` when unused) | Setting `False` skips unnecessary post-constraint RNE body-acceleration work during differentiable rollouts. Under `deterministic=True` on post-`0.7.0` DexSim, automatic `rne_postconstraint` is skipped (emitting a warning if enabled); call `PureMuJoCoFunctionalDynamics.compute_body_constraint_wrenches()` for zero-atomic, CUDA-Graph-safe `(cfrc_ext, cfrc_int)`. |
| `mujoco_options["njmax"]` | Auto-aligned to a multiple of 16 | Constraint rows per world. EmbodiChain rounds `njmax` up to a multiple of 16 (default budget `4 * max(nconmax or 64, max_contacts or 0) + 128`, aligned to 16) so padded and unpadded MuJoCo Warp constraint arrays share one stride across worlds. Increase explicitly for contact-dense scenes. |
| `mujoco_options["nconmax"]` | `None` (`max(64, 8 * shapes)`) | Contact point budget per world; increase for dense contact scenes so neither forward contacts nor `max_contacts` overflow. |
| `mujoco_options["enable_multiccd"]` | `False` (set `True` for non-plane meshes) | Generates up to 4 contact points per convex pair. Required for multi-point manifolds on non-plane convex mesh pairs (`sphere`/`capsule`/`cylinder`/`box`/`mesh` vs `mesh`); omitting it triggers `mesh_contact_without_multiccd` under `unsupported_pair_policy`. |
| `mujoco_options["use_mujoco_contacts"]` | Must remain `True` | Native MuJoCo collision detection is required; external Newton contacts (`False`) are rejected. |
| `mujoco_options["update_data_interval"]` | `1` (`0.7.0`); relaxed post-`0.7.0` | Must be `1` on DexSim `0.7.0` or when `use_direct_mjwarp=False`; post-`0.7.0` accepts `update_data_interval != 1` under default `use_direct_mjwarp=True`. |
| `mujoco_options["solver"]` / `integrator` / `cone` | `"newton"` / `"implicitfast"` / pyramidal (or elliptic post-`0.7.0`) | Required solver, integrator, and friction cone (`elliptic` supported on post-`0.7.0` DexSim). |
| `mujoco_options["ccd_tolerance"]` | `1e-6` (GPU floor `>= 1e-7`) | GPU MuJoCo Warp runs GJK/EPA in FP32; post-`0.7.0` DexSim clamps GPU values below `1e-7` to `1e-7` with a one-shot warning while preserving CPU `mj_model.opt.ccd_tolerance`. |
| `mujoco_options["iterations"]` / `ls_iterations` | Model / MuJoCo defaults (`100` / `50`) | Higher forward convergence improves implicit-differentiation stationarity accuracy on stiff contacts. |

### Supported scope and boundaries

- **Scene and solver requirements.** CUDA only (`use_mujoco_cpu=False`),
  rigid-only `pure_mujoco` dispatch, native MuJoCo contacts (no speculative
  contacts), `mjSOL_NEWTON` + `mjINT_IMPLICITFAST`, zero fluid
  density/viscosity, and `noslip_iterations == 0`. DexSim `0.7.0` requires
  dense constraints (`nv <= 60`), `mjCONE_PYRAMIDAL`, and
  `update_data_interval=1`; post-`0.7.0` DexSim builds add sparse `efc.J`
  (`nv > 60`), `mjCONE_ELLIPTIC`, default-on bitwise determinism
  (`deterministic=True`), and `update_data_interval != 1` under
  `use_direct_mjwarp=True`.
- **Joints, constraints, and actuators.** At most one joint per movable body:
  standalone 6-DOF `free` trees, `hinge`, and `slide` joints (with joint limits
  and passive `dof_damping`). Actuators must be stateless fixed-gain actuators
  (`mjDYN_NONE`, `mjGAIN_FIXED`, `mjBIAS_NONE` or `mjBIAS_AFFINE`, never
  targeting free joints); external body `wrench` inputs are also
  differentiable. Post-`0.7.0` DexSim builds additionally support per-world
  static mocap fixed-base roots (`nmocap > 0`, zero mocap-pose
  differentiation) and per-world static body/geom poses, `mjEQ_JOINT`
  equalities (including mimic constraints), fixed tendons (`mjWRAP_JOINT` with
  `mjTRN_TENDON` actuators), `dof_frictionloss`, and `body_gravcomp` /
  `jnt_actgravcomp`.
- **Contact coverage.** DexSim `0.7.0` supports `condim` in `{1, 3}` across 11
  primitive pairs (`plane`/`sphere` vs `sphere`/`capsule`/`cylinder`/`box`,
  `capsule`-`capsule`, `capsule`-`box`, `box`-`box`) plus 6 convex mesh pairs
  (`plane`/`sphere`/`capsule`/`cylinder`/`box`/`mesh` vs `mesh`, enabled by
  default via `mesh_contact_mode="manifold"`). Post-`0.7.0` DexSim builds
  expand coverage to `condim` in `{1, 3, 4, 6}` across all 33 rigid collider
  pairs (all 20 primitive pairs including `capsule-cylinder`,
  `cylinder-cylinder`, `cylinder-box`, and `ellipsoid-*`; all 7 convex mesh
  pairs including `mesh-mesh`; and all 6 `hfield-*` pairs via
  `hfield_contact_mode="manifold"`).
- **Validity diagnostics and zero-seed safety.** Forward stepping stays finite
  even when a world encounters an uncovered contact or capacity overflow.
  `FunctionalSolverState.history` exposes `"contacts"`, substep-aggregated
  `"adjoint_valid"` (`bool[num_envs]`), and `"adjoint_invalid_reason"`
  (`int32[num_envs]` bitmask, decodable with
  `dexsim.engine.newton_physics.decode_adjoint_invalid_reason`).
  `DifferentiableContactView.from_state(state)` exposes the same flags
  alongside differentiable `dist`, `pos`, `frame`, `normal`, `force`,
  `normal_force`, and `tangent_force`. Invalid worlds are zero-seed safe:
  masking their loss to zero keeps shared policy and parameter gradients finite
  while unmasked invalid rows fail loudly with `NaN`.
- **Current limitations.** On DexSim `0.7.0`, fixed-base mocap roots
  (`nmocap > 0`), sparse constraints (`nv > 60`), elliptic cones, `condim` in
  `{4, 6}`, additional primitive/heightfield pairs, `mjEQ_JOINT`, fixed
  tendons, `dof_frictionloss`, and `gravcomp` are rejected. Even on
  post-`0.7.0` DexSim builds, non-`mjEQ_JOINT` equalities (`connect`, `weld`,
  `tendon`, `distance`), spatial tendons (`mjWRAP_SITE`/`GEOM`/`PULLEY`),
  stateful actuator activations (`na > 0`), passive `jnt_stiffness` springs,
  polynomial stiffness/damping, contact adhesion and surface velocity
  (`flg_adhesion`, `flg_surfacevel`), flex or plugins, external Newton
  collision pipelines, and deformable/particle/fluid content remain
  unsupported.

## Composed kernel limitations

- Cloth, soft bodies, cables, DFSPH liquids, and material-point volumes
  require CUDA and `requires_grad=False`.
- Two-way robot feedback requires dynamic joints and compatible contact
  settings. Prescribed trajectories do not respond to reaction forces.
- DFSPH liquids use one-way rigid-to-liquid interaction. Run DFSPH scenes
  separately from cloth and volume deformables.
- Cable endpoint attachments are fixed at creation. Run cable scenes
  separately from cloth, soft bodies, and liquids.
- Material-point scenes can include rigid bodies and articulations. Run cloth,
  tetrahedral soft bodies, cables, and DFSPH in separate scenes.
- Declare physical topology before `prepare()`; topology changes require a new
  scene. CUDA Graph availability depends on the scene and runtime controls.
- Contact geometry and measured impulses have different availability; honor
  per-row validity flags. See [runtime qualification](runtime_qualification.md)
  for detailed solver/device and contact-query requirements.

```{toctree}
:maxdepth: 1

material_points
```
