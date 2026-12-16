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
| Differentiable rigid dynamics (MuJoCo adjoint) | Supported on CUDA | Analytic backward gradients through rigid controls, contacts, and named physics parameters via `solver_cfg.adjoint` and `requires_grad=True`; see {doc}`runtime_qualification` and {doc}`/overview/rl/model_based` |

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
