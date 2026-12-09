# DexUni Material Point Method (MPM)

EmbodiChain translates a `VolumeDeformableObjectCfg` with
`model.kind: material_point` to a DexSim Spawn `MPMDesc`. DexUni selects
MJMPM when `sim.prepare()` finalizes a Newton scene containing this descriptor.
MJMPM combines implicit MPM for material points, free rigid-body dynamics,
and MuJoCo for articulations. This route requires CUDA,
`requires_grad=False`, and a DexSim build with MJMPM support such as the pinned
`dexsim_engine==0.7.0rc1`.

Declare all material-point volumes, rigid objects, and articulations before
`sim.prepare()`. Keep cloth, tetrahedral soft bodies, cables, and
{doc}`DFSPH fluids <../../../sim_fluid_object>` in separate scenes. Use
`collision_cfg=None` to leave contact generation to MJMPM. The current MJMPM
path exposes particle state for task evidence. See the
{doc}`runtime_qualification` matrix for `ContactSensor` support.

## Configure the solver and material points

In a Gym environment, set `physics: newton` with the solver options in
`physics_config.solver_cfg`. Declare the volume in
`simulation.deformable_object`. The equivalent Python entry points are
`NewtonPhysicsCfg` and `sim.add_deformable_object()`.

| Setting | Purpose |
| :--- | :--- |
| `solver_cfg.particle_options.mpm_options` | Shared grid and particle-transfer settings, including `voxel_size`, `grid_type`, `max_active_cell_count`, `strain_basis`, `collider_basis`, and `transfer_scheme`. |
| `solver_cfg.coupling` | Use `"one_way"` when only the material should respond to articulation contact. Use `"two_way"` with dynamic joints to feed reactions back into the articulation. The W1 tasks also enable `particle_options.articulated_response`. |
| `model.sampling` | Local points from a `lattice` (`dims`, `spacing`, optional `origin`), explicit `points` of shape `(N, 3)`, or a registered NPZ `asset` (`file_path`, optional `array` with default `positions`). |
| `particle_radius` and `model.physics` | Supply a positive physical radius and a positive `particle_masses` scalar or length-`N` array. Set material properties such as `young_modulus`, `friction`, `yield_stress`, or `viscosity` here. |

Published AOT wheels require a compiled combination of grid type, strain
basis, collider basis, and transfer scheme. Use a positive
`max_active_cell_count` and `separate_worlds: true` in `mpm_options`. Sparse
grids require `grid_padding: 0` in AOT builds. Start from the profile below or
a task profile. For CUDA Graph replay, use a `fixed` grid sized for the scene's
peak active-cell count and check the runtime diagnostics after stepping.

This headless example creates eight material points, runs one physics step,
and resets the scene. Each row of `nodal_state_w` holds world position and
velocity for one material point.

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    MaterialPointModelCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    VolumeDeformableObjectCfg,
)

sim = SimulationManager(
    SimulationManagerCfg(
        headless=True,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            num_substeps=1,
            use_cuda_graph=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "particle_options": {
                    "mpm_options": {
                        "voxel_size": 0.04,
                        "collider_basis": "S2",
                        "max_active_cell_count": 4096,
                        "separate_worlds": True,
                    },
                },
            },
        ),
    )
)
try:
    material = sim.add_deformable_object(
        VolumeDeformableObjectCfg(
            uid="material",
            init_pos=(0.0, 0.0, 0.5),
            particle_radius=0.01,
            model=MaterialPointModelCfg(
                sampling={"kind": "lattice", "dims": [2, 2, 2], "spacing": 0.02},
                physics={"particle_masses": 0.001},
            ),
        )
    )
    sim.prepare()
    assert sim.spawn_result.get_solver_diagnostics()["dexuni_solver"] == "mjmpm"
    sim.update(step=1, render_final_step=False)
    state = material.data.nodal_state_w  # (1, 8, 6)
    sim.reset_objects_state(env_ids=[0])
finally:
    sim.destroy(exit_process=False)
    SimulationManager.flush_cleanup_queue()
```

Use `data.nodal_pos_w` for world-space particle positions with shape
`(environments, points, 3)`. MJMPM resets operate on complete selected arenas
and restore solver history, authored articulation state, and
any cuttable cohesion state. To reset an episode, call
`sim.reset_objects_state(env_ids=...)` on the manager and include every physical
object in the selected arenas. Partial arena batches require world isolation.
The manager's simulation clock continues across episode resets.

## Render the material

Native rendering draws `model.render.mode: particles` by default. Set
`mode: mesh_surface` with OfflineRT (`renderer: rt`) to reconstruct a density
surface, as in the dough-rolling task. `model.render.radius` controls the
visible particle size. Use `mode: none` to omit the default native particle
renderer. Viser shows sampled world-space material points.

For bread cutting, `model.cohesion` binds a swept cutting edge on a named
articulation link to a uniformly sampled material. `model.partitioned_mesh`
binds textured USD surface patches to the simulated points and selects the
visible patches using the material's current cohesive fragments. See
{doc}`../../rendering/pipelines` for native renderer configuration.

## Run examples and W1 tasks

The sand and chute examples use the pinned `DexUniMpmDemoAssets` bundle.
Sand reports column height and footprint after settling. The chute reports
arrival time and collected mass. Omit `--headless` for the native viewer or
use `--viser` for a browser point cloud.

```bash
embodichain run-example sim/mpm/sand_collapse --headless --friction 0.6
embodichain run-example sim/mpm/chute_fill --headless --viscosity 0.02
```

The official W1 V030 deployments combine the CobotMagic V100 grippers with
two-way DexUni MPM. Task Program issues control commands at 60 Hz with six
solver substeps per command. Each deployment declares measurements in
`simulation.mpm_metrics`, and its evaluation graph reads them as
`material_points/<volume_uid>/<metric>`.

| Task key | Measured outcome |
| :--- | :--- |
| `pour_rice` | Mass fractions in the grasp cup, in the rice cooker, and spilled. |
| `cut_bread` | Cohesive fragment count and the smallest fragment's fraction of points. |
| `scoop_sand` | Mass fraction delivered to the receiver and spilled. |
| `roll_dough` | Material thickness and footprint after rolling, with an axle-motion check. |

```bash
embodichain show-task pour_rice
embodichain run-task \
    --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/pour_rice/task.w1_v030.yaml \
    --headless
```

Each task has a `task.w1_v030.yaml` under its own manipulation task directory.
See the [task deployment notes](https://github.com/DexForce/EmbodiChain/tree/main/embodichain/extensions/tasks#w1-v030-material-point-tasks)
for asset dependencies and the [MPM examples](https://github.com/DexForce/EmbodiChain/tree/main/examples#dexuni-material-points)
for the standalone bread-cutting tutorial and its intact control.
