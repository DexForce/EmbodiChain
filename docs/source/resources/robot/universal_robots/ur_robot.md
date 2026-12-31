`URRobotCfg` covers six Universal Robots manipulators in one configuration class:
`ur3`, `ur3e`, `ur5`, `ur5e`, `ur10`, and `ur10e`. The images below show the exact
variants currently documented in EmbodiChain: the compact UR3 pair, the mid-reach
UR5 pair, and the long-reach UR10 pair, using their versioned asset materials.

<a href="../../_static/robots/ur/ur3.png">Reference render · UR3</a>

<a href="../../_static/robots/ur/ur3e.png">Reference render · UR3e</a>

<a href="../../_static/robots/ur/ur5.png">Reference render · UR5</a>

<a href="../../_static/robots/ur/ur5e.png">Reference render · UR5e</a>

<a href="../../_static/robots/ur/ur10.png">Reference render · UR10</a>

<a href="../../_static/robots/ur/ur10e.png">Reference render · UR10e</a>

Images use `RenderCfg(renderer="rt")` (OfflineRT), default lighting and a common
display pose. Camera and rendering settings are recorded
in the [render manifest](../../_static/robots/ur/render_manifest.json).

**Moving-link mass properties**

The V5 bundle updates all six moving links of each model below. The fixed
bases, joint frames, meshes and the entire `ur3` model are unchanged.

| Model | V4 forearm mass (kg) | V5 forearm mass (kg) |
|---|---:|---:|
| `ur3e` | 1.26 | 1.437 |
| `ur5` | 2.275 | 2.33 |
| `ur5e` | 2.275 | 2.846 |
| `ur10` | 3.87 | 4.27 |
| `ur10e` | 3.87 | 3.989 |

Masses and centers of mass follow the
[UR dynamics tables](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/).
The conversion uses the joint spacing in each URDF, including rounded lengths.
Central inertia tensors from the
[UR ROS 2 models](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/tree/d2d53bb3dd80ff343852c01464474fd2aee18453/config)
are rotated into the same link frames, including the off-diagonal terms.
UR5 uses the manufacturer's cylinder approximation. UR10e uses the full
[wrist tensor](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/d2d53bb3dd80ff343852c01464474fd2aee18453/config/ur10e/physical_parameters.yaml)
because the web table lists a zero principal moment. The nominal final wrist
tensors for UR5, UR5e and UR10 imply a mass distribution extending beyond
the modeled wrist shells.

Keep using paths such as `UniversalRobots/UR5/UR5.urdf`. On first use,
the downloader checks `robot_assets/UniversalRobots_v5.zip` against the
registered checksum in the `UniversalRobotsV5` cache. Changed arm URDFs
trigger reassembly with mounted tools.

The single-arm `ur5_dh_pgi_140_80` and `ur5_dh_pgi_140_80_rgbd` embodiments
add 0.03 kg·m² of simulated armature to `joint4` for the mounted gripper.
On Default, these assemblies request at least 32 position iterations and
8 velocity iterations per physics step to settle the wrist after lifting a
payload. This keeps the simulation and control rates unchanged.
Their Newton finger pads use explicit MuJoCo contact parameters to reduce
slip during a sustained grasp. These settings are local to the two
embodiments. The bare arm and the dual-arm configuration retain their drive
and contact settings.

**Pick-and-place deployments**

Select a deployment in the task catalog to choose the physics backend.

| Task | Robot and gripper | Default | Newton with DexUni MuJoCo |
| --- | --- | --- | --- |
| `workspace_pose_pick_place` | UR3e + DH PGI-140-80 | `ur3e` | `ur3e_dexuni` |
| `repeated_pick_place` | UR10 + DH PGC-140-50-M | `ur10_dh_pgc_140_50_m` | `ur10_dh_pgc_140_50_m_dexuni` |
| `repeated_pick_place` | Dual UR10 + Robotiq 2F-140 | `dual_ur10_robotiq_arg2f_140` | `dual_ur10_robotiq_arg2f_140_dexuni` |
| `repeated_pick_place` | Dual UR10 + Robotiq 2F-140 (GenSim) | `dual_ur10_robotiq_arg2f_140_gensim` | `dual_ur10_robotiq_arg2f_140_gensim_dexuni` |

The single UR10 mounts the long-finger PGC with the
[`antipodal` variant](/guides/parallel_jaw_grippers.md).
Both deployments use the original scenes, an 80 mm approach and a five-step
hold after closing. On Newton, the planner favors shorter joint travel among
reachable sampled grasps. Lower gains on Joint1 and Joint6 smooth the loaded
turn. The controller drives `FINGER1` and the URDF mimic constraint moves
`FINGER2`. The pads use rolling friction. Independent grasp validation uses
MuJoCo multi-point contacts to keep the cube supported.
The program plans three successive cube transfers. For physical validation,
check the simulated cube pose after each lift and release because
`trajectory_open_loop` projects the grasp and release effects.

The UR3e deployments place the cube and goal within the shorter arm's reach
and use an 80 mm vertical approach. The dual UR10 deployments use the left
arm for three successive pick-and-place cycles. The UR3e and dual UR10
deployments use 25 Hz control. On Newton they run four 10 ms simulation
steps per command with 32 MuJoCo substeps each.

Both existing dual UR10 Default deployments (standard and GenSim) now use
two native substeps per 2.5 ms simulation step, up from one. This doubles
the contact integration rate from 400 to 800 Hz (16 to 32 native steps per
command). In a fixed-seed check with the V5 arm dynamics, the first placement
error fell from 20.27 to 15.16 mm in both deployments. The 25 Hz controller,
drive gains and acceptance checks, including the 20 mm placement tolerance,
are unchanged.

**Key Features**

- **One config, six UR variants** selected through `robot_type`.
- **Image-matched family lineup** from the shortest-reach UR3 pair to the longest-reach UR10 pair.
- **Distinct link and joint materials** with silver links, grey housings and blue joint covers.
- **Analytic UR inverse kinematics** through `URSolverCfg` and the Warp-based UR solver path.
- **Simulation-ready defaults** for URDF selection, control parts, drive properties, and rigid-body attributes.

**Visual Differences Across Variants**

- **UR3 / UR3e** are the most compact renders in the set and keep the wrist close to the base.
- **UR5 / UR5e** extend the shoulder-to-wrist span while keeping the same 6-axis arm layout.
- **UR10 / UR10e** show the longest upper-arm and forearm links, matching the largest reach tier in the family.
- **UR3 / UR3e materials** use the corrected V4 palette, removing the legacy
  darkening of the silver links and blue joint covers.

**Usage**

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.extensions.robots import URRobotCfg

sim_cfg = SimulationManagerCfg(
    headless=True, num_envs=4, physics_cfg=NewtonPhysicsCfg(device="cpu")
)
with SimulationManager(sim_cfg) as sim:
    cfg = URRobotCfg.from_dict({"robot_type": "ur5"})
    robot = sim.add_robot(cfg=cfg)
    sim.prepare()
    print(robot.joint_names)
```

**Robot Parameters**

| Parameter | Description |
|-----------|-------------|
| `robot_type` | UR variant: `ur3`, `ur3e`, `ur5`, `ur5e`, `ur10`, or `ur10e` |
| Number of joints | 6 revolute joints plus the fixed `ee_link` |
| Control parts | `arm` (6 joints) |
| Root / end link | `base_link` / `ee_link` |
| Solver | `URSolverCfg` (analytic UR IK) |
| Drive `max_effort` | UR3/UR3e about 56 N.m, UR5/UR5e about 150 N.m, UR10/UR10e about 330 N.m |

> **Note:** The `ur5` URDF uses lowercase joint names (`joint1` to `joint6`), while
> the other variants use `Joint1` to `Joint6`. `URRobotCfg._build_defaults`
> selects the correct naming scheme automatically.

**Variants at a Glance**

| `robot_type` | Preview | URDF | Reach (m) | Payload (kg) |
|--------------|---------|------|-----------|--------------|
| `ur3` | Compact classic render | `UniversalRobots/UR3/UR3.urdf` | ~0.5 | 3 |
| `ur3e` | Compact e-series render | `UniversalRobots/UR3e/UR3e.urdf` | ~0.5 | 3 |
| `ur5` | Mid-size classic render | `UniversalRobots/UR5/UR5.urdf` | ~0.85 | 5 |
| `ur5e` | Mid-size e-series render | `UniversalRobots/UR5e/UR5e.urdf` | ~0.85 | 5 |
| `ur10` | Long-reach classic render | `UniversalRobots/UR10/UR10.urdf` | ~1.3 | 10 |
| `ur10e` | Long-reach e-series render | `UniversalRobots/UR10e/UR10e.urdf` | ~1.3 | 10 |

**See Also**

- {doc}`/guides/add_robot` - Adding a new robot (quick reference)
- {doc}`/overview/sim/motion/solvers/index` - IK solver reference
