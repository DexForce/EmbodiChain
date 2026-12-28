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

**UR5 mass properties**

The V5 bundle updates the six moving links of `ur5`. The forearm mass changes
from 2.275 kg to 2.33 kg. Masses and centers of mass follow the
[UR5 dynamics table](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/).
The central inertia tensors use the cylinder approximations in the
[UR ROS 2 model](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/d2d53bb3dd80ff343852c01464474fd2aee18453/config/ur5/physical_parameters.yaml).
Centers and tensors are expressed in the existing URDF link frames.
Geometry, joint frames and the other five variants, including `ur5e`, are unchanged.

Keep using `UniversalRobots/UR5/UR5.urdf`. The first load downloads
`robot_assets/UniversalRobots_v5.zip` into a separate `UniversalRobotsV5`
cache so mounted tools are reassembled with the updated arm.

The single-arm `ur5_dh_pgi_140_80` and `ur5_dh_pgi_140_80_rgbd` embodiments
add 0.03 kg·m² of simulated armature to `joint4` for the mounted gripper.
Their Newton finger pads use explicit MuJoCo contact parameters to reduce
slip during a sustained grasp. These settings are local to the two
embodiments. The bare arm and the dual-arm configuration retain their drive
and contact settings.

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
