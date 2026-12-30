`ANYmalCCfg` configures the bundled 12-joint ANYmal-C quadruped,
including its floating base, standing pose and simulation PD drive defaults.

<a href="../../_static/robots/anymal_c.png">Reference render · ANYmal-C in the default joint pose</a>

**Usage**

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.extensions.robots import ANYmalCCfg

sim_cfg = SimulationManagerCfg(
    headless=True, physics_cfg=NewtonPhysicsCfg(device="cpu")
)
with SimulationManager(sim_cfg) as sim:
    cfg = ANYmalCCfg.from_dict({})
    robot = sim.add_robot(cfg=cfg)
    sim.prepare()
    print(robot.joint_names)
```

The catalog ID is also accepted by the shared preview command:

```bash
embodichain preview-robot --robot ANYmalC
```

**Robot Configuration**

| Item | Default |
| --- | --- |
| Catalog ID / UID | `ANYmalC` |
| Configuration class | `ANYmalCCfg` |
| Canonical module | `embodichain.extensions.robots.anybotics.anymal_c` |
| Vendor | `anybotics` |
| Morphology | `quadruped` |
| Arm count | 0 |
| Asset | `ANYmalCLocomotion/usd/anymal_c.usda` |
| Control parts | `locomotion`: 12 joints |
| Base | Floating |
| Initial root height | 0.6 m |
| Physics backends | Default and Newton |
| Limb IK solvers | None; `build_pk_chain=False` |

Standard `RobotCfg` overrides, including `joint_drive_props`, are accepted
by `from_dict`. Locomotion tasks preserve these explicit overrides.

**See Also**

- {doc}`Shared locomotion defaults and render settings </guides/locomotion>`
- {doc}`Locomotion robot API reference </api_reference/locomotion_robots>`
