`UnitreeGo2Cfg` configures the bundled 12-joint Unitree Go2 quadruped,
including its floating base, standing pose and simulation PD drive defaults.

<a href="../../_static/robots/unitree_go2.png">Reference render · Unitree Go2 in the default joint pose</a>

**Usage**

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.extensions.robots import UnitreeGo2Cfg

sim_cfg = SimulationManagerCfg(
    headless=True, physics_cfg=NewtonPhysicsCfg(device="cpu")
)
with SimulationManager(sim_cfg) as sim:
    cfg = UnitreeGo2Cfg.from_dict({})
    robot = sim.add_robot(cfg=cfg)
    sim.prepare()
    print(robot.joint_names)
```

The catalog ID is also accepted by the shared preview command:

```bash
embodichain preview-robot --robot UnitreeGo2
```

**Robot Configuration**

| Item | Default |
| --- | --- |
| Catalog ID / UID | `UnitreeGo2` |
| Configuration class | `UnitreeGo2Cfg` |
| Canonical module | `embodichain.extensions.robots.unitree.go2` |
| Vendor | `unitree` |
| Morphology | `quadruped` |
| Arm count | 0 |
| Asset | `UnitreeGo2Locomotion/go2.usda` |
| Control parts | `locomotion`: 12 joints |
| Base | Floating |
| Initial root height | 0.32 m |
| Physics backends | Default and Newton |
| Limb IK solvers | None; `build_pk_chain=False` |

Standard `RobotCfg` overrides, including `joint_drive_props`, are accepted
by `from_dict`. Locomotion tasks preserve these explicit overrides.

**See Also**

- {doc}`Shared locomotion defaults and render settings </guides/locomotion>`
- {doc}`Locomotion robot API reference </api_reference/locomotion_robots>`
