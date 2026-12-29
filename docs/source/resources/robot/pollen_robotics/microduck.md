`MicroDuckCfg` configures the bundled 14-joint MicroDuck biped,
including its floating base, standing pose and simulation PD drive defaults.

<a href="../../_static/robots/microduck.png">Reference render · MicroDuck in the default joint pose</a>

**Usage**

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.extensions.robots import MicroDuckCfg

sim_cfg = SimulationManagerCfg(
    headless=True, physics_cfg=NewtonPhysicsCfg(device="cpu")
)
with SimulationManager(sim_cfg) as sim:
    cfg = MicroDuckCfg.from_dict({})
    robot = sim.add_robot(cfg=cfg)
    sim.prepare()
    print(robot.joint_names)
```

The catalog ID is also accepted by the shared preview command:

```bash
embodichain preview-robot --robot MicroDuck
```

**Robot Configuration**

| Item | Default |
| --- | --- |
| Catalog ID / UID | `MicroDuck` |
| Configuration class | `MicroDuckCfg` |
| Canonical module | `embodichain.extensions.robots.pollen_robotics.microduck` |
| Vendor | `pollen_robotics` |
| Morphology | `biped` |
| Arm count | 0 |
| Asset | `MicroDuckLocomotion/microduck.urdf` |
| Control parts | `locomotion`: 14 joints |
| Base | Floating |
| Initial root height | 0.12 m |
| Physics backends | Default and Newton |
| Limb IK solvers | None; `build_pk_chain=False` |

Standard `RobotCfg` overrides, including `joint_drive_props`, are accepted
by `from_dict`. Locomotion tasks preserve these explicit overrides.

**See Also**

- {doc}`Shared locomotion defaults and render settings </guides/locomotion>`
- {doc}`Locomotion robot API reference </api_reference/locomotion_robots>`
